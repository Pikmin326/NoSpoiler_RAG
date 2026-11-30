"""임베딩 모델 (CLAUDE.md §6 `embeddings.py`).

- `Embedder` 프로토콜: `embed_texts(list[str]) -> np.ndarray`, 행마다 L2 정규화(내적 = 코사인 유사도).
- `OpenAIEmbedder`: `text-embedding-3-small`, 100개씩 요청, 일시적 오류는 지수 백오프로 재시도.
- `FakeEmbedder`: 테스트용 결정적 벡터 (API 없음).
"""

from __future__ import annotations

import os
import time
import zlib
from typing import TYPE_CHECKING, Callable, Protocol

import numpy as np

from .config import DEFAULT_EMBEDDING_MODEL, load_env
from .text import bm25_tokens

if TYPE_CHECKING:
    from .usage import UsageLogger

EMBED_BATCH = 100  # OpenAI 임베딩 요청 하나에 넣는 텍스트 수


class Embedder(Protocol):
    model: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """(len(texts), dim) float32 행렬. 행마다 L2 정규화돼 있어 내적이 곧 코사인 유사도다."""
        ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class FakeEmbedder:
    """테스트용 결정적 임베딩 (API 없음).

    낱말(조사를 뗀 형태 포함)마다 crc32 값을 씨앗으로 고정 난수 벡터를 만들어 더한다.
    같은 텍스트는 항상 같은 벡터가 되고, 낱말이 겹치는 텍스트끼리 유사도가 높다.
    """

    def __init__(self, dim: int = 64, model: str = "fake-dense"):
        self.dim = dim
        self.model = model
        self.calls: list[int] = []  # embed_texts 호출마다 받은 텍스트 수
        self.total_tokens = 0
        self._token_vectors: dict[str, np.ndarray] = {}

    def _token_vector(self, token: str) -> np.ndarray:
        vec = self._token_vectors.get(token)
        if vec is None:
            rng = np.random.default_rng(zlib.crc32(token.encode("utf-8")))
            vec = self._token_vectors[token] = rng.standard_normal(self.dim).astype(np.float32)
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.calls.append(len(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = bm25_tokens(text)
            self.total_tokens += len(tokens)
            for token in tokens:
                out[i] += self._token_vector(token)
        return l2_normalize(out)


def _is_retryable(exc: Exception) -> bool:
    """속도 제한·서버 오류·연결 오류는 다시 시도하고, 인증·요청 형식 오류는 바로 실패시킨다.

    크레딧 부족(`insufficient_quota`)도 429로 오지만 기다려도 풀리지 않으므로 다시 시도하지 않는다.
    """
    if getattr(exc, "code", None) == "insufficient_quota" or getattr(exc, "type", None) == "insufficient_quota":
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    return any(c.__name__ in ("APIConnectionError", "APITimeoutError") for c in type(exc).__mro__)


class OpenAIEmbedder:
    """OpenAI 임베딩 API. 100개씩 나눠 요청하고, 일시적 오류는 지수 백오프로 다시 시도한다."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        client=None,
        batch_size: int = EMBED_BATCH,
        max_retries: int = 5,
        base_delay: float = 1.0,
        usage: UsageLogger | None = None,
        task: str = "embedding",
        sleep: Callable[[float], None] = time.sleep,
    ):
        if client is None:
            import openai

            # SDK 자체 재시도는 끄고 여기서 직접 재시도한다(횟수·대기 시간을 한곳에서 관리).
            client = openai.OpenAI(max_retries=0)
        self.model = model
        self.client = client
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.usage = usage
        self.task = task
        self._sleep = sleep
        self.total_tokens = 0

    def _create(self, batch: list[str]):
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.embeddings.create(model=self.model, input=batch)
            except Exception as exc:
                if attempt >= self.max_retries or not _is_retryable(exc):
                    raise
                self._sleep(self.base_delay * 2**attempt)
        raise AssertionError("unreachable")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            # 빈 문자열은 API가 거부하므로 공백 하나로 바꾼다.
            batch = [t if t.strip() else " " for t in texts[i : i + self.batch_size]]
            response = self._create(batch)
            data = sorted(response.data, key=lambda d: d.index)
            if len(data) != len(batch):
                raise RuntimeError(f"임베딩 응답 개수가 다릅니다: 요청 {len(batch)}개, 응답 {len(data)}개")
            rows.extend(d.embedding for d in data)
            tokens = response.usage.prompt_tokens
            self.total_tokens += tokens
            if self.usage:
                self.usage.record(self.task, self.model, tokens)
        if not rows:
            return np.zeros((0, 0), dtype=np.float32)
        return l2_normalize(np.array(rows, dtype=np.float32))


def try_create_openai_embedder(
    model: str = DEFAULT_EMBEDDING_MODEL, usage: UsageLogger | None = None, task: str = "embedding"
) -> tuple[OpenAIEmbedder | None, str]:
    """OpenAI 임베더를 만들 수 있으면 반환하고, 아니면 (None, 사유)를 반환한다."""
    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        return None, "OPENAI_API_KEY가 설정되어 있지 않습니다."
    try:
        return OpenAIEmbedder(model, usage=usage, task=task), ""
    except ImportError:
        return None, "openai 패키지가 설치되어 있지 않습니다."
    except Exception as exc:
        return None, f"OpenAI 클라이언트를 초기화하지 못했습니다: {exc}"
