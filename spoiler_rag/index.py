"""검색 인덱스: 문단 임베딩(Chroma) 인덱스와 BM25 키워드 인덱스. 검색 단위는 문단이다.

두 인덱스 모두 **pre-filter** 방식이다. 점수를 계산하기 전에 `seq <= cutoff`로 후보를 자르므로
top-k가 미래 문단으로 채워지는 일이 없다.
- dense: Chroma `where={"seq": {"$lte": cutoff}}` 필터로 질의한다.
- bm25: 문단을 seq 순으로 정렬해 두고 이분 탐색으로 앞의 n개만 점수를 매긴다.

dense 벡터는 우리 `Embedder`로 계산해 Chroma 컬렉션 `paragraphs`에 넣는다(Chroma 기본 임베딩 함수 안 씀).
작품별 영속 경로는 `data/derived/<작품>/chroma/`. 문단마다 `text_hash`를 메타데이터로 저장해 바뀐 문단만
다시 임베딩한다. 임베딩 모델은 컬렉션 메타데이터에 적고, 모델이 다르면 컬렉션을 쓰지 않는다.
"""

from __future__ import annotations

import atexit
import bisect
import hashlib
import math
import os
import shutil
import tempfile
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from .config import DEFAULT_EMBEDDING_MODEL
from .embeddings import Embedder, try_create_openai_embedder
from .models import Chunk
from .text import bm25_tokens

if TYPE_CHECKING:
    from .usage import UsageLogger

PARAGRAPH_COLLECTION = "paragraphs"
SYNC_STEP = 500  # 이만큼 임베딩할 때마다 Chroma에 기록한다(중간에 멈춰도 남도록).


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _temp_dir() -> Path:
    """테스트용 임시 Chroma 디렉터리. 프로세스가 끝날 때 지운다.

    EphemeralClient는 같은 프로세스에서 컬렉션이 여러 개 쌓이면 앞의 컬렉션 질의가
    'Error finding id'로 실패해서(chromadb 1.5.8) 디렉터리를 따로 쓴다.
    """
    d = Path(tempfile.mkdtemp(prefix="spoiler_rag_chroma_"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    return d


class UnsafeIndexPathError(ValueError):
    """Chroma가 이 경로에 벡터 파일을 제대로 쓰지 못한다."""


def check_index_path(path: Path) -> None:
    """Windows에서 경로에 한글 등 비ASCII 문자가 있으면 거부한다.

    chromadb 1.5.8(내부 HNSW 라이브러리)은 이런 경로에 벡터 파일(data_level0.bin 등)을 쓰지 못하는데
    오류를 내지 않는다. 쓰기는 성공한 것처럼 보이고 다음 프로세스에서 'Error loading hnsw index'로 실패한다.
    """
    if os.name == "nt" and not str(path.resolve()).isascii():
        raise UnsafeIndexPathError(
            f"Chroma 인덱스 경로에 영문·숫자가 아닌 문자가 있습니다: {path} "
            "(Windows에서 chromadb가 벡터 파일을 저장하지 못합니다)"
        )


def _chroma_client(path: Path):
    import chromadb
    from chromadb.config import Settings

    check_index_path(path)
    path.mkdir(parents=True, exist_ok=True)
    # 사용 통계(텔레메트리)를 외부로 보내지 않는다.
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


@dataclass
class SyncReport:
    embedded: int  # 새로 넣거나 텍스트가 바뀌어 다시 계산한 문단 수
    removed: int  # 원문에서 사라져 지운 문단 수
    total: int


class DenseIndex:
    """Chroma 컬렉션 `paragraphs` 하나. 문단 ID는 `Chunk.chunk_id`(`P0123`)를 그대로 쓴다.

    `path=None`이면 프로세스가 끝날 때 지우는 임시 디렉터리를 쓴다(테스트용).
    """

    def __init__(self, path: str | Path | None, model: str, query_cache_size: int = 512):
        self.path = Path(path) if path else None
        self.model = model
        self._client = _chroma_client(self.path or _temp_dir())
        self._name = PARAGRAPH_COLLECTION
        self._collection = self._open()
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._query_cache_size = query_cache_size
        self.embedder: Embedder | None = None  # 질문 임베딩용 (attach로 연결)

    def _open(self):
        col = self._client.get_or_create_collection(
            self._name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.model},
            embedding_function=None,
        )
        if (col.metadata or {}).get("embedding_model") != self.model:
            # 다른 모델로 만든 벡터와 섞으면 유사도가 의미 없어진다. 비우고 새로 만든다.
            self._client.delete_collection(self._name)
            col = self._open_fresh()
        return col

    def _open_fresh(self):
        return self._client.create_collection(
            self._name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.model},
            embedding_function=None,
        )

    def reset(self) -> None:
        self._client.delete_collection(self._name)
        self._collection = self._open_fresh()

    def count(self) -> int:
        return self._collection.count()

    def _stored_hashes(self) -> dict[str, str]:
        got = self._collection.get(include=["metadatas"])
        return {i: (m or {}).get("text_hash", "") for i, m in zip(got["ids"], got["metadatas"])}

    def missing(self, paragraphs: list[Chunk]) -> list[Chunk]:
        """저장돼 있지 않거나 텍스트가 바뀐 문단."""
        stored = self._stored_hashes()
        return [p for p in paragraphs if stored.get(p.chunk_id) != text_hash(p.text)]

    def sync(
        self,
        paragraphs: list[Chunk],
        embedder: Embedder,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> SyncReport:
        """바뀐 문단만 다시 임베딩하고, 원문에서 사라진 문단은 지운다."""
        if embedder.model != self.model:
            raise ValueError(f"인덱스 모델({self.model})과 임베더 모델({embedder.model})이 다릅니다.")
        stored = self._stored_hashes()
        keep = {p.chunk_id for p in paragraphs}
        stale = [i for i in stored if i not in keep]
        if stale:
            self._collection.delete(ids=stale)
        todo = [p for p in paragraphs if stored.get(p.chunk_id) != text_hash(p.text)]
        for start in range(0, len(todo), SYNC_STEP):
            part = todo[start : start + SYNC_STEP]
            vectors = embedder.embed_texts([p.text for p in part])
            self._collection.upsert(
                ids=[p.chunk_id for p in part],
                embeddings=[v.tolist() for v in vectors],
                metadatas=[
                    {
                        "seq": p.sequence_end,
                        "book": p.book_number,
                        "chapter": p.chapter_number,
                        "text_hash": text_hash(p.text),
                    }
                    for p in part
                ],
            )
            if on_progress:
                on_progress(min(start + SYNC_STEP, len(todo)), len(todo))
        return SyncReport(len(todo), len(stale), len(paragraphs))

    # ---------------------------------------------------------------- 질의

    def attach(self, embedder: Embedder) -> "DenseIndex":
        if embedder.model != self.model:
            raise ValueError(f"인덱스 모델({self.model})과 임베더 모델({embedder.model})이 다릅니다.")
        self.embedder = embedder
        return self

    def embed_query(self, query: str) -> np.ndarray:
        """질문 임베딩 (메모리 LRU 캐시). 같은 질문을 여러 시점에서 물어도 API는 한 번만 부른다."""
        if self.embedder is None:
            raise RuntimeError("질문 임베딩용 임베더가 연결되지 않았습니다.")
        vec = self._query_cache.get(query)
        if vec is None:
            vec = self.embedder.embed_texts([query])[0]
            self._query_cache[query] = vec
            if len(self._query_cache) > self._query_cache_size:
                self._query_cache.popitem(last=False)
        else:
            self._query_cache.move_to_end(query)
        return vec

    def search(self, query_vec: np.ndarray, cutoff: int, k: int = 20) -> list[tuple[str, float]]:
        """(문단 ID, 코사인 유사도). `where` 필터로 seq <= cutoff인 문단 안에서만 찾는다."""
        if cutoff < 1 or k < 1:
            return []
        result = self._collection.query(
            query_embeddings=[np.asarray(query_vec, dtype=np.float32).tolist()],
            n_results=k,
            where={"seq": {"$lte": cutoff}},
            include=["distances"],
        )
        ids, distances = result["ids"][0], result["distances"][0]
        return [(i, 1.0 - float(d)) for i, d in zip(ids, distances)]

    def vectors(self, ids: list[str]) -> dict[str, np.ndarray]:
        """저장된 문단 벡터 (사전 채널에서 후보 문단을 질문 유사도로 정렬할 때 쓴다)."""
        if not ids:
            return {}
        got = self._collection.get(ids=list(ids), include=["embeddings"])
        return {i: np.asarray(v, dtype=np.float32) for i, v in zip(got["ids"], got["embeddings"])}


@dataclass(frozen=True)
class DenseSource:
    """dense 인덱스를 만드는 방법.

    - `embedder`가 없으면 `reason`에 사유를 적는다(키 없음 등). 이때 검색은 BM25만 쓴다.
    - `embed_missing=False`(앱 기본값)이면 저장되지 않은 문단이 하나라도 있을 때 dense를 쓰지 않는다.
      전체 임베딩은 비용이 들어 `prepare --embed`로만 실행한다(CLAUDE.md 불변 규칙 10).
    - 테스트는 `FakeEmbedder`, `path=None`(메모리) 또는 임시 디렉터리, `embed_missing=True`를 쓴다.
    """

    embedder: Embedder | None
    path: Path | None = None
    embed_missing: bool = False
    reason: str = ""

    @classmethod
    def openai(
        cls, path: Path, model: str = DEFAULT_EMBEDDING_MODEL, usage: UsageLogger | None = None
    ) -> "DenseSource":
        embedder, reason = try_create_openai_embedder(model, usage=usage, task="embedding:query")
        return cls(embedder, path, False, reason)

    def build(self, paragraphs: list[Chunk]) -> tuple[DenseIndex | None, str]:
        """(인덱스, 못 만든 사유)."""
        if self.embedder is None:
            return None, self.reason or "신경망 임베딩이 설정되지 않았습니다."
        if self.path is not None and not self.embed_missing and not self.path.exists():
            return None, "임베딩 인덱스가 없습니다. `python -m spoiler_rag.prepare --embed`로 만드세요."
        try:
            index = DenseIndex(self.path, self.embedder.model)
            missing = index.missing(paragraphs)
            if missing:
                if not self.embed_missing:
                    where = "인덱스가 비어 있습니다" if not index.count() else f"인덱스에 없는 문단 {len(missing)}개"
                    return None, f"임베딩 {where}. `python -m spoiler_rag.prepare --embed`로 만드세요."
                index.sync(paragraphs, self.embedder)
        except Exception as exc:  # 인덱스가 깨졌거나 경로를 쓸 수 없으면 앱은 BM25로 계속 동작한다.
            return None, f"임베딩 인덱스를 열 수 없습니다({exc.__class__.__name__}): {exc}"
        return index.attach(self.embedder), ""


class BM25Index:
    """문단 BM25. seq 순으로 정렬해 두고, 허용 범위(앞의 n개) 안에서만 점수·통계를 계산한다."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        missing = [c.chunk_id for c in chunks if not c.has_position_metadata]
        if missing:
            raise ValueError(f"위치 메타데이터가 없는 근거는 색인할 수 없습니다: {missing}")
        self.chunks = sorted(chunks, key=lambda c: (c.sequence_end, c.sequence_start))
        self._ends = [c.sequence_end for c in self.chunks]
        self.k1, self.b = k1, b
        self._tfs = [Counter(bm25_tokens(c.text)) for c in self.chunks]
        self._lens = [sum(tf.values()) for tf in self._tfs]

    def _allowed_count(self, cutoff: int) -> int:
        return bisect.bisect_right(self._ends, cutoff)

    def search(self, query: str, cutoff: int, top_k: int = 20) -> list[tuple[Chunk, float]]:
        n = self._allowed_count(cutoff)
        if n == 0:
            return []
        # 문서 빈도·평균 길이도 허용 범위 안의 문단만으로 계산한다.
        tfs, lens = self._tfs[:n], self._lens[:n]
        avgdl = sum(lens) / n
        terms = set(bm25_tokens(query))
        df = {t: sum(1 for tf in tfs if t in tf) for t in terms}

        scored = []
        for i in range(n):
            tf, dl, score = tfs[i], lens[i], 0.0
            for t in terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
            if score > 0:
                scored.append((self.chunks[i], score))
        scored.sort(key=lambda s: s[1], reverse=True)
        return scored[:top_k]
