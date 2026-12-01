"""질문 의도 분류: 예시 질문 임베딩 (CLAUDE.md §5.2).

의도 4가지: `first`(처음·첫 만남) / `activity`(행적·정리) / `summary`(줄거리) / `general`(그 외).

- `data/intent_examples.json`의 예시 질문(인물 이름은 `{인물}`, `{인물1}`·`{인물2}` 자리표시)을 문단과 같은
  임베딩 모델로 벡터화해 Chroma의 **별도 컬렉션 `intents`**에 둔다(소설 문단 컬렉션 `paragraphs`와 섞지 않음).
- 질문은 인식된 이름을 자리표시로 바꾼 문장(`to_placeholders`)을 임베딩해, **인물 수(0명/1명/2명 이상)가 같은
  예시 중** 가장 가까운 k개(`INTENT_K`)의 유사도 가중 투표(가중치 = 유사도 ** `INTENT_VOTE_POWER`)로 의도를
  정한다. 가장 가까운 예시의 유사도가 `INTENT_MIN_SIM` 미만이면 `general`.
  인물 수로 나누는 이유(2026-12-01 leave-one-out, 사용자 결정): 결정표도 인물 수로 먼저 갈리고, 인물 없는 질문
  ("그 집 주인은 누구였지?")이 "{인물}가 누구였더라?"(activity)에 끌려 SUMMARY로 가는 일을 막는다.
- 질의 시 LLM 호출은 없다. 질문 임베딩은 메모리 캐시.
- 임베딩을 쓸 수 없으면(키·예시 임베딩 없음, 질의 중 API 오류) 키워드 규칙(`KeywordIntentClassifier`)으로
  대신 분류하고 사유를 남긴다. API 없이도 앱은 동작해야 한다.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol

import numpy as np

from . import config
from .characters import NameSpan
from .index import _chroma_client, _temp_dir, text_hash

if TYPE_CHECKING:
    from .embeddings import Embedder
    from .index import DenseSource

INTENTS = ("first", "activity", "summary", "general")
INTENT_LABELS = {"first": "처음·첫 만남", "activity": "행적·정리", "summary": "줄거리", "general": "그 외"}
INTENT_COLLECTION = "intents"
PLACEHOLDER = "{인물}"
_PLACEHOLDER_RE = re.compile(r"\{인물\d*\}")
_ANY_BRACE_RE = re.compile(r"\{[^}]*\}")


# ------------------------------------------------------------------ 자리표시


def people_group(text: str) -> int:
    """자리표시로 바꾼 문장의 인물 수 묶음: 0, 1, 2(두 명 이상)."""
    return min(len(set(_PLACEHOLDER_RE.findall(text))), 2)


def to_placeholders(question: str, spans: list[NameSpan]) -> str:
    """인식한 이름을 자리표시로 바꾼다. 인물이 한 명이면 `{인물}`, 두 명 이상이면 질문 속 순서대로 `{인물1}`, `{인물2}`…

    같은 사람의 다른 표기("형식", "이형식")는 같은 자리표시가 된다. 조사는 그대로 둔다("영채가" → "{인물}가").
    """
    people = list(dict.fromkeys(s.char_id for s in spans))
    if not people:
        return question
    tag = {people[0]: PLACEHOLDER} if len(people) == 1 else {p: f"{{인물{i}}}" for i, p in enumerate(people, 1)}
    out, pos = [], 0
    for span in sorted(spans, key=lambda s: s.start):
        if span.start < pos:
            continue  # 한 표기가 여러 인물이면 같은 위치에 span이 여러 개다. 첫 인물로 바꾼다.
        out.append(question[pos : span.start])
        out.append(tag[span.char_id])
        pos = span.end
    out.append(question[pos:])
    return "".join(out)


# -------------------------------------------------------------------- 예시


@dataclass(frozen=True)
class IntentExample:
    intent: str
    text: str

    @property
    def id(self) -> str:
        return text_hash(f"{self.intent}\t{self.text}")


def parse_examples(data: dict) -> list[IntentExample]:
    """`{"intents": {"first": [...], ...}}` 형식을 읽고 검사한다."""
    groups = data.get("intents")
    if not isinstance(groups, dict):
        raise ValueError("의도 예시 파일에 'intents' 객체가 없습니다.")
    unknown = [k for k in groups if k not in INTENTS]
    if unknown:
        raise ValueError(f"알 수 없는 의도: {unknown} (가능: {', '.join(INTENTS)})")
    examples: list[IntentExample] = []
    seen: set[str] = set()
    for intent in INTENTS:
        for text in groups.get(intent, []):
            text = str(text).strip()
            if not text:
                raise ValueError(f"{intent}: 빈 예시가 있습니다.")
            bad = [m for m in _ANY_BRACE_RE.findall(text) if not _PLACEHOLDER_RE.fullmatch(m)]
            if bad:
                raise ValueError(f"{intent}: 자리표시는 {{인물}}, {{인물1}}, {{인물2}}만 씁니다: {text!r}")
            if text in seen:
                raise ValueError(f"예시가 중복됩니다: {text!r}")
            seen.add(text)
            examples.append(IntentExample(intent, text))
    return examples


def load_examples(path: str | Path = config.INTENT_EXAMPLES_PATH) -> list[IntentExample]:
    return parse_examples(json.loads(Path(path).read_text(encoding="utf-8")))


# ------------------------------------------------------------------- 결과


@dataclass
class IntentResult:
    intent: str
    method: str  # embedding | keyword
    top_sim: float | None = None  # 가장 가까운 예시의 코사인 유사도 (embedding일 때)
    scores: dict[str, float] = field(default_factory=dict)  # 의도별 투표 점수
    neighbors: list[tuple[str, str, float]] = field(default_factory=list)  # (의도, 예시, 유사도)
    note: str = ""  # 키워드로 대신 분류한 사유 등

    @property
    def label(self) -> str:
        return INTENT_LABELS[self.intent]


class IntentClassifier(Protocol):
    method: str
    note: str

    def classify(self, text: str) -> IntentResult:
        """자리표시로 바꾼 질문의 의도."""
        ...


# ------------------------------------------------------------- 키워드 대체


def _has(q: str, keys: tuple[str, ...]) -> bool:
    return any(k.replace(" ", "") in q for k in keys)


class KeywordIntentClassifier:
    """임베딩을 쓸 수 없을 때의 대체 분류기 (단계 3까지 쓰던 키워드 규칙을 의도 4가지로 옮김)."""

    method = "keyword"
    SUMMARY = ("줄거리", "요약", "앞 내용", "앞부분", "전체 내용", "지금까지 무슨 일", "지금까지 어떤 일", "무슨 일이 있었")
    FIRST = ("처음", "첫 등장", "첫 만남", "첫 장면", "맨 먼저", "언제 나왔", "언제 등장")
    ACTIVITY = (
        "한 일", "행적", "정리", "겪은", "겪었", "지금까지", "그동안", "여태", "이제까지", "뭐 했", "무엇을 했", "무슨 일",
        # "누구였더라"류는 인물 행적으로 보낸다(§5.2, 2026-12-01 사용자 결정).
        "누구였", "어떤 사람이었", "에 대해", "기억이 안", "어떻게 됐", "근황", "요즘", "어디 있",
    )

    def __init__(self, note: str = ""):
        self.note = note

    def classify(self, text: str) -> IntentResult:
        q = text.replace(" ", "")
        person = PLACEHOLDER[:-1] in text  # "{인물"
        if not person and _has(q, self.SUMMARY):
            intent = "summary"
        elif _has(q, self.FIRST):
            intent = "first"
        elif person and (_has(q, self.ACTIVITY) or _has(q, self.SUMMARY)):
            intent = "activity"
        else:
            intent = "general"
        return IntentResult(intent, self.method, note=self.note)


# ------------------------------------------------------------ 임베딩 분류


class IntentIndex:
    """Chroma 컬렉션 `intents`: 의도 예시 벡터. `path=None`이면 임시 디렉터리(테스트용)."""

    def __init__(self, path: str | Path | None, model: str):
        self.path = Path(path) if path else None
        self.model = model
        self._client = _chroma_client(self.path or _temp_dir())
        self._collection = self._open()

    def _create(self):
        return self._client.get_or_create_collection(
            INTENT_COLLECTION,
            metadata={"hnsw:space": "cosine", "embedding_model": self.model},
            embedding_function=None,
        )

    def _open(self):
        col = self._create()
        if (col.metadata or {}).get("embedding_model") != self.model:
            self._client.delete_collection(INTENT_COLLECTION)
            col = self._create()
        return col

    def count(self) -> int:
        return self._collection.count()

    def missing(self, examples: list[IntentExample]) -> list[IntentExample]:
        """저장돼 있지 않은 예시 (예시 ID = 의도 + 문장의 해시)."""
        stored = set(self._collection.get(include=[])["ids"])
        return [e for e in examples if e.id not in stored]

    def stale(self, examples: list[IntentExample]) -> list[str]:
        """파일에서 빠졌거나 바뀐 예시의 ID."""
        keep = {e.id for e in examples}
        return [i for i in self._collection.get(include=[])["ids"] if i not in keep]

    def sync(self, examples: list[IntentExample], embedder: Embedder) -> int:
        """새 예시만 임베딩하고 사라진 예시는 지운다. 임베딩한 개수를 돌려준다."""
        if embedder.model != self.model:
            raise ValueError(f"인덱스 모델({self.model})과 임베더 모델({embedder.model})이 다릅니다.")
        stale = self.stale(examples)
        if stale:
            self._collection.delete(ids=stale)
        self.update_metadata(examples)
        todo = self.missing(examples)
        if todo:
            vectors = embedder.embed_texts([e.text for e in todo])
            self._collection.upsert(
                ids=[e.id for e in todo],
                embeddings=[v.tolist() for v in vectors],
                documents=[e.text for e in todo],
                metadatas=[_metadata(e) for e in todo],
            )
        return len(todo)

    def outdated_metadata(self, examples: list[IntentExample]) -> list[IntentExample]:
        """저장돼 있지만 메타데이터(의도·인물 수)가 지금 규칙과 다른 예시."""
        by_id = {e.id: e for e in examples}
        got = self._collection.get(ids=list(by_id), include=["metadatas"])
        return [by_id[i] for i, m in zip(got["ids"], got["metadatas"]) if (m or {}) != _metadata(by_id[i])]

    def update_metadata(self, examples: list[IntentExample]) -> int:
        """메타데이터만 고친다(벡터는 그대로, API 호출 없음). 인물 수 필드가 생기기 전에 넣은 예시용."""
        todo = self.outdated_metadata(examples)
        if todo:
            self._collection.update(ids=[e.id for e in todo], metadatas=[_metadata(e) for e in todo])
        return len(todo)

    def search(self, query_vec: np.ndarray, k: int, people: int | None = None) -> list[tuple[str, str, float]]:
        """(의도, 예시 문장, 코사인 유사도), 가까운 순. `people`을 주면 인물 수 묶음이 같은 예시 안에서만 찾는다."""
        n = min(k, self.count())
        if n < 1:
            return []
        result = self._collection.query(
            query_embeddings=[np.asarray(query_vec, dtype=np.float32).tolist()],
            n_results=n,
            where=None if people is None else {"people": people},
            include=["distances", "documents", "metadatas"],
        )
        return [
            (meta["intent"], doc, 1.0 - float(dist))
            for meta, doc, dist in zip(result["metadatas"][0], result["documents"][0], result["distances"][0])
        ]


def _metadata(example: IntentExample) -> dict:
    return {"intent": example.intent, "people": people_group(example.text)}


def _lru_embed(embedder: Embedder, size: int = 512) -> Callable[[str], np.ndarray]:
    cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def embed(text: str) -> np.ndarray:
        vec = cache.get(text)
        if vec is None:
            vec = cache[text] = embedder.embed_texts([text])[0]
            if len(cache) > size:
                cache.popitem(last=False)
        else:
            cache.move_to_end(text)
        return vec

    return embed


def vote(
    neighbors: list[tuple[str, str, float]], min_sim: float, power: float = config.INTENT_VOTE_POWER
) -> tuple[str, dict[str, float]]:
    """유사도 가중 투표(가중치 = 유사도 ** power). 가장 가까운 예시가 기준값 미만이면 general."""
    scores: dict[str, float] = {}
    for intent, _, sim in neighbors:
        scores[intent] = scores.get(intent, 0.0) + max(sim, 0.0) ** power
    if not neighbors or neighbors[0][2] < min_sim:
        return "general", scores
    # 점수가 같으면 INTENTS 순서(first → activity → summary → general)를 따른다.
    best = max(INTENTS, key=lambda i: (scores.get(i, 0.0), -INTENTS.index(i)))
    return best, scores


class EmbeddingIntentClassifier:
    method = "embedding"

    def __init__(
        self,
        index: IntentIndex,
        embed: Callable[[str], np.ndarray],
        k: int = config.INTENT_K,
        min_sim: float = config.INTENT_MIN_SIM,
        power: float = config.INTENT_VOTE_POWER,
    ):
        self.index = index
        self.embed = embed
        self.k = k
        self.min_sim = min_sim
        self.power = power
        self.note = ""
        self._fallback = KeywordIntentClassifier()

    def classify(self, text: str) -> IntentResult:
        try:
            neighbors = self.index.search(self.embed(text), self.k, people_group(text))
        except Exception as exc:  # 질의 중 API 오류: 키워드로 대신하고 사유를 남긴다.
            result = self._fallback.classify(text)
            result.note = f"질문 임베딩 실패({exc.__class__.__name__})로 키워드 규칙을 썼습니다."
            return result
        intent, scores = vote(neighbors, self.min_sim, self.power)
        top = neighbors[0][2] if neighbors else None
        return IntentResult(intent, self.method, top, scores, neighbors)


# ------------------------------------------------------------------ 생성


def build_intent_classifier(
    source: DenseSource | None,
    examples_path: str | Path = config.INTENT_EXAMPLES_PATH,
    embed: Callable[[str], np.ndarray] | None = None,
) -> IntentClassifier:
    """임베딩 분류기를 만들 수 있으면 그것, 아니면 사유를 단 키워드 분류기.

    - `source.embed_missing=False`(앱 기본값)이면 예시 임베딩이 저장돼 있지 않을 때 만들지 않는다
      (`prepare --embed`로 만든다, 불변 규칙 10). 테스트는 `FakeEmbedder` + `embed_missing=True`.
    - `embed`: 질문 임베딩 함수. 문단 인덱스의 `embed_query`(캐시 공유)를 넘길 수 있다. 없으면 자체 캐시.
    """
    if source is None or source.embedder is None:
        reason = (source.reason if source else "") or "신경망 임베딩이 설정되지 않았습니다."
        return KeywordIntentClassifier(f"의도 분류는 키워드 규칙을 씁니다: {reason}")
    path = Path(examples_path)
    if not path.exists():
        return KeywordIntentClassifier(f"의도 예시 파일이 없어 키워드 규칙을 씁니다: {path}")
    try:
        examples = load_examples(path)
        if source.path is not None and not source.embed_missing and not source.path.exists():
            return KeywordIntentClassifier("의도 예시 임베딩이 없어 키워드 규칙을 씁니다. `prepare --embed`로 만드세요.")
        index = IntentIndex(source.path, source.embedder.model)
        index.update_metadata(examples)  # 벡터는 그대로 두고 인물 수 메타데이터만 채운다(비용 없음).
        if index.missing(examples) or index.stale(examples):
            if not source.embed_missing:
                return KeywordIntentClassifier(
                    "의도 예시 임베딩이 예시 파일과 달라 키워드 규칙을 씁니다. `prepare --embed`로 갱신하세요."
                )
            index.sync(examples, source.embedder)
    except Exception as exc:
        return KeywordIntentClassifier(f"의도 예시 임베딩을 열 수 없어 키워드 규칙을 씁니다({exc.__class__.__name__}): {exc}")
    return EmbeddingIntentClassifier(index, embed or _lru_embed(source.embedder))
