"""질문 유형 판별: 질문 속 인물 수 × 질문 의도 → 7유형 (CLAUDE.md §5.2). 질의 시 LLM 호출 없음.

결정 순서 (위에서 먼저 맞는 것):

| 순서 | 조건 | 유형 |
|---|---|---|
| 1 | 인물 0명 + 모르는 이름 | UNKNOWN_NAME |
| 2 | 인물 ≥1 + 의도 first | FIRST |
| 3 | 인물 ≥2 | RELATION |
| 4 | 인물 1 + 의도 activity 또는 summary | CHAR_ACTIVITY |
| 5 | 인물 ≥1 | CHAR_DETAIL |
| 6 | 인물 0 + 의도 summary 또는 activity | SUMMARY |
| 7 | 그 외 | FACT |

4·6번에서 activity·summary를 함께 받는다(2026-12-01 사용자 결정): "영채 이야기 요약해 줘"는 summary에,
"지금까지 일어난 일 순서대로"는 activity에 가깝게 분류될 수 있어 인물 수로 둘을 가른다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .intents import IntentClassifier, IntentResult, KeywordIntentClassifier, to_placeholders
from .names import NameAnalysis, NameResolver, UnknownName

_STORY = ("activity", "summary")


class QueryType(str, Enum):
    UNKNOWN_NAME = "unknown_name"  # 모르는 이름 (cutoff 이하 이름과 닮은 낱말)
    FIRST = "first"  # 첫 등장 / 첫 공동 등장
    RELATION = "relation"  # 두 인물 이상
    CHAR_ACTIVITY = "char_activity"  # 한 인물의 지금까지 행적
    CHAR_DETAIL = "char_detail"  # 한 인물에 대한 그 외 질문
    SUMMARY = "summary"  # 지금까지 줄거리
    FACT = "fact"  # 일반 사실 질문


LABELS = {
    QueryType.UNKNOWN_NAME: "모르는 이름",
    QueryType.FIRST: "첫 등장",
    QueryType.RELATION: "관계",
    QueryType.CHAR_ACTIVITY: "인물 행적",
    QueryType.CHAR_DETAIL: "인물",
    QueryType.SUMMARY: "줄거리 요약",
    QueryType.FACT: "사실 질문",
}


def decide(people: int, intent: str, unknown_name: bool = False) -> QueryType:
    """인물 수와 의도로 유형을 정한다 (결정 순서표)."""
    if people == 0 and unknown_name:
        return QueryType.UNKNOWN_NAME
    if people >= 1 and intent == "first":
        return QueryType.FIRST
    if people >= 2:
        return QueryType.RELATION
    if people == 1 and intent in _STORY:
        return QueryType.CHAR_ACTIVITY
    if people >= 1:
        return QueryType.CHAR_DETAIL
    if intent in _STORY:
        return QueryType.SUMMARY
    return QueryType.FACT


@dataclass
class Route:
    qtype: QueryType
    character_ids: list[str]  # 사람마다 대표 ID, 질문 속 순서
    intent: IntentResult
    names: NameAnalysis
    intent_text: str  # 의도 분류에 넣은 문장 (이름 → 자리표시)

    @property
    def unknown(self) -> UnknownName | None:
        return self.names.unknown


class QueryRouter:
    def __init__(self, names: NameResolver, intents: IntentClassifier | None = None):
        self.names = names
        self.intents = intents or KeywordIntentClassifier()

    def route(self, question: str, cutoff: int) -> Route:
        names = self.names.analyze(question, cutoff)
        intent_text = to_placeholders(question, names.spans)
        intent = self.intents.classify(intent_text)
        ids = names.character_ids
        qtype = decide(len(ids), intent.intent, names.unknown is not None)
        return Route(qtype, ids, intent, names, intent_text)
