"""핵심 데이터 모델.

모든 검색 가능한 레코드는 서술 순서(narrative order) 기준의 위치 정보
(`sequence_start`, `sequence_end`)를 가진다. sequence는 작품 전체에서 문단마다
1씩 증가하는 정수다.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Paragraph:
    sequence: int
    book_number: int
    chapter_number: int
    text: str


@dataclass(frozen=True)
class Chapter:
    book_number: int
    chapter_number: int
    book_title: str
    chapter_title: str
    sequence_start: int
    sequence_end: int

    @property
    def label(self) -> str:
        return f"{self.book_number}권 {self.chapter_number}장"


@dataclass
class Chunk:
    chunk_id: str
    text: str
    series_id: str
    book_number: int
    chapter_number: int
    sequence_start: int | None
    sequence_end: int | None
    # 인물 등장은 Chunk에 태깅하지 않고 인물 사전(`CharacterDict`)에 cutoff를 넘겨 조회한다.
    content_type: str = "raw_chunk"  # raw_chunk | chapter_summary | book_summary
    location: str = ""  # 파생 레코드처럼 "N권 M장"으로 표현하기 어려운 경우의 표시 이름

    @property
    def has_position_metadata(self) -> bool:
        return isinstance(self.sequence_start, int) and isinstance(self.sequence_end, int)

    @property
    def location_label(self) -> str:
        return self.location or f"{self.book_number}권 {self.chapter_number}장"


@dataclass
class Progress:
    user_id: str
    series_id: str
    book_number: int
    chapter_number: int
    current_sequence: int
    updated_at: str = ""

    @property
    def label(self) -> str:
        return f"{self.book_number}권 {self.chapter_number}장"


@dataclass
class Turn:
    """대화 기록 한 턴. 생성 당시의 cutoff를 함께 저장해 진행도 변경 시 격리한다."""

    question: str
    answer: str
    cutoff: int
    evidence_ids: list[str] = field(default_factory=list)
