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


# 근거 종류와 ID 접두사 (CLAUDE.md §5.3). 모든 근거는 위치(sequence)를 가지고 firewall·verifier를 통과한다.
RAW = "raw_chunk"  # 원문 문단 P0123 (P + 문단 seq 4자리)
NOTE = "character_note"  # 장별 인물 노트 N0012 (N + 사전 노트 순번)
CHAPTER_SUMMARY = "chapter_summary"  # 장 요약 S0003 (S + 작품 안 장 순번)
SEGMENT_SUMMARY = "segment_summary"  # 10장 구간 요약 G001 (G + 구간 순번)

# 근거를 가져온 채널. 한 근거가 여러 채널에서 나오면 모두 기록한다(화면 "검색 정보", 평가).
CHANNEL_LABELS = {
    "dense": "신경망 임베딩",
    "bm25": "BM25",
    "dict": "인물 사전",
    "note": "인물 노트",
    "summary": "요약",
    "recent": "최근 원문",
    "context": "앞뒤 문단",
}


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
    content_type: str = RAW  # RAW | NOTE | CHAPTER_SUMMARY | SEGMENT_SUMMARY
    location: str = ""  # 파생 레코드처럼 "N권 M장"으로 표현하기 어려운 경우의 표시 이름
    # 질문마다 붙는 검색 정보. 검색기가 들고 있는 원본은 비워 두고, 근거로 쓸 때 `dataclasses.replace`로 복사본에 적는다.
    channels: tuple[str, ...] = ()
    mention_types: tuple[str, ...] = ()  # dict 채널이면 그 문단에서 질문 인물이 나온 mention type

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
