"""화면에 보낼 데이터 (CLAUDE.md §5.4, §7 단계 6). Streamlit 없이 테스트할 수 있게 app.py에서 분리했다.

모든 함수는 cutoff를 받아 그 이하의 정보만 돌려준다. 브라우저로 가는 데이터는 여기서 이미 걸러져 있다(불변 규칙 7).

- `search_info`: 질문 탭 답변 아래 "검색 정보" (유형·의도·인식한 인물·채널·근거별 출처).
- `character_timeline`: 인물 행적 탭 (장별 노트 + 그 장에서 그 인물이 나온 문단, 표기 강조).
- `examples_for`: 작품별 예시 질문 중 지금 읽은 위치에서 물어도 되는 것.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .characters import CharacterDict, CharacterOption, Mention
from .corpus import Corpus, paragraph_id
from .models import CHANNEL_LABELS, CHAPTER_SUMMARY, NOTE, RAW, SEGMENT_SUMMARY, Chapter, Progress
from .router import LABELS

KIND_LABELS = {RAW: "원문", NOTE: "인물 노트", CHAPTER_SUMMARY: "장 요약", SEGMENT_SUMMARY: "구간 요약"}
MENTION_LABELS = {"name": "이름", "pronoun": "대명사", "description": "묘사", "omitted": "생략"}
METHOD_LABELS = {"embedding": "예시 질문 임베딩", "keyword": "키워드 규칙"}
MODE_LABELS = {
    "llm": "Claude 답변",
    "extractive": "검색 결과",
    "fallback": "검증 실패 → 안전 응답",
    "no_evidence": "근거 없음",
}

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~$])")


def escape_markdown(text: str) -> str:
    """소설 본문을 Markdown으로 보여 줄 때 서식 기호로 해석되지 않게 한다."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def _join(labels: dict[str, str], keys) -> str:
    return " · ".join(labels.get(k, k) for k in keys)


# ---------------------------------------------------------------- 검색 정보


@dataclass(frozen=True)
class EvidenceRow:
    chunk_id: str
    location: str
    kind: str  # 원문 | 인물 노트 | 장 요약 | 구간 요약
    channels: str  # 가져온 채널 (여럿이면 " · ")
    mention_types: str  # 인물 사전으로 가져온 문단이면 질문 인물이 나온 형태


@dataclass
class SearchInfo:
    query_type: str
    mode: str
    intent: str  # "행적·정리 (예시 질문 임베딩, 최고 유사도 0.71)"
    characters: list[str]  # 질문에서 인식한 인물 (cutoff 시점 이름)
    unknown: str  # 모르는 이름과 제안
    searched_question: str  # 모르는 이름 질문이면 그 낱말을 뺀 질문
    channels: str  # 이 질문에서 실제로 쓴 채널
    channel_counts: list[tuple[str, int]]  # 채널별 근거 수 (한 근거가 여러 채널이면 각각 센다)
    kind_counts: list[tuple[str, int]]  # 근거 종류별 수
    notes: list[str]  # 빠진 채널 사유, 검증 메모
    neighbors: list[str]  # 의도 분류에서 가장 가까웠던 예시 질문
    rows: list[EvidenceRow] = field(default_factory=list)


def search_info(answer, characters: CharacterDict, retrieval_note: bool = True) -> SearchInfo:
    """`Answer`에서 화면 "검색 정보"를 만든다. 인물 이름은 `display_name(id, cutoff)`로만 보여 준다.

    `retrieval_note=False`면 빠진 채널 사유를 넣지 않는다(앱 시작 때부터 꺼진 채널은 사이드바에 이미 적혀 있다).
    """
    route = answer.route
    cutoff = answer.cutoff
    intent, people, unknown, searched, neighbors = "", [], "", "", []
    if route is not None:
        r = route.intent
        detail = METHOD_LABELS.get(r.method, r.method)
        if r.top_sim is not None:
            detail += f", 최고 유사도 {r.top_sim:.2f}"
        intent = f"{r.label} ({detail})"
        people = [characters.display_name(i, cutoff) or i for i in route.character_ids]
        if route.unknown is not None:
            unknown = f"'{route.unknown.word}' → 혹시 '{route.unknown.suggestion}'?"
        neighbors = [f"{text} ({sim:.2f})" for _, text, sim in r.neighbors[:3]]
    if answer.asked and answer.asked != answer.question:
        searched = answer.asked

    rows = [
        EvidenceRow(
            c.chunk_id,
            c.location_label,
            KIND_LABELS.get(c.content_type, c.content_type),
            _join(CHANNEL_LABELS, c.channels),
            _join(MENTION_LABELS, c.mention_types),
        )
        for c in answer.evidence
    ]
    channel_counts = Counter(ch for c in answer.evidence for ch in c.channels)
    kind_counts = Counter(KIND_LABELS.get(c.content_type, c.content_type) for c in answer.evidence)
    notes = [n for n in (answer.retrieval_note if retrieval_note else "", answer.note) if n]
    return SearchInfo(
        query_type=LABELS[answer.query_type],
        mode=MODE_LABELS.get(answer.mode, answer.mode),
        intent=intent,
        characters=people,
        unknown=unknown,
        searched_question=searched,
        channels=" + ".join(CHANNEL_LABELS.get(c, c) for c in answer.channels),
        channel_counts=[(CHANNEL_LABELS.get(k, k), n) for k, n in _ordered(channel_counts, CHANNEL_LABELS)],
        kind_counts=[(k, n) for k, n in _ordered(kind_counts, {v: v for v in KIND_LABELS.values()})],
        notes=notes,
        neighbors=neighbors,
        rows=rows,
    )


def _ordered(counts: Counter, order: dict) -> list[tuple[str, int]]:
    known = [(k, counts[k]) for k in order if counts.get(k)]
    return known + sorted((k, n) for k, n in counts.items() if k not in order)


# ---------------------------------------------------------------- 인물 행적


@dataclass(frozen=True)
class TimelineParagraph:
    seq: int
    chunk_id: str
    text: str
    mentions: tuple[Mention, ...]  # 이 문단에서 그 인물이 나온 표기 (기본 MENTION_TYPES)

    @property
    def forms(self) -> list[str]:
        return list(dict.fromkeys(m.form for m in self.mentions if m.form))

    @property
    def types(self) -> list[str]:
        return list(dict.fromkeys(m.type for m in self.mentions))

    @property
    def markdown(self) -> str:
        return highlight(self.text, self.forms)


@dataclass(frozen=True)
class TimelineChapter:
    chapter: Chapter
    notes: tuple[str, ...]  # 그 장의 행동 노트 (정체가 공개된 인물은 묶은 것)
    paragraphs: tuple[TimelineParagraph, ...]

    @property
    def label(self) -> str:
        title = self.chapter.chapter_title
        return f"{self.chapter.label} · {title}" if title else self.chapter.label


def highlight(text: str, forms: list[str]) -> str:
    """본문 속 표기를 굵게 표시한 Markdown. 긴 표기를 먼저 맞추고 겹치지 않게 한다."""
    forms = sorted({f for f in forms if f}, key=len, reverse=True)
    if not forms:
        return escape_markdown(text)
    pattern = re.compile("|".join(re.escape(f) for f in forms))
    out, pos = [], 0
    for m in pattern.finditer(text):
        out.append(escape_markdown(text[pos : m.start()]))
        out.append(f"**{escape_markdown(m.group())}**")
        pos = m.end()
    out.append(escape_markdown(text[pos:]))
    return "".join(out)


def character_timeline(characters: CharacterDict, corpus: Corpus, char_id: str, cutoff: int) -> list[TimelineChapter]:
    """인물 행적 탭: cutoff 이하에서 그 인물(정체가 공개된 경우 묶어서)이 나온 장을 시간순으로.

    장마다 그 장의 노트와 그 인물이 나온 문단 원문을 준다. 노트만 있거나 문단만 있는 장도 넣는다.
    """
    by_seq = {p.sequence: p for p in corpus.paragraphs}
    chapters: dict[tuple[int, int], dict] = {}

    def slot(key: tuple[int, int]) -> dict:
        return chapters.setdefault(key, {"notes": [], "paragraphs": []})

    for note in characters.notes_of(char_id, cutoff):
        slot(tuple(note.chapter))["notes"].append(note.text)
    for seq in characters.paragraphs_of([char_id], cutoff):
        p = by_seq.get(seq)
        if p is None or seq > cutoff:
            continue
        mentions = tuple(characters.mentions_in(seq, [char_id], cutoff))
        slot((p.book_number, p.chapter_number))["paragraphs"].append(
            TimelineParagraph(seq, paragraph_id(seq), p.text, mentions)
        )

    out = []
    for key, item in chapters.items():
        try:
            chapter = corpus.chapter(*key)
        except KeyError:
            continue
        if chapter.sequence_end > cutoff:  # cutoff는 항상 장 끝이지만, 혹시 몰라 한 번 더 막는다.
            continue
        out.append(TimelineChapter(chapter, tuple(item["notes"]), tuple(item["paragraphs"])))
    return sorted(out, key=lambda t: t.chapter.sequence_start)


def option_label(option: CharacterOption) -> str:
    """인물 선택지 표시: "영채 (계월향) · 312문단"."""
    other = f" ({', '.join(option.other_names)})" if option.other_names else ""
    return f"{option.name}{other} · {option.paragraphs}문단"


def reveal_notes(characters: CharacterDict, corpus: Corpus, char_id: str, cutoff: int) -> list[str]:
    """이 인물에 대해 cutoff까지 밝혀진 정체 공개 (예: "'계월향'은 '영채'와 같은 인물로 밝혀졌어요 (1권 20장)")."""
    group = characters.cluster(char_id, cutoff) if char_id in characters.characters else set()
    out = []
    for link in characters.identity_links:
        if link.seq > cutoff or not ({link.a, link.b} & group):
            continue
        a = characters.display_name(link.a, cutoff) or characters.name(link.a)
        b = characters.display_name(link.b, cutoff) or characters.name(link.b)
        where = corpus.chapter_at(link.seq)
        out.append(f"'{a}'은(는) '{b}'와(과) 같은 인물로 밝혀졌어요" + (f" ({where.label})" if where else ""))
    return out


# ---------------------------------------------------------------- 예시 질문


@dataclass(frozen=True)
class Example:
    question: str
    after: tuple[int, int]  # 이 장까지 읽었을 때부터 보여 준다 (권, 장)
    scenario: str = ""  # CLAUDE.md §2 시나리오 번호 (S1…)


DEFAULT_EXAMPLES = (Example("지금까지 줄거리 요약해 줘", (1, 1)),)


def load_examples(path: str | Path) -> dict[str, list[Example]]:
    """`data/example_questions.json`: 작품(series_id)별 예시 질문."""
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        series: [Example(e["q"], tuple(e.get("after", (1, 1))), e.get("scenario", "")) for e in items]
        for series, items in data.get("series", {}).items()
    }


def examples_for(
    examples: dict[str, list[Example]], series_id: str, progress: Progress, characters: CharacterDict
) -> list[Example]:
    """지금 읽은 위치에서 보여 줄 예시 질문.

    `after` 장을 아직 안 읽었으면 빼고, 아직 나오지 않은 이름(`future_terms`)이 든 질문도 뺀다(예시 질문이 스포일러가 되지 않게).
    """
    items = examples.get(series_id) or list(DEFAULT_EXAMPLES)
    here = (progress.book_number, progress.chapter_number)
    future = characters.future_terms(progress.current_sequence) if characters else set()
    return [e for e in items if e.after <= here and not any(t in e.question for t in future)]
