"""인물 사전 조회 (`characters.json` → `CharacterDict`, CLAUDE.md §5.1).

사전은 장 순서 추출(단계 3 `extraction.py`) 또는 손으로 만든 파일(`data/sample_characters.json`)에서 온다.
저장 내용은 "어느 문단(seq)에 어느 인물이 어떤 표기로 나왔는가"(`mentions`)가 전부이고, 나머지는 모두 계산한다.

- 이름 목록 = 그 인물의 `type == "name"` 표기들. 각 이름을 독자가 알게 되는 시점 = 그 표기의 첫 mention seq.
- 첫 등장 = 등장 문단의 최소 seq (저장하지 않는다).
- 정체 공개 = `identity_links` 중 `seq ≤ cutoff`인 것만으로 묶는다(`cluster`). 공개 전에는 별개 인물이다.
- 별칭 사전은 따로 없다.

모든 런타임 조회는 `cutoff`를 필수 인자로 받고, 계산 전에 `seq ≤ cutoff`로 거른다.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import config

if TYPE_CHECKING:
    from .corpus import Corpus

KINDS = ("named", "unnamed")
VALID_TYPES = config.ALL_MENTION_TYPES  # name / pronoun / description / omitted

# 질문 속 이름 뒤에 그대로 붙어도 이름으로 보는 말(조사·호칭). 낱말의 나머지가 이것과 정확히 같아야 한다.
_NAME_SUFFIXES = frozenset(
    {
        "에게서", "으로부터", "로부터", "에서", "에게", "한테", "께서", "으로", "까지", "부터", "처럼",
        "보다", "이라고", "라고", "이랑", "랑", "하고", "은", "는", "이", "가", "을", "를", "의", "에",
        "와", "과", "도", "로", "만", "야", "아", "님", "씨", "네", "들", "이야", "이지", "예요", "이에요",
    }
)
# 뒤에 활용 어미가 더 붙을 수 있는 말("영채였어", "형식한테서"). 두 글자 이상이거나 과거형이라 낱말과 헷갈리지 않는다.
_NAME_STEMS = (
    "이었", "였", "이에", "이라", "라고", "한테", "에게", "께서", "에서", "으로", "이랑", "하고", "처럼", "까지", "부터", "보다",
)
# 추출 사전에 이름(type=name)으로 들어갈 수 있지만 질문에서는 특정 인물을 가리키지 않는 일반 호칭.
# 『무정』 사전에 실제로 선생·형님·노형·언니·오빠·아씨·얘·할머니·노파가 이름 표기로 들어 있다(2026-12-01 확인).
# 질문 인식에서만 빼고 사전(등장 문단·future_terms)은 그대로 둔다.
GENERIC_FORMS = frozenset(
    {
        "선생", "선생님", "형", "형님", "노형", "언니", "오빠", "누나", "누님", "동생", "아씨", "아가씨", "얘", "애",
        "너", "자네", "당신", "할머니", "할아버지", "어머니", "어머님", "아버지", "아버님", "아저씨", "아주머니", "마님",
        "영감", "부인", "노파", "주인", "서방님", "도련님", "색시", "처녀", "총각", "학생", "기생", "아기", "아가",
    }
)


def is_recognizable_form(form: str) -> bool:
    """질문에서 인물 이름으로 인식할 표기인가: 두 글자 이상이고 일반 호칭이 아니다("배가 고파"의 "배" 같은 오인식 방지)."""
    return len(form.replace(" ", "")) >= 2 and form not in GENERIC_FORMS


@dataclass(frozen=True)
class NameSpan:
    """질문 속에서 인식한 이름 하나: question[start:end] == form, char_id는 대표 ID."""

    start: int
    end: int
    form: str
    char_id: str


@dataclass(frozen=True)
class Character:
    id: str
    kind: str  # named | unnamed (unnamed의 label은 짧은 묘사)
    label: str


@dataclass(frozen=True)
class Mention:
    seq: int
    char: str
    form: str | None  # omitted면 None
    type: str  # name | pronoun | description | omitted


@dataclass(frozen=True)
class ChapterNote:
    char: str
    chapter: tuple[int, int]
    seq: int  # 그 장 마지막 문단 seq (정보 상한)
    text: str


@dataclass(frozen=True)
class ChapterSummary:
    chapter: tuple[int, int]
    seq: int
    text: str


@dataclass(frozen=True)
class IdentityLink:
    a: str  # 알려져 있던 쪽 (예: 회색 기사)
    b: str  # 밝혀진 정체 (예: 카이든)
    seq: int  # 공개 문단
    evidence: str


@dataclass(frozen=True)
class CharacterOption:
    """인물 행적 탭의 선택지 하나. 정체가 공개된 인물은 하나로 묶인다."""

    id: str  # 대표 ID
    members: tuple[str, ...]
    name: str  # display_name(id, cutoff)
    other_names: tuple[str, ...]  # 같은 인물로 밝혀진 다른 인물의 이름
    paragraphs: int  # 등장 문단 수 (cutoff 이하)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or "가" <= ch <= "힣"


def _suffix_ok(rest: str) -> bool:
    """이름 뒤에 이어진 글자(같은 낱말 안)가 없거나 조사·어미로 시작하면 이름으로 본다."""
    # "형식이랑", "형식이와"처럼 받침 있는 이름 뒤에 붙는 "이"를 떼고도 본다.
    candidates = [rest] + ([rest[1:]] if rest.startswith("이") else [])
    return any(not r or r in _NAME_SUFFIXES or r.startswith(_NAME_STEMS) for r in candidates)


class CharacterDict:
    def __init__(
        self,
        characters: Iterable[Character],
        mentions: Iterable[Mention],
        chapter_notes: Iterable[ChapterNote] = (),
        chapter_summaries: Iterable[ChapterSummary] = (),
        identity_links: Iterable[IdentityLink] = (),
        series_id: str = "",
        series_title: str = "",
    ):
        self.characters: dict[str, Character] = {}
        for c in characters:
            if c.id in self.characters:
                raise ValueError(f"인물 ID가 중복됩니다: {c.id}")
            if c.kind not in KINDS:
                raise ValueError(f"{c.id}: 알 수 없는 kind {c.kind!r}")
            self.characters[c.id] = c
        self.mentions = sorted(mentions, key=lambda m: (m.seq, m.char, m.type, m.form or ""))
        for m in self.mentions:
            self._check_char(m.char, "mention")
            if m.type not in VALID_TYPES:
                raise ValueError(f"seq {m.seq}: 알 수 없는 mention type {m.type!r}")
            if (m.form is None) != (m.type == "omitted"):
                raise ValueError(f"seq {m.seq} {m.char}: omitted만 form이 없고, 나머지는 form이 있어야 합니다.")
        self.chapter_notes = sorted(chapter_notes, key=lambda n: (n.seq, n.char))
        for n in self.chapter_notes:
            self._check_char(n.char, "chapter_note")
        self.chapter_summary_list = sorted(chapter_summaries, key=lambda s: s.seq)
        self.identity_links = sorted(identity_links, key=lambda link: link.seq)
        for link in self.identity_links:
            self._check_char(link.a, "identity_link")
            self._check_char(link.b, "identity_link")
        self.series_id = series_id
        self.series_title = series_title
        # 이름 표기 → 처음 알게 되는 seq (인물별)
        self._name_first: dict[tuple[str, str], int] = {}
        for m in self.mentions:
            if m.type == "name":
                self._name_first.setdefault((m.form, m.char), m.seq)
        self._chapter_of: dict[int, tuple[int, int]] = {}
        self._text_first: dict[str, int] = {}

    def _check_char(self, char_id: str, where: str) -> None:
        if char_id not in self.characters:
            raise ValueError(f"{where}: 사전에 없는 인물 ID {char_id!r}")

    # ------------------------------------------------------------ load/save

    @classmethod
    def empty(cls) -> "CharacterDict":
        return cls([], [])

    @classmethod
    def from_dict(cls, data: dict) -> "CharacterDict":
        return cls(
            [Character(c["id"], c.get("kind", "named"), c["label"]) for c in data.get("characters", [])],
            [Mention(int(m["seq"]), m["char"], m.get("form"), m["type"]) for m in data.get("mentions", [])],
            [
                ChapterNote(n["char"], tuple(n["chapter"]), int(n["seq"]), n["text"])
                for n in data.get("chapter_notes", [])
            ],
            [ChapterSummary(tuple(s["chapter"]), int(s["seq"]), s["text"]) for s in data.get("chapter_summaries", [])],
            [
                IdentityLink(link["a"], link["b"], int(link["seq"]), link.get("evidence", ""))
                for link in data.get("identity_links", [])
            ],
            series_id=data.get("series_id", ""),
            series_title=data.get("series_title", ""),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharacterDict":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def bind(self, corpus: Corpus) -> None:
        """작품 구조를 연결한다: 공동 등장 창(window)이 장을 넘지 않게 하고, 이미 읽은 본문에 나온 문자열을 안다."""
        self._chapter_of = {p.sequence: (p.book_number, p.chapter_number) for p in corpus.paragraphs}
        forms = {form for form, _ in self._name_first} | {c.label for c in self.characters.values()}
        self._text_first = {}
        for form in forms:
            seq = next((p.sequence for p in corpus.paragraphs if form in p.text), None)
            if seq is not None:
                self._text_first[form] = seq

    def __len__(self) -> int:
        return len(self.characters)

    def __bool__(self) -> bool:
        return bool(self.characters)

    # ----------------------------------------------------------- identity

    def _active_links(self, cutoff: int) -> list[IdentityLink]:
        return [link for link in self.identity_links if link.seq <= cutoff]

    def cluster(self, char_id: str, cutoff: int) -> set[str]:
        """cutoff 시점에 같은 인물로 밝혀진 인물 ID들 (자기 자신 포함)."""
        links = self._active_links(cutoff)
        group, frontier = {char_id}, [char_id]
        while frontier:
            cur = frontier.pop()
            for link in links:
                for x, y in ((link.a, link.b), (link.b, link.a)):
                    if x == cur and y not in group:
                        group.add(y)
                        frontier.append(y)
        return group

    def representative(self, char_id: str, cutoff: int) -> str:
        """묶음의 대표 ID: 다른 인물의 '정체'로 밝혀진 쪽(링크의 b 방향 끝). 정하기 어려우면 먼저 나온 named."""
        group = self.cluster(char_id, cutoff)
        if len(group) == 1:
            return char_id
        hidden = {link.a for link in self._active_links(cutoff) if link.a in group}
        roots = [c for c in group if c not in hidden] or list(group)

        def order(c: str) -> tuple:
            first = self._first_mention_seq(c)
            return (self.characters[c].kind != "named", first if first is not None else 10**9, c)

        return min(roots, key=order)

    def expand(self, ids: Iterable[str], cutoff: int) -> set[str]:
        out: set[str] = set()
        for i in ids:
            if i in self.characters:
                out |= self.cluster(i, cutoff)
        return out

    def _people(self, ids: Iterable[str], cutoff: int) -> list[set[str]]:
        """ID 목록을 사람 단위로 묶는다(같은 인물로 밝혀진 ID는 한 사람)."""
        people: list[set[str]] = []
        for i in ids:
            if i not in self.characters:
                continue
            group = self.cluster(i, cutoff)
            if group not in people:
                people.append(group)
        return people

    # --------------------------------------------------------------- names

    def names_known(self, cutoff: int) -> dict[str, set[str]]:
        """cutoff 시점에 알려진 이름 표기 → 그 이름의 인물 ID들 (정체 공개로 확장하지 않은 원래 ID)."""
        out: dict[str, set[str]] = {}
        for (form, char), seq in self._name_first.items():
            if seq <= cutoff:
                out.setdefault(form, set()).add(char)
        return out

    def recognizable_names(self, cutoff: int) -> dict[str, set[str]]:
        """`names_known` 중 질문 인식에 쓰는 표기 (`is_recognizable_form`)."""
        return {form: ids for form, ids in self.names_known(cutoff).items() if is_recognizable_form(form)}

    def recognize(self, question: str, cutoff: int) -> list[str]:
        """질문에 나온 인물(사람마다 대표 ID 하나, 질문 속 순서). cutoff 시점에 알려진 이름만 인식한다.

        긴 표기부터 맞추고(최장 일치), 낱말 시작에서 시작해 뒤에 조사·어미만 붙은 경우만 받는다
        ("세라믹"의 "세라"는 이름이 아니다). 정체가 공개된 인물은 대표 ID로 바뀐다.
        일반 호칭("언니", "선생")과 한 글자 표기는 인식하지 않는다(`is_recognizable_form`).
        """
        out: list[str] = []
        for span in self.recognize_spans(question, cutoff):
            if span.char_id not in out:
                out.append(span.char_id)
        return out

    def recognize_spans(self, question: str, cutoff: int) -> list[NameSpan]:
        """`recognize`와 같은 규칙으로 찾은 이름의 위치 (질문 속 순서). 한 표기가 여러 인물이면 인물마다 하나씩."""
        known = self.recognizable_names(cutoff)
        taken: list[tuple[int, int]] = []
        hits: list[tuple[int, str]] = []
        for form in sorted(known, key=len, reverse=True):
            start = 0
            while (i := question.find(form, start)) != -1:
                start = i + 1
                end = i + len(form)
                if any(i < e and s < end for s, e in taken):
                    continue
                if i > 0 and _is_word_char(question[i - 1]):
                    continue
                rest_end = end
                while rest_end < len(question) and _is_word_char(question[rest_end]):
                    rest_end += 1
                if not _suffix_ok(question[end:rest_end]):
                    continue
                taken.append((i, end))
                hits.append((i, form))
        spans: list[NameSpan] = []
        for i, form in sorted(hits):
            reps = dict.fromkeys(self.representative(char, cutoff) for char in sorted(known[form]))
            spans.extend(NameSpan(i, i + len(form), form, rep) for rep in reps)
        return spans

    def find_in_query(self, question: str, cutoff: int) -> list[str]:
        """`recognize`의 옛 이름 (EntityCatalog 호환)."""
        return self.recognize(question, cutoff)

    def display_name(self, char_id: str, cutoff: int) -> str | None:
        """cutoff 시점에 독자가 이 인물을 부르는 이름. 아직 등장하지 않았으면 None.

        named: 대표 이름(label)을 알면 그것, 아니면 먼저 알게 된 이름 표기.
        unnamed: 등장했으면 label(짧은 묘사).
        """
        c = self.characters.get(char_id)
        if c is None:
            return None
        known = sorted((seq, form) for (form, ch), seq in self._name_first.items() if ch == char_id and seq <= cutoff)
        if c.kind == "named" and known:
            return c.label if any(form == c.label for _, form in known) else known[0][1]
        first = self._first_mention_seq(char_id)
        return c.label if first is not None and first <= cutoff else None

    def future_terms(self, cutoff: int) -> set[str]:
        """독자가 cutoff 시점에 아직 접하지 않은 이름 표기 (답변 검증의 금지어).

        - 이름 표기의 첫 mention seq가 cutoff보다 뒤이고, 그 시점에 다른 인물의 이름으로도 알려지지 않은 것.
        - 등장하지 않은 named 인물의 label.
        - 단, `bind` 후에는 이미 읽은 본문에 글자 그대로 나온 문자열은 뺀다(예: 부사 "우선"과 인물 "우선").
        """
        known = set(self.names_known(cutoff))
        future = {form for (form, _), seq in self._name_first.items() if seq > cutoff}
        for c in self.characters.values():
            first = self._first_mention_seq(c.id)
            if c.kind == "named" and (first is None or first > cutoff):
                future.add(c.label)
        future -= known
        return {t for t in future if self._text_first.get(t, 10**9) > cutoff}

    def name(self, char_id: str) -> str:
        """시점과 무관한 label. 사용자나 모델에게 보여 줄 때는 `display_name`을 쓴다."""
        return self.characters[char_id].label

    def kind(self, char_id: str) -> str:
        return self.characters[char_id].kind

    # ---------------------------------------------------------- paragraphs

    def _types(self, types: Iterable[str] | None) -> set[str]:
        return set(config.MENTION_TYPES if types is None else types)

    def _first_mention_seq(self, char_id: str) -> int | None:
        return next((m.seq for m in self.mentions if m.char == char_id), None)

    def _seqs(self, people: set[str], cutoff: int, types: set[str]) -> set[int]:
        return {m.seq for m in self.mentions if m.seq <= cutoff and m.char in people and m.type in types}

    def paragraphs_of(self, ids: Iterable[str], cutoff: int, types: Iterable[str] | None = None) -> list[int]:
        """인물(들) 중 누구라도 나오는 문단 seq (정체가 공개된 인물은 묶어서). 기본 type은 `config.MENTION_TYPES`."""
        return sorted(self._seqs(self.expand(ids, cutoff), cutoff, self._types(types)))

    def mentions_in(self, seq: int, ids: Iterable[str], cutoff: int, types: Iterable[str] | None = None) -> list[Mention]:
        """문단 하나에서 인물(들)이 나온 표기 (화면 강조·검색 정보용)."""
        if seq > cutoff:
            return []
        people, wanted = self.expand(ids, cutoff), self._types(types)
        return [m for m in self.mentions if m.seq == seq and m.char in people and m.type in wanted]

    def _near(self, a: int, b: int, window: int) -> bool:
        if abs(a - b) > window:
            return False
        # 작품 구조를 알면 창이 장을 넘지 않게 한다.
        return not self._chapter_of or self._chapter_of.get(a) == self._chapter_of.get(b)

    def co_paragraphs(
        self, ids: Iterable[str], cutoff: int, types: Iterable[str] | None = None, window: int = 1
    ) -> list[int]:
        """두 명 이상이 함께 나오는 문단 seq: 그 문단에 한 명이 나오고, 나머지 모두가 ±window 문단 안에 나온다.

        같은 인물로 밝혀진 ID는 한 사람으로 센다. 사람이 한 명뿐이면 그 사람의 등장 문단을 돌려준다.
        """
        wanted = self._types(types)
        people = self._people(ids, cutoff)
        if not people:
            return []
        seqs = [self._seqs(p, cutoff, wanted) for p in people]
        if len(seqs) == 1:
            return sorted(seqs[0])
        out: set[int] = set()
        for i, own in enumerate(seqs):
            for s in own:
                if all(any(self._near(s, t, window) for t in other) for j, other in enumerate(seqs) if j != i):
                    out.add(s)
        return sorted(out)

    def first_seq(
        self, ids: Iterable[str], cutoff: int, types: Iterable[str] | None = None, window: int = 1
    ) -> int | None:
        """첫 등장(한 명) 또는 첫 공동 등장(두 명 이상) 문단 seq."""
        ids = list(ids)
        found = self.co_paragraphs(ids, cutoff, types, window) if len(self._people(ids, cutoff)) > 1 else (
            self.paragraphs_of(ids, cutoff, types)
        )
        return found[0] if found else None

    # --------------------------------------------------------------- notes

    def notes_of(self, char_id: str, cutoff: int) -> list[ChapterNote]:
        """장별 행동 노트(정체가 공개된 인물은 묶어서), 시간순. 그 장을 다 읽은 노트만."""
        people = self.cluster(char_id, cutoff) if char_id in self.characters else set()
        return [n for n in self.chapter_notes if n.seq <= cutoff and n.char in people]

    def chapter_summaries(self, cutoff: int) -> list[ChapterSummary]:
        return [s for s in self.chapter_summary_list if s.seq <= cutoff]

    def character_options(self, cutoff: int, types: Iterable[str] | None = None) -> list[CharacterOption]:
        """인물 행적 탭의 목록: cutoff 시점에 등장한 인물만, 정체가 공개된 인물은 하나로, 등장 문단 수 순."""
        seen: set[str] = set()
        options: list[tuple[int, int, CharacterOption]] = []
        for char_id in self.characters:
            if char_id in seen:
                continue
            group = self.cluster(char_id, cutoff)
            seen |= group
            paragraphs = self.paragraphs_of(group, cutoff, types)
            if not paragraphs:
                continue
            rep = self.representative(char_id, cutoff)
            name = self.display_name(rep, cutoff) or self.name(rep)
            others = tuple(
                n for m in sorted(group - {rep}) if (n := self.display_name(m, cutoff)) and n != name
            )
            option = CharacterOption(rep, tuple(sorted(group)), name, others, len(paragraphs))
            options.append((-len(paragraphs), paragraphs[0], option))
        return [o for *_, o in sorted(options, key=lambda t: (t[0], t[1]))]

    # ------------------------------------------------------------- caching

    def fingerprint(self) -> str:
        """사전 내용의 해시. 사전이 바뀌면 이 사전으로 만든 요약 캐시를 다시 만든다."""
        payload = [
            sorted((c.id, c.kind, c.label) for c in self.characters.values()),
            [(m.seq, m.char, m.form, m.type) for m in self.mentions],
            [(link.a, link.b, link.seq) for link in self.identity_links],
        ]
        return hashlib.sha1(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
