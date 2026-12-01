"""질문 속 이름 인식과 틀린 이름 제안 (CLAUDE.md §5.2).

- 이름 인식: `CharacterDict.recognize_spans` (cutoff 시점에 알려진 이름만, 사람마다 대표 ID).
- 모르는 이름: **조사가 붙은** 질문 낱말("영자는")의 앞부분(두 글자 이상) 중 **cutoff 이하 본문 어휘에 없고**,
  cutoff 이하 인물 이름과 **자모 편집거리 ≤ 2**인 것이 있으면 가장 가까운 이름을 제안한다. 이름과 닮지 않은 낱말,
  조사 없는 낱말("정리 좀", "리온?")은 무시한다.

판정에 쓰는 정보(본문 어휘, 인물 이름)는 모두 cutoff 이하이므로, 아직 나오지 않은 인물의 이름과
세상에 없는 이름은 같은 결과가 된다(불변 규칙 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .characters import CharacterDict, NameSpan, _suffix_ok
from .text import words

if TYPE_CHECKING:
    from .corpus import Corpus

MAX_JAMO_DISTANCE = 2
_HANGUL_BASE, _HANGUL_LAST = 0xAC00, 0xD7A3


def jamo(text: str) -> list[str]:
    """한글 음절을 초성·중성·종성 단위로 나눈다(종성 없으면 생략). 한글이 아닌 글자는 그대로."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if _HANGUL_BASE <= code <= _HANGUL_LAST:
            code -= _HANGUL_BASE
            out.append(f"i{code // 588}")
            out.append(f"m{(code % 588) // 28}")
            if code % 28:
                out.append(f"f{code % 28}")
        else:
            out.append(ch)
    return out


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def jamo_distance(a: str, b: str) -> int:
    return edit_distance(jamo(a), jamo(b))


def _is_hangul_word(word: str) -> bool:
    return all(_HANGUL_BASE <= ord(ch) <= _HANGUL_LAST for ch in word)


def _stems(word: str) -> list[str]:
    """낱말에서 이름일 수 있는 앞부분: 뒤가 비었거나 조사·어미인 두 글자 이상 접두사 ("영자는" → "영자는", "영자")."""
    return [word[:n] for n in range(len(word), 1, -1) if _suffix_ok(word[n:])]


@dataclass(frozen=True)
class UnknownName:
    word: str  # 질문에서 이름처럼 쓰였지만 cutoff 이하 본문에 없는 낱말 (조사를 뗀 형태)
    suggestion: str  # 가장 가까운 cutoff 이하 이름 표기
    char_id: str  # 제안한 이름의 인물 (대표 ID)
    distance: int


@dataclass
class NameAnalysis:
    spans: list[NameSpan] = field(default_factory=list)
    unknown: UnknownName | None = None

    @property
    def character_ids(self) -> list[str]:
        """질문 속 순서대로, 사람마다 대표 ID 하나."""
        return list(dict.fromkeys(s.char_id for s in self.spans))


class NameResolver:
    """질문의 이름을 인식하고, 인식하지 못한 이름 비슷한 낱말에는 이름을 제안한다."""

    def __init__(self, characters: CharacterDict, corpus: Corpus | None = None):
        self.characters = characters
        # 본문 낱말(원형과 조사를 뗀 형태) → 처음 나온 문단 seq
        self._word_first: dict[str, int] = {}
        if corpus is not None:
            for p in corpus.paragraphs:
                for w in words(p.text):
                    for form in {w, *_stems(w)}:
                        self._word_first.setdefault(form, p.sequence)

    def known_word(self, word: str, cutoff: int) -> bool:
        """cutoff 이하 본문에 나온 낱말인가."""
        return self._word_first.get(word, 10**9) <= cutoff

    def analyze(self, question: str, cutoff: int) -> NameAnalysis:
        spans = self.characters.recognize_spans(question, cutoff)
        # 인물을 하나라도 인식했으면 모르는 이름은 찾지 않는다(결정 순서 1: 인물 0명 + 모르는 이름).
        unknown = None if spans else self.unknown_name(question, cutoff)
        return NameAnalysis(spans, unknown)

    def unknown_name(self, question: str, cutoff: int) -> UnknownName | None:
        if not self._word_first:
            return None  # 본문 어휘를 모르면 판정하지 않는다.
        names = {
            form: ids
            for form, ids in self.characters.recognizable_names(cutoff).items()
            if " " not in form and _is_hangul_word(form)
        }
        if not names:
            return None
        best: tuple | None = None
        for word in words(question):
            stems = _stems(word)
            # 낱말 자체나 조사를 뗀 앞부분이 본문 낱말이면("어머니께서" → "어머니") 이름 오타가 아니다.
            if not _is_hangul_word(word) or any(self.known_word(s, cutoff) for s in [word, *stems]):
                continue
            # 조사가 붙은 앞부분만 이름 후보로 본다("영자는" → "영자"). 조사 없는 낱말은 본문에 없는 현대어
            # ("정리 좀" → 장로, "내용 짧게" → 부용)를 이름으로 오판해서 뺐다(2026-12-01 사용자 결정, §5.2).
            for stem in (s for s in stems if len(s) < len(word)):
                for form, ids in names.items():
                    if abs(len(form) - len(stem)) > 1:
                        continue
                    d = jamo_distance(stem, form)
                    if 0 < d <= MAX_JAMO_DISTANCE:
                        rep = self.characters.representative(sorted(ids)[0], cutoff)
                        weight = len(self.characters.paragraphs_of([rep], cutoff))
                        # 가까운 이름 → 자주 나온 인물 → 낱말이 긴 쪽(더 구체적인 일치) 순
                        key = (d, -weight, -len(stem), form)
                        if best is None or key < best[0]:
                            best = (key, UnknownName(stem, form, rep, d))
        return best[1] if best else None
