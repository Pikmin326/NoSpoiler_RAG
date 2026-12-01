"""인물 사전 장 순서 추출 (CLAUDE.md §5.1) → `characters.json` v2 (조회는 `characters.CharacterDict`).

    python -m spoiler_rag.extraction --novel data/novels/mujeong --dry-run   # 예상 토큰·비용만 (API 호출 없음)
    python -m spoiler_rag.extraction --novel data/novels/mujeong --until 5   # 앞 5개 장만 추출 (비용 발생)
    python -m spoiler_rag.extraction --novel data/novels/mujeong             # 남은 장 전부 (이어서 하기)

원칙 (불변 규칙 3·4·5):
1. 장 순서 추출: 장 k의 LLM 입력은 장 k 본문 + k−1장까지의 사전뿐이다. 병렬화하지 않는다.
2. 위치는 코드가 부여: LLM은 장 안의 문단 번호 `p`만 말하고, `seq = 장 시작 seq + p − 1`은 코드가 계산한다.
3. 늦게 연결되는 쪽으로만 틀린다: 확실하지 않은 항목은 버리고 `rejected`에 사유를 남긴다.
   이미 다른 인물의 이름인 표기를 쓰거나(`type == name`) 정체 공개(`reveals`)를 보고하면, 별도 확인 호출이
   "본문에 명시"라고 답하고 근거 문장이 본문과 글자 그대로 맞을 때만 `identity_links`에 넣는다.
4. 자동 병합 금지: 새 인물의 이름이 기존 인물 이름과 같아도 합치지 않고 `warnings`에 남긴다.
5. 장마다 저장하고, 처리한 마지막 장까지의 원문과 프롬프트 버전이 같으면 이어서 한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Protocol

from .characters import KINDS, CharacterDict
from .config import ALL_MENTION_TYPES, MANUAL_CHARACTERS, PATHS, USAGE_LOG_PATH, paths_for
from .corpus import Corpus
from .llm import DEFAULT_MODEL
from .models import Chapter
from .usage import UsageLogger, describe_cost, estimate_tokens
from .verifier import META_SPOILER_PHRASES

PROMPT_VERSION = "dict-v1"  # 2026-12-01 『무정』 1~5장 시험 뒤 지시문 보강(한자 병기·생략 주어). 아직 확정 전이라 v1 유지
# 노트·요약에 들어가면 버리는 미래 암시 표현 (verifier의 메타 표현 + 아래).
# "결국"은 뺐다: 『무정』 126장 추출에서 걸린 5건이 모두 그 장 안의 결말("망설이다 결국 승낙하고")이었다.
# 그 장 본문에 같은 표현이 있으면 원문을 옮긴 것으로 보고 허용한다(_future_hint).
FUTURE_HINT_PHRASES = tuple(META_SPOILER_PHRASES) + ("훗날", "장차")

_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "「": '"', "」": '"', "『": '"', "』": '"'})
_ID = re.compile(r"^C\d{3,}$")
# 대명사 표기 뒤에 붙은 조사는 뗀다("그는" → "그"). 이름·묘사 표기는 아래 규칙을 따른다.
_PRONOUNS = ("그녀", "그이", "저이", "이이", "당신", "자기", "그", "저", "나", "너")
_PARTICLES = ("에게서", "에게", "한테", "께서", "에서", "으로", "와", "과", "은", "는", "이", "가", "을", "를", "의", "도", "만", "로")
# 이름 표기에서만 더 떼는 꼬리: 인용("박영채라고"), 친근한 "-이"+조사("형식이가"), 부름("영채야", "월향아").
# 뗀 결과가 아는 이름일 때만 뗀다.
_NAME_TAILS = (
    "이라고", "라고", "이라는", "라는", "이라", "이란", "이가", "이는", "이를", "이도", "이의", "이와", "이한테", "이에게",
    "아", "야",
) + _PARTICLES


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").translate(_QUOTES)).strip()


_HANJA_NOTE = re.compile(r"\s*[(（][^)）]*[)）]?")


def _clean(s: str) -> str:
    """정규화 + 괄호 병기 제거("신우선(申友善)" → "신우선") + 양끝 문장부호 제거."""
    return _HANJA_NOTE.sub("", _norm(s)).strip("\"'.,·[]()")


def has_future_hint(text: str, source: str = "") -> str | None:
    """`text`의 미래 암시 표현. `source`(그 장 본문)에도 있는 표현은 원문을 옮긴 것이라 보고 넘어간다."""
    return next((p for p in FUTURE_HINT_PHRASES if p in text and p not in source), None)


# ------------------------------------------------------------------ prompts

EXTRACTION_SYSTEM_PROMPT = """역할: 소설을 앞에서부터 한 장씩 읽으며 인물 사전을 만드는 정리자

규칙:
1. <chapter> 본문과 <known_characters>만 근거로 삼는다. 작품에 대한 사전 지식은 절대 쓰지 않는다(널리 알려진 작품이어도 마찬가지다). 이 장 이후의 일을 추측하지 않는다.
2. 인물은 사람(또는 사람처럼 말하고 행동하는 존재)만 넣는다. 장소·물건·집단은 넣지 않는다.
3. new_characters: <known_characters>에 없는 인물이 이 장에 처음 나오면 넣는다. key는 N1, N2, … 순서로 붙인다.
   - 본문에 이름이 나오면 kind="named", name은 본문에 적힌 한글 이름 그대로 쓴다. 뒤에 붙은 조사와 괄호 속 한자 병기는 뗀다("신우선(申友善)이가" → "신우선").
   - 이름 없이 묘사로만 나오면 kind="unnamed", name은 짧은 묘사(예: "검은 옷의 남자").
   - note는 이 장까지 읽은 독자가 아는 범위의 한 줄 설명.
   - 이름을 숨긴 인물이나 정체가 밝혀지지 않은 인물은 별개의 인물로 등록한다. 같은 사람일 것 같다는 추측으로 기존 인물에 붙이지 않는다.
4. paragraphs: 인물이 나오는 모든 문단을 문단 번호(p, 본문의 [번호])로 적고, mentions에 그 문단에서 누가 어떤 표기로 나왔는지 적는다.
   - who: <known_characters>의 ID(C001 …) 또는 new_characters의 key(N1 …).
   - type: name(이름·호칭: "형식", "이 선생", "모르간 영주") / pronoun(대명사: 그, 그녀, 저이, 나) / description(묘사: "그 남자", "형식의 친구", "늙은 등대지기") / omitted(그 문단에 그 인물을 가리키는 이름·대명사·묘사가 하나도 없지만, 주어가 생략된 채 그 인물이 말하거나 행동함).
   - 이름이 일반 낱말과 글자가 같아도(예: 부사와 같은 이름) 그 자리에서 인물을 가리키면 name으로 적는다.
   - form: 본문에 적힌 글자 그대로 옮기고 뒤에 붙은 조사와 괄호 속 한자 병기는 뗀다. omitted이면 null.
   - 같은 문단에서 같은 인물이 여러 표기로 나오면 표기마다 한 줄씩 적는다. 같은 표기는 한 번만 적는다.
   - 여러 사람을 한꺼번에 가리키는 표현("두 사람은")은 가리키는 인물마다 한 줄씩 적는다.
   - 대화 속에서 이름만 언급되는 인물도 그 문단에 나온 것으로 적는다.
   - 대명사·묘사·생략 주어는 이 장까지 읽은 독자가 누구인지 분명히 알 수 있을 때만 연결한다. 애매하면 넣지 않는다.
5. chapter_notes: 이 장에 나온 인물마다 "이 장에서 한 일"을 1~2문장으로 쓴다. 이 장 본문에 있는 일만 쓴다.
6. chapter_summary: 이 장의 줄거리를 3~5문장으로 쓴다.
7. 노트와 요약에는 이후 전개를 암시하는 표현("훗날", "장차", "결국", "나중에 밝혀지는")을 쓰지 않는다.
8. reveals: 지금까지 서로 다른 인물로 기록된 두 인물이 같은 사람이라는 사실이 이 장 본문에 명시적으로 서술될 때만 넣는다(예: 이름을 숨기던 인물이 본명을 밝힘). known_as에는 원래 알려져 있던 인물의 ID, true_name에는 밝혀진 정체 인물의 ID 또는 key를 적는다. quote에는 그 사실을 밝히는 문장을 본문 그대로 옮긴다. 암시·의심·정황·독자의 추측은 넣지 않는다.
9. 확실하지 않으면 넣지 않는다. 빠뜨리는 것은 괜찮지만 잘못 연결하는 것은 안 된다."""

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "new_characters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "name": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["key", "kind", "name", "note"],
                "additionalProperties": False,
            },
        },
        "paragraphs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "p": {"type": "integer"},
                    "mentions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "who": {"type": "string"},
                                "form": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                "type": {"type": "string", "enum": list(ALL_MENTION_TYPES)},
                            },
                            "required": ["who", "form", "type"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["p", "mentions"],
                "additionalProperties": False,
            },
        },
        "chapter_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"who": {"type": "string"}, "text": {"type": "string"}},
                "required": ["who", "text"],
                "additionalProperties": False,
            },
        },
        "chapter_summary": {"type": "string"},
        "reveals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "known_as": {"type": "string"},
                    "true_name": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["known_as", "true_name", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["new_characters", "paragraphs", "chapter_notes", "chapter_summary", "reveals"],
    "additionalProperties": False,
}

CONFIRM_SYSTEM_PROMPT = """역할: 소설 본문 한 장만 보고 사실 여부를 판정하는 검토자

규칙:
1. <chapter> 본문만 근거로 삼는다. 작품에 대한 사전 지식과 추측은 쓰지 않는다.
2. 두 인물이 같은 사람이라는 사실이 본문에 명시적으로 서술되어 있으면 explicit=true, 암시·의심·정황뿐이면 false다.
3. explicit=true이면 quote에 그 사실을 밝히는 문장을 본문 그대로 옮긴다(문단 번호는 빼고). false이면 quote는 빈 문자열이다."""

CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {"explicit": {"type": "boolean"}, "quote": {"type": "string"}},
    "required": ["explicit", "quote"],
    "additionalProperties": False,
}


def chapter_block(chapter: Chapter, paragraphs: list[str]) -> str:
    title = f' title="{chapter.chapter_title}"' if chapter.chapter_title else ""
    body = "\n".join(f"[{i}] {text}" for i, text in enumerate(paragraphs, 1))
    return f'<chapter label="{chapter.label}"{title}>\n{body}\n</chapter>'


def build_extraction_prompt(chapter: Chapter, paragraphs: list[str], known_lines: list[str]) -> str:
    known = "\n".join(known_lines) if known_lines else "(아직 없음)"
    return (
        f"<known_characters>\n{known}\n</known_characters>\n\n"
        f"{chapter_block(chapter, paragraphs)}\n\n"
        "<task>이 장을 규칙에 따라 기록하라.</task>"
    )


def build_confirm_prompt(chapter: Chapter, paragraphs: list[str], name_a: str, name_b: str) -> str:
    return (
        f"{chapter_block(chapter, paragraphs)}\n\n"
        f"<question>이 본문에 '{name_a}'와(과) '{name_b}'가 같은 사람이라는 사실이 명시적으로 서술되어 있는가?</question>"
    )


# ---------------------------------------------------------------- extractor


class CharacterExtractor(Protocol):
    model: str
    input_tokens: int
    output_tokens: int

    def extract(self, label: str, prompt: str) -> dict: ...

    def confirm(self, label: str, prompt: str) -> dict: ...  # {"explicit": bool, "quote": str}


class ClaudeCharacterExtractor:
    """Claude 구조화 출력(`output_config.format`)으로 장 하나를 추출한다. 호출마다 토큰을 `usage`에 기록한다."""

    def __init__(self, client, model: str = DEFAULT_MODEL, effort: str = "medium", usage: UsageLogger | None = None):
        self.client = client
        self.model = model
        self.effort = effort
        self.usage = usage
        self.input_tokens = 0
        self.output_tokens = 0

    def _call(self, task: str, system: str, prompt: str, schema: dict, max_tokens: int) -> dict:
        # 출력(사고 토큰 포함)이 길 수 있어 스트리밍으로 받는다(긴 요청의 HTTP 시간 초과 방지).
        with self.client.messages.stream(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            response = stream.get_final_message()
        usage = response.usage
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        if self.usage is not None:
            self.usage.record(task, self.model, usage.input_tokens, usage.output_tokens)
        if response.stop_reason == "refusal":
            raise RuntimeError("모델이 요청을 거절했습니다.")
        if response.stop_reason == "max_tokens":
            raise RuntimeError(f"응답이 max_tokens({max_tokens})에서 잘렸습니다.")
        text = next(b.text for b in response.content if b.type == "text")
        return json.loads(text)

    def extract(self, label: str, prompt: str) -> dict:
        return self._call("extraction:chapter", EXTRACTION_SYSTEM_PROMPT, prompt, EXTRACTION_SCHEMA, 64000)

    def confirm(self, label: str, prompt: str) -> dict:
        return self._call("extraction:confirm", CONFIRM_SYSTEM_PROMPT, prompt, CONFIRM_SCHEMA, 16000)


def try_create_extractor(
    model: str = DEFAULT_MODEL, usage: UsageLogger | None = None
) -> tuple[CharacterExtractor | None, str]:
    from .llm import try_create_claude

    generator, reason = try_create_claude(model)
    if generator is None:
        return None, reason
    return ClaudeCharacterExtractor(generator.client, model, usage=usage), ""


# ------------------------------------------------------------------ builder


@dataclass
class ExtractionReport:
    processed: int = 0
    skipped: int = 0
    new_characters: int = 0
    mentions: int = 0
    links: int = 0
    confirm_calls: int = 0
    rejected: int = 0
    warnings: int = 0
    error: str = ""
    restarted: bool = False
    chapters: list[str] = field(default_factory=list)


@dataclass
class _Pending:
    """한 장 응답을 검증하는 동안의 임시 상태."""

    new: dict[str, dict] = field(default_factory=dict)  # key → {"kind", "label", "note"}
    mentions: list[dict] = field(default_factory=list)  # {"seq", "who", "form", "type"} (who는 ID 또는 key)
    conflicts: dict[tuple[str, str], list[dict]] = field(default_factory=dict)  # (이름 주인, who) → mention들
    reveals: list[tuple[str, str]] = field(default_factory=list)  # (a, b)


class CharacterExtractionBuilder:
    """장 순서대로 추출해 인물 사전을 만든다. 장마다 저장하므로 중간에 멈춰도 이어서 할 수 있다.

    `reference`를 주면 노트·요약 검사에서 그 사전의 미래 이름(`future_terms`)도 금지어로 쓴다(테스트·재추출용).
    참조 사전이 없어도 매 실행 끝에 지금까지의 사전으로 미래 이름을 다시 검사한다(`scrub_future_terms`).
    """

    def __init__(
        self,
        corpus: Corpus,
        extractor: CharacterExtractor,
        state: dict | None = None,
        reference: CharacterDict | None = None,
    ):
        self.corpus = corpus
        self.extractor = extractor
        self.reference = reference
        self.characters: list[dict] = []
        self.mentions: list[dict] = []
        self.chapter_notes: list[dict] = []
        self.chapter_summaries: list[dict] = []
        self.identity_links: list[dict] = []
        self.rejected: list[dict] = []
        self.warnings: list[dict] = []
        self.processed: list[tuple[int, int]] = []
        self.restarted = False
        self._paragraphs = {
            (ch.book_number, ch.chapter_number): [
                p.text for p in corpus.paragraphs if ch.sequence_start <= p.sequence <= ch.sequence_end
            ]
            for ch in corpus.chapters
        }
        self._hashes = self._cumulative_hashes()
        self._dict: CharacterDict | None = None
        if state:
            self._restore(state)

    # ---------------------------------------------------------- 저장/복원

    def _cumulative_hashes(self) -> dict[tuple[int, int], str]:
        out = {}
        h = hashlib.sha1(PROMPT_VERSION.encode())
        for ch in self.corpus.chapters:
            for text in self._paragraphs[(ch.book_number, ch.chapter_number)]:
                h.update(text.encode("utf-8"))
                h.update(b"\0")
            out[(ch.book_number, ch.chapter_number)] = h.copy().hexdigest()[:16]
        return out

    def _restore(self, state: dict) -> None:
        meta = state.get("extraction") or {}
        processed = [tuple(x) for x in meta.get("processed_chapters", [])]
        # 처리했던 마지막 장까지의 원문이 그대로이고 프롬프트 버전이 같을 때만 이어서 한다.
        if (
            not processed
            or meta.get("prompt_version") != PROMPT_VERSION
            or self._hashes.get(processed[-1]) != meta.get("source_hash")
        ):
            self.restarted = bool(processed)
            return
        self.processed = processed
        self.characters = [
            {"id": c["id"], "kind": c["kind"], "label": c["label"], "note": c.get("note", "")}
            for c in state.get("characters", [])
        ]
        self.mentions = list(state.get("mentions", []))
        self.chapter_notes = list(state.get("chapter_notes", []))
        self.chapter_summaries = list(state.get("chapter_summaries", []))
        self.identity_links = list(state.get("identity_links", []))
        self.rejected = list(state.get("rejected", []))
        self.warnings = list(state.get("warnings", []))

    def to_dict(self) -> dict:
        last = self.processed[-1] if self.processed else None
        first: dict[str, int] = {}
        for m in self.mentions:
            first[m["char"]] = min(first.get(m["char"], m["seq"]), m["seq"])
        return {
            "version": 2,
            "series_id": self.corpus.series_id,
            "series_title": self.corpus.series_title,
            "extraction": {
                "model": self.extractor.model,
                "prompt_version": PROMPT_VERSION,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "processed_chapters": [list(x) for x in self.processed],
                "source_hash": self._hashes.get(last) if last else None,
                "complete": len(self.processed) == len(self.corpus.chapters),
            },
            # first_seq는 사람이 읽기 위한 값이다. CharacterDict는 읽지 않고 mention에서 계산한다.
            "characters": [{**c, "first_seq": first.get(c["id"])} for c in self.characters],
            "mentions": sorted(self.mentions, key=lambda m: (m["seq"], m["char"], m["type"], m["form"] or "")),
            "chapter_notes": self.chapter_notes,
            "chapter_summaries": self.chapter_summaries,
            "identity_links": self.identity_links,
            "rejected": self.rejected,
            "warnings": self.warnings,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(
        cls, corpus: Corpus, extractor: CharacterExtractor, path: str | Path, reference: CharacterDict | None = None
    ) -> "CharacterExtractionBuilder":
        state = None
        if Path(path).exists():
            try:
                state = json.loads(Path(path).read_text(encoding="utf-8"))
            except ValueError:
                state = None
        return cls(corpus, extractor, state, reference)

    def character_dict(self) -> CharacterDict:
        """지금까지의 사전 (코퍼스에 bind된 상태)."""
        if self._dict is None:
            self._dict = CharacterDict.from_dict(self.to_dict())
            self._dict.bind(self.corpus)
        return self._dict

    def _changed(self) -> None:
        self._dict = None

    # ------------------------------------------------------------ 도우미

    def _label(self, char_id: str) -> str:
        return next(c["label"] for c in self.characters if c["id"] == char_id)

    def known_lines(self) -> list[str]:
        """`<known_characters>` 한 줄에 한 명: `C001 | 이형식; 형식; 이 선생 | 설명 | 같은 인물: C006`."""
        cd = self.character_dict()
        end = 10**9  # 지금까지 처리한 장 전부 (모두 현재 장보다 앞이다)
        names: dict[str, list[str]] = {}
        for m in cd.mentions:
            if m.type == "name" and m.form not in names.setdefault(m.char, []):
                names[m.char].append(m.form)
        lines = []
        for c in self.characters:
            forms = [c["label"]] + [f for f in names.get(c["id"], []) if f != c["label"]]
            shown = "; ".join(forms) if c["kind"] == "named" else f"(이름 없음) {c['label']}"
            line = f"{c['id']} | {shown} | {c.get('note') or '-'}"
            same = sorted(cd.cluster(c["id"], end) - {c["id"]})
            if same:
                line += f" | 같은 인물: {', '.join(same)}"
            lines.append(line)
        return lines

    def _reject(self, chapter: Chapter, item: str, reason: str, report: ExtractionReport) -> None:
        self.rejected.append({"chapter": [chapter.book_number, chapter.chapter_number], "item": item, "reason": reason})
        report.rejected += 1

    def _warn(self, chapter: Chapter, item: str, reason: str, report: ExtractionReport) -> None:
        self.warnings.append({"chapter": [chapter.book_number, chapter.chapter_number], "item": item, "reason": reason})
        report.warnings += 1

    def _next_id(self, used: set[str]) -> str:
        nums = [int(c[1:]) for c in used if _ID.match(c)]
        return f"C{(max(nums) if nums else 0) + 1:03d}"

    @staticmethod
    def _clean_form(form: str, kind: str, names: set[str]) -> str:
        """표기 정규화와 조사 제거. 이름은 조사를 뗀 결과가 아는 이름일 때만, 대명사는 정해진 대명사일 때만 뗀다.
        묘사 표기는 그대로 둔다("늙은이"를 "늙은"으로 자르지 않도록). 어느 쪽이든 본문 포함 검사는 따로 한다."""
        form = _clean(form)
        if kind == "name" and form not in names:
            for particle in _NAME_TAILS:
                if form.endswith(particle) and form[: -len(particle)] in names:
                    return form[: -len(particle)]
        if kind == "pronoun" and form not in _PRONOUNS:
            for pronoun in _PRONOUNS:
                if form.startswith(pronoun) and form[len(pronoun):] in _PARTICLES:
                    return pronoun
        return form

    def _resolve_ref(self, ref: str, pending: _Pending, cd: CharacterDict) -> str | None:
        """reveals의 known_as/true_name: ID·key를 우선, 아니면 이름(알려진 이름 또는 새 인물 이름)으로 하나를 찾는다."""
        ref = _clean(ref)
        if ref in cd.characters or ref in pending.new:
            return ref
        owners = set(cd.names_known(10**9).get(ref, set()))
        owners |= {c["id"] for c in self.characters if c["label"] == ref}
        owners |= {k for k, v in pending.new.items() if v["label"] == ref}
        return next(iter(owners)) if len(owners) == 1 else None

    def _future_hint(self, text: str, cutoff: int, source: str = "") -> str | None:
        hint = has_future_hint(text, source)
        if hint:
            return f"미래 암시 표현 '{hint}'"
        if self.reference is not None:
            term = next((t for t in sorted(self.reference.future_terms(cutoff)) if t in text), None)
            if term:
                return f"그 장 시점의 미래 이름 '{term}'"
        return None

    # ------------------------------------------------------ 한 장 반영

    def _apply(self, chapter: Chapter, result: dict, report: ExtractionReport) -> None:
        where = (chapter.book_number, chapter.chapter_number)
        paras = self._paragraphs[where]
        norm_paras = [_norm(t) for t in paras]
        chapter_text = " ".join(norm_paras)
        cd = self.character_dict()
        known_names = set(cd.names_known(10**9)) | {c["label"] for c in self.characters if c["kind"] == "named"}
        pending = _Pending()

        def items(key: str) -> list:
            value = result.get(key) or []
            if not isinstance(value, list):
                self._reject(chapter, key, "목록이 아닌 응답", report)
                return []
            return [v for v in value if isinstance(v, dict)]

        # 1) 새 인물 (아직 ID를 주지 않는다. 이 장에서 등장 문단이 하나도 남지 않으면 버린다.)
        for item in items("new_characters"):
            key, kind, name = _clean(str(item.get("key", ""))), item.get("kind"), _clean(str(item.get("name", "")))
            note = _norm(str(item.get("note", "")))
            if not key or key in pending.new or key in cd.characters:
                self._reject(chapter, f"{key} {name}", "새 인물 key가 비었거나 중복", report)
                continue
            if kind not in KINDS or not name:
                self._reject(chapter, f"{key} {name}", "kind나 이름이 올바르지 않음", report)
                continue
            if kind == "named" and _norm(name) not in chapter_text:
                self._reject(chapter, f"{key} {name}", "본문에 없는 이름", report)
                continue
            if kind == "named" and name in known_names:
                self._warn(chapter, f"{key} {name}", "기존 인물과 이름이 같음 (자동 병합하지 않음)", report)
            reason = self._future_hint(note, chapter.sequence_end, chapter_text)
            if reason:
                self._reject(chapter, f"{name} 설명: {note}", reason, report)
                note = ""
            pending.new[key] = {"kind": kind, "label": name, "note": note}

        new_names = {v["label"] for v in pending.new.values() if v["kind"] == "named"}
        # 조사를 뗄 때 기준으로 삼는 표기: 아는 이름 + 모든 인물 label(이름 없는 인물의 "노파"도 "노파는"에서 떼도록)
        strip_names = (
            known_names | new_names | {c["label"] for c in self.characters} | {v["label"] for v in pending.new.values()}
        )
        name_owners: dict[str, set[str]] = {}
        for form, owners in cd.names_known(10**9).items():
            name_owners.setdefault(form, set()).update(owners)
        for c in self.characters:
            if c["kind"] == "named":
                name_owners.setdefault(c["label"], set()).add(c["id"])

        # 2) 문단별 mention
        seen: set[tuple] = set()
        for item in items("paragraphs"):
            p = item.get("p")
            if not isinstance(p, int) or not 1 <= p <= len(paras):
                self._reject(chapter, f"p={p}", f"문단 번호가 1..{len(paras)} 밖", report)
                continue
            seq = chapter.sequence_start + p - 1
            for m in item.get("mentions") or []:
                if not isinstance(m, dict):
                    continue
                who, mtype = _clean(str(m.get("who", ""))), m.get("type")
                label = f"[{p}] {who} {m.get('form')!r} {mtype}"
                if who not in cd.characters and who not in pending.new:
                    self._reject(chapter, label, "존재하지 않는 인물 ID", report)
                    continue
                if mtype not in ALL_MENTION_TYPES:
                    self._reject(chapter, label, "알 수 없는 type", report)
                    continue
                form = None
                if mtype != "omitted":
                    form = self._clean_form(str(m.get("form") or ""), mtype, strip_names)
                    if not form:
                        self._reject(chapter, label, "표기가 비어 있음", report)
                        continue
                    if _norm(form) not in norm_paras[p - 1]:
                        self._reject(chapter, label, "표기가 그 문단 본문에 없음", report)
                        continue
                key = (seq, who, form, mtype)
                if key in seen:
                    continue
                seen.add(key)
                mention = {"seq": seq, "who": who, "form": form, "type": mtype}
                if mtype == "name":
                    same = cd.cluster(who, 10**9) if who in cd.characters else {who}
                    others = sorted(name_owners.get(form, set()) - same)
                    if others:
                        # 이미 다른 인물의 이름인 표기 → 정체 공개 후보. 확인을 통과해야 받는다.
                        for owner in others:
                            pending.conflicts.setdefault((owner, who), []).append(mention)
                        continue
                pending.mentions.append(mention)

        # 3) 정체 공개 보고
        for item in items("reveals"):
            a = self._resolve_ref(str(item.get("known_as", "")), pending, cd)
            b = self._resolve_ref(str(item.get("true_name", "")), pending, cd)
            label = f"{item.get('known_as')} = {item.get('true_name')}"
            if a is None or b is None or a == b:
                self._reject(chapter, label, "정체 공개 대상 인물을 특정할 수 없음", report)
                continue
            if a in pending.new and b not in pending.new:
                a, b = b, a  # 원래 알려져 있던 쪽(기존 인물)이 a
            pending.reveals.append((a, b))

        # 4) 확인 호출: 쌍마다 한 번
        def display(ref: str) -> str:
            return pending.new[ref]["label"] if ref in pending.new else self._label(ref)

        confirmed: dict[tuple[str, str], tuple[int, str]] = {}
        pairs = list(dict.fromkeys(list(pending.reveals) + list(pending.conflicts)))
        for a, b in pairs:
            if a in cd.characters and b in cd.characters and b in cd.cluster(a, 10**9):
                continue
            label = f"{display(a)} = {display(b)}"
            b_kind = pending.new[b]["kind"] if b in pending.new else cd.kind(b)
            if b_kind == "named" and _norm(display(b)) not in chapter_text:
                self._reject(chapter, label, "밝혀진 이름이 이 장 본문에 없음", report)
                continue
            report.confirm_calls += 1
            answer = self.extractor.confirm(chapter.label, build_confirm_prompt(chapter, paras, display(a), display(b)))
            quote = _norm(str(answer.get("quote", "")))
            if not answer.get("explicit"):
                self._reject(chapter, label, "확인 단계: 본문에 명시적 서술 없음", report)
                continue
            hit = next((i for i, t in enumerate(norm_paras) if len(quote) >= 4 and quote in t), None)
            if hit is None:
                self._reject(chapter, label, "확인 단계: 근거 문장이 본문(한 문단)과 일치하지 않음", report)
                continue
            confirmed[(a, b)] = (chapter.sequence_start + hit, quote)

        for (owner, who), conflict_mentions in pending.conflicts.items():
            if (owner, who) in confirmed:
                # 표기는 원래 주인의 이름으로 남긴다. 두 인물은 링크로 묶인다.
                pending.mentions += [{**m, "who": owner} for m in conflict_mentions]
            else:
                for m in conflict_mentions:
                    self._reject(
                        chapter,
                        f"[{m['seq'] - chapter.sequence_start + 1}] {who} {m['form']!r} name",
                        f"다른 인물({owner})의 이름 (정체 공개 확인을 통과하지 못함)",
                        report,
                    )

        # 5) 등장 문단이 없는 새 인물은 버리고, 남은 새 인물에 ID를 준다.
        refs_with_mentions = {m["who"] for m in pending.mentions}
        id_of: dict[str, str] = {c["id"]: c["id"] for c in self.characters}
        used = set(id_of)
        for key, info in pending.new.items():
            if key not in refs_with_mentions:
                self._reject(chapter, f"{key} {info['label']}", "새 인물의 등장 문단이 없음", report)
                continue
            new_id = self._next_id(used)
            used.add(new_id)
            id_of[key] = new_id
            self.characters.append({"id": new_id, **info})
            report.new_characters += 1

        dedup: set[tuple] = set()
        for m in pending.mentions:
            char = id_of.get(m["who"])
            key = (m["seq"], char, m["form"], m["type"])
            if char is None or key in dedup:
                continue
            dedup.add(key)
            self.mentions.append({"seq": m["seq"], "char": char, "form": m["form"], "type": m["type"]})
            report.mentions += 1

        for (a, b), (seq, quote) in confirmed.items():
            if a in id_of and b in id_of:
                self.identity_links.append({"a": id_of[a], "b": id_of[b], "seq": seq, "evidence": quote})
                report.links += 1
        self._changed()

        # 6) 장별 노트·장 요약 (정보 상한 seq = 장 마지막 문단)
        appeared = {m["char"] for m in self.mentions if chapter.sequence_start <= m["seq"] <= chapter.sequence_end}
        notes: dict[str, list[str]] = {}
        for item in items("chapter_notes"):
            ref, text = _clean(str(item.get("who", ""))), _norm(str(item.get("text", "")))
            char = id_of.get(ref)
            if char is None:
                self._reject(chapter, f"노트 {ref}", "존재하지 않는 인물 ID", report)
            elif char not in appeared:
                self._reject(chapter, f"노트 {ref}: {text}", "이 장에 등장하지 않은 인물", report)
            elif not text:
                continue
            elif reason := self._future_hint(text, chapter.sequence_end, chapter_text):
                self._reject(chapter, f"노트 {ref}: {text}", reason, report)
            else:
                notes.setdefault(char, []).append(text)
        for char, texts in notes.items():
            self.chapter_notes.append(
                {"char": char, "chapter": list(where), "seq": chapter.sequence_end, "text": " ".join(texts)}
            )
        summary = _norm(str(result.get("chapter_summary", "")))
        if summary:
            reason = self._future_hint(summary, chapter.sequence_end, chapter_text)
            if reason:
                self._reject(chapter, f"장 요약: {summary}", reason, report)
            else:
                self.chapter_summaries.append({"chapter": list(where), "seq": chapter.sequence_end, "text": summary})

    def scrub_future_terms(self, report: ExtractionReport | None = None) -> int:
        """지금까지의 사전으로 노트·요약·인물 설명을 다시 검사해, 그 시점의 미래 이름이 든 것을 버린다.

        장 k를 추출할 때는 k 이후의 이름을 모르므로(사전 지식으로 쓴 이름) 뒤에서 다시 걸러야 한다.
        """
        cd = self.character_dict()
        cache: dict[int, set[str]] = {}

        def bad(text: str, cutoff: int) -> str | None:
            terms = cache.setdefault(cutoff, cd.future_terms(cutoff))
            return next((t for t in sorted(terms) if t in text), None)

        removed = 0
        for kind, records in (("노트", self.chapter_notes), ("장 요약", self.chapter_summaries)):
            kept = []
            for r in records:
                term = bad(r["text"], r["seq"])
                if term:
                    removed += 1
                    self.rejected.append(
                        {"chapter": r["chapter"], "item": f"{kind}: {r['text']}", "reason": f"그 장 시점의 미래 이름 '{term}'"}
                    )
                else:
                    kept.append(r)
            records[:] = kept
        first = {}
        for m in cd.mentions:
            first.setdefault(m.char, m.seq)
        for c in self.characters:
            # 인물 설명은 그 인물이 처음 나온 장을 다 읽은 뒤에 쓴 것이다 → 그 장 끝 기준.
            ch = self.corpus.chapter_at(first.get(c["id"], 0))
            term = bad(c.get("note", ""), ch.sequence_end if ch else 0) if c.get("note") else None
            if term:
                removed += 1
                self.rejected.append(
                    {
                        "chapter": [ch.book_number, ch.chapter_number] if ch else [0, 0],
                        "item": f"{c['label']} 설명: {c['note']}",
                        "reason": f"그 장 시점의 미래 이름 '{term}'",
                    }
                )
                c["note"] = ""
        if report is not None:
            report.rejected += removed
        if removed:
            self._changed()
        return removed

    def recheck(self) -> dict[str, int]:
        """API를 부르지 않고 저장된 결과를 지금 규칙으로 다시 검사한다 (규칙을 고친 뒤 재추출 비용 없이 반영).

        1) 이름 표기의 꼬리를 다시 뗀다("박영채라고" → "박영채", "형식이가" → "형식"). 뗀 표기도 그 문단에 있어야 한다.
        2) 미래 표현으로 거부했던 장 요약·노트·인물 설명을 지금 규칙으로 다시 검사해 통과하면 되살린다.
        3) 끝으로 `scrub_future_terms`로 그 시점의 미래 이름을 다시 거른다.
        """
        text_at = {p.sequence: _norm(p.text) for p in self.corpus.paragraphs}
        chapters = {(c.book_number, c.chapter_number): c for c in self.corpus.chapters}
        names = {m["form"] for m in self.mentions if m["type"] == "name" and m["form"]}
        names |= {c["label"] for c in self.characters}

        renamed = 0
        merged: list[dict] = []
        seen: set[tuple] = set()
        for m in self.mentions:
            if m["type"] == "name" and m["form"]:
                stem = self._clean_form(m["form"], "name", names - {m["form"]})
                if stem != m["form"] and _norm(stem) in text_at.get(m["seq"], ""):
                    m = {**m, "form": stem}
                    renamed += 1
            key = (m["seq"], m["char"], m["form"], m["type"])
            if key not in seen:
                seen.add(key)
                merged.append(m)
        self.mentions = merged

        ids = {c["id"]: c for c in self.characters}
        by_label: dict[str, list[dict]] = {}
        for c in self.characters:
            by_label.setdefault(c["label"], []).append(c)
        restored = 0
        kept_rejected = []
        for r in self.rejected:
            chapter = chapters.get(tuple(r["chapter"]))
            if chapter is None or not r["reason"].startswith(("미래 암시 표현", "그 장 시점의 미래 이름")):
                kept_rejected.append(r)
                continue
            head, _, body = r["item"].partition(": ")
            source = " ".join(_norm(t) for t in self._paragraphs[(chapter.book_number, chapter.chapter_number)])
            if not body or has_future_hint(body, source):
                kept_rejected.append(r)
                continue
            where = list(r["chapter"])
            if head == "장 요약" and not any(s["chapter"] == where for s in self.chapter_summaries):
                self.chapter_summaries.append({"chapter": where, "seq": chapter.sequence_end, "text": body})
            elif head.startswith("노트 ") and head[3:] in ids:
                char = head[3:]
                note = next((n for n in self.chapter_notes if n["char"] == char and n["chapter"] == where), None)
                if note is None:
                    self.chapter_notes.append({"char": char, "chapter": where, "seq": chapter.sequence_end, "text": body})
                elif body not in note["text"]:
                    note["text"] = f"{note['text']} {body}"
            elif head.endswith(" 설명") and len(by_label.get(head[: -len(" 설명")], [])) == 1:
                c = by_label[head[: -len(" 설명")]][0]
                if c.get("note"):
                    kept_rejected.append(r)
                    continue
                c["note"] = body
            else:
                kept_rejected.append(r)
                continue
            restored += 1
        self.rejected = kept_rejected
        self.chapter_summaries.sort(key=lambda s: s["seq"])
        self.chapter_notes.sort(key=lambda n: n["seq"])
        self._changed()
        removed = self.scrub_future_terms()
        return {"renamed_mentions": renamed, "restored": restored, "rejected_again": removed}

    # ------------------------------------------------------------ 실행

    def todo(self, until: int | None = None) -> list[Chapter]:
        """처리할 장 (작품 순서). `until`=N이면 앞에서 N번째 장까지만."""
        chapters = self.corpus.chapters[:until] if until else self.corpus.chapters
        done = set(self.processed)
        return [c for c in chapters if (c.book_number, c.chapter_number) not in done]

    def run(
        self,
        until: int | None = None,
        on_chapter: Callable[[Chapter, "CharacterExtractionBuilder"], None] | None = None,
    ) -> ExtractionReport:
        report = ExtractionReport(restarted=self.restarted)
        todo = self.todo(until)
        limit = len(self.corpus.chapters[:until] if until else self.corpus.chapters)
        report.skipped = limit - len(todo)
        for chapter in todo:
            where = (chapter.book_number, chapter.chapter_number)
            # 앞 장이 빠져 있으면 장 순서가 깨지므로 멈춘다.
            expected = self.corpus.chapters[len(self.processed)] if len(self.processed) < len(self.corpus.chapters) else None
            if expected is not chapter:
                report.error = f"{chapter.label} 앞의 장이 처리되지 않아 멈춤 (장 순서 유지)"
                break
            try:
                prompt = build_extraction_prompt(chapter, self._paragraphs[where], self.known_lines())
                result = self.extractor.extract(chapter.label, prompt)
                if not isinstance(result, dict):
                    raise ValueError("응답이 JSON 객체가 아닙니다.")
                self._apply(chapter, result, report)
            except Exception as exc:  # 네트워크·인증 오류: 장 순서를 지키려면 여기서 멈춰야 한다.
                report.error = f"{chapter.label}에서 중단 ({exc.__class__.__name__}: {exc})"
                break
            self.processed.append(where)
            self._changed()
            report.processed += 1
            report.chapters.append(chapter.label)
            if on_chapter:
                on_chapter(chapter, self)
        self.scrub_future_terms(report)
        return report


# --------------------------------------------------------------- dry-run

# `--dry-run` 어림값의 가정. 2026-12-01 『무정』 1~5장 실측(haiku-5-5, effort medium)으로 맞췄다:
# 입력 28,611 토큰(글자 수 어림 22,674의 1.26배), 출력 38,282 토큰(사고 토큰 포함, 문단 106개 → 문단당 약 360).
INPUT_CALIBRATION = 1.26  # Claude 입력 토큰 / 글자 수 어림값 (임베딩 모델과 토크나이저가 달라 따로 둔다)
KNOWN_LINE_CHARS = 60  # <known_characters> 한 줄 평균 글자 수 (설명 포함, 실측 약 60자)
NEW_CHARACTERS_PER_CHAPTER = 1.0  # 장마다 새로 생기는 인물 수 (실측 1~5장 14명 → 이후 줄어든다고 보고 1로 둠)
OUTPUT_TOKENS_PER_PARAGRAPH = 360  # 문단마다 mention JSON + 사고 토큰
OUTPUT_TOKENS_PER_CHAPTER = 0  # 노트·요약 (위 문단당 값에 포함)


@dataclass
class ExtractionEstimate:
    chapters: int
    chars: int
    input_tokens: int
    output_tokens: int


def estimate_extraction(builder: CharacterExtractionBuilder, until: int | None = None) -> ExtractionEstimate:
    todo = builder.todo(until)
    known = len(builder.characters)
    system = estimate_tokens([EXTRACTION_SYSTEM_PROMPT])
    chars = input_tokens = output_tokens = 0
    for i, chapter in enumerate(todo):
        paras = builder._paragraphs[(chapter.book_number, chapter.chapter_number)]
        block = chapter_block(chapter, paras)
        lines = round(known + i * NEW_CHARACTERS_PER_CHAPTER)
        chars += len(block)
        raw = system + estimate_tokens([block]) + estimate_tokens(["가" * (lines * KNOWN_LINE_CHARS)])
        input_tokens += round(raw * INPUT_CALIBRATION)
        output_tokens += OUTPUT_TOKENS_PER_PARAGRAPH * len(paras) + OUTPUT_TOKENS_PER_CHAPTER
    return ExtractionEstimate(len(todo), chars, input_tokens, output_tokens)


def describe_estimate(est: ExtractionEstimate, model: str) -> str:
    return (
        f"장 {est.chapters}개 · 본문 {est.chars:,}자 → 입력 약 {est.input_tokens:,} 토큰 · 출력 약 {est.output_tokens:,} 토큰 "
        f"(1~5장 실측으로 보정한 어림값, 확인 호출 미포함) · {describe_cost(model, est.input_tokens, est.output_tokens)}"
    )


# -------------------------------------------------------------- 실행 진입점


def extract_characters(
    corpus: Corpus,
    output: Path,
    model: str = DEFAULT_MODEL,
    run: bool = False,
    dry_run: bool = False,
    until: int | None = None,
    rebuild: bool = False,
    log: Callable[[str], None] = print,
) -> ExtractionReport | None:
    """`prepare`와 이 모듈의 CLI가 함께 쓴다. 비용이 드는 단계라 `run=True`이고 `dry_run`이 아닐 때만 API를 부른다."""

    # 예상치만 볼 때는 Claude 클라이언트를 만들지 않는다. 실제 실행 직전에 진짜 추출기로 바꾼다.
    placeholder = SimpleNamespace(model=model, input_tokens=0, output_tokens=0)
    builder = (
        CharacterExtractionBuilder(corpus, placeholder)
        if rebuild
        else CharacterExtractionBuilder.load(corpus, placeholder, output)
    )
    total = len(corpus.chapters)
    if builder.restarted:
        log("[사전] 원문이나 프롬프트 버전이 바뀌어 기존 추출 결과를 이어 쓰지 않고 처음부터 다시 합니다.")
    log(f"[사전] {output} · 처리한 장 {len(builder.processed)}/{total} · 인물 {len(builder.characters)}명")
    todo = builder.todo(until)
    if not todo:
        log("  처리할 장이 없습니다." + ("" if until else " 사전 추출이 끝났습니다."))
        return None
    span = f"{todo[0].label} ~ {todo[-1].label}"
    log(f"  이번 범위: {span} · " + describe_estimate(estimate_extraction(builder, until), model))
    if dry_run:
        log("  --dry-run: API를 호출하지 않았습니다.")
        return None
    if not run:
        log("  비용이 드는 단계라 자동으로 실행하지 않습니다. 예상치를 확인한 뒤 `--extract`(필요하면 `--until N`)를 붙여 실행하세요.")
        return None

    usage = UsageLogger(USAGE_LOG_PATH)
    extractor, reason = try_create_extractor(model, usage)
    if extractor is None:
        log(f"[건너뜀] 사전을 추출할 수 없습니다: {reason}")
        return None
    builder.extractor = extractor

    def on_chapter(chapter: Chapter, b: CharacterExtractionBuilder) -> None:
        b.save(output)
        log(
            f"  {chapter.label} 완료 · 인물 {len(b.characters)}명 · mention {len(b.mentions)}개 · "
            f"거부 {len(b.rejected)}개 · 누적 입력 {extractor.input_tokens:,} / 출력 {extractor.output_tokens:,} 토큰"
        )

    report = builder.run(until, on_chapter=on_chapter)
    builder.save(output)
    if report.error:
        log(f"[중단] {report.error}. 다시 실행하면 이 장부터 이어서 합니다.")
    log(
        f"사전 추출: 장 {report.processed}개 처리 · 새 인물 {report.new_characters}명 · mention {report.mentions}개 · "
        f"정체 공개 {report.links}건 (확인 호출 {report.confirm_calls}회) · 거부 {report.rejected}개 · 경고 {report.warnings}개"
    )
    log(
        f"  실제 토큰: 입력 {extractor.input_tokens:,} / 출력 {extractor.output_tokens:,} · "
        f"{describe_cost(model, extractor.input_tokens, extractor.output_tokens)}"
    )
    return report


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from .corpus import load_novel

    p = argparse.ArgumentParser(description="인물 사전 장 순서 추출 (Claude, 비용 발생)")
    p.add_argument("--novel", help="소설 파일 또는 폴더 (기본: .env의 SPOILER_RAG_NOVEL 또는 샘플)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--until", type=int, help="앞에서 N번째 장까지만 처리")
    p.add_argument("--dry-run", action="store_true", help="API를 부르지 않고 예상 토큰·비용만 출력")
    p.add_argument("--rebuild", action="store_true", help="기존 추출 결과를 버리고 처음부터")
    p.add_argument("--recheck", action="store_true", help="API 없이 저장된 결과를 지금 규칙으로 다시 검사 (규칙을 고친 뒤)")
    args = p.parse_args()

    paths = paths_for(args.novel) if args.novel else PATHS
    if args.recheck:
        corpus = load_novel(paths.novel, paths.novel.stem)
        placeholder = SimpleNamespace(model=args.model, input_tokens=0, output_tokens=0)
        builder = CharacterExtractionBuilder.load(corpus, placeholder, paths.auto_characters)
        if builder.restarted or not builder.processed:
            print("[건너뜀] 이어 쓸 수 있는 추출 결과가 없습니다.")
            return
        result = builder.recheck()
        builder.save(paths.auto_characters)
        print(
            f"[재검사] 이름 표기 정리 {result['renamed_mentions']}개 · 되살린 노트·요약·설명 {result['restored']}개 · "
            f"미래 이름으로 다시 거부 {result['rejected_again']}개 · 남은 거부 {len(builder.rejected)}개"
        )
        return
    if paths.manual_characters and paths.manual_characters != paths.auto_characters and not args.dry_run:
        print(f"[알림] 이 소설은 손으로 만든 사전({paths.manual_characters})을 씁니다. 추출 결과는 {paths.auto_characters}에 저장되고 앱은 읽지 않습니다.")
    corpus = load_novel(paths.novel, paths.novel.stem)
    print(f"소설: {paths.novel.name} · {len(corpus.chapters)}장 · 문단 {len(corpus.paragraphs)}개")
    extract_characters(
        corpus, paths.auto_characters, args.model, run=True, dry_run=args.dry_run, until=args.until, rebuild=args.rebuild
    )


if __name__ == "__main__":
    main()
