"""시점별 요약: 장 요약 `S####`과 10장 구간 요약 `G###` (CLAUDE.md §5.3).

- **장 요약**(`S` + 작품 안 장 순번 4자리): 인물 사전 추출 결과(`characters.json`의 `chapter_summaries`)를 그대로 쓴다.
  사전에 없는 장(사전 없음·추출 누락, 『무정』 12장)은 API 없이 그 장 원문 문장을 골라 만든다(추출식). 캐시하지 않는다.
- **구간 요약**(`G` + 구간 순번 3자리): 장 `SEGMENT_CHAPTERS`(10)개마다, 그 구간의 장 요약만 입력으로 만든다(계층 요약).
  Claude(`prepare --summarize`) 또는 추출식. 캐시 `summaries.json`.

가장 위험한 패턴은 "소설 전체를 한 번에 넣고 요약하라"다. 모델이 미래를 알아 앞부분 요약에 결과가 섞인다.
그래서 구간 요약의 입력은 그 구간 장 요약(+ 바로 앞 구간 요약)뿐이고, 정보 상한(`generation_scope_end`) = 구간 마지막 장
끝 문단이다. 레코드는 근거 ID·모델·프롬프트 버전·입력 해시를 가진다. 입력(장 요약·사전)이 바뀌면 해시가 달라져 다시 만든다.
요약은 `Chunk`로 바뀌어 원문과 같은 firewall·검증기를 통과한다(sequence_end = 정보 상한).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

from . import config, firewall
from .characters import CharacterDict
from .corpus import Corpus
from .llm import DEFAULT_MODEL, try_create_claude
from .prompts import SUMMARY_SYSTEM_PROMPT, build_summary_prompt, format_evidence
from .models import CHAPTER_SUMMARY, SEGMENT_SUMMARY, Chapter, Chunk
from .usage import UsageLogger
from .verifier import CITATION, verify

PROMPT_VERSION = "segment-v1"

CHAPTER = CHAPTER_SUMMARY
SEGMENT = SEGMENT_SUMMARY
KINDS = (SEGMENT,)  # 캐시에 저장하는 종류. 장 요약은 사전에서 오므로 저장하지 않는다.

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for chunk in text.split("\n") for s in _SENTENCE_SPLIT.split(chunk) if s.strip()]


def _spread_indices(n: int, limit: int) -> list[int]:
    if n <= limit:
        return list(range(n))
    step = (n - 1) / max(limit - 1, 1)
    return sorted({round(i * step) for i in range(limit)})


# ------------------------------------------------------------ 장 요약 (S)


def chapter_summary_id(ordinal: int) -> str:
    return f"S{ordinal:04d}"


def extractive_chapter_text(paragraphs: list[Chunk], lines: int = 5) -> str:
    """API 없이: 장 안 문단을 고르게 골라 첫 문장에 근거 ID를 붙인다."""
    out = []
    for i in _spread_indices(len(paragraphs), lines):
        c = paragraphs[i]
        if sents := _sentences(c.text):
            out.append(f"- {sents[0]} [{c.chunk_id}]")
    return "\n".join(out)


def chapter_summary_chunks(corpus: Corpus, paragraphs: list[Chunk], characters: CharacterDict) -> list[Chunk]:
    """장마다 요약 근거 하나. 사전의 장 요약이 있으면 그것, 없으면 추출식. sequence_end = 그 장 끝(정보 상한)."""
    from_dict = {s.chapter: s for s in characters.chapter_summary_list}
    out: list[Chunk] = []
    for ordinal, ch in enumerate(corpus.chapters, 1):
        s = from_dict.get((ch.book_number, ch.chapter_number))
        if s is not None and s.text.strip():
            # 사전과 원문 구조가 어긋나도 더 늦은 쪽을 상한으로 둔다(이르게 보여 주는 쪽으로 틀리지 않게).
            text, end = s.text.strip(), max(s.seq, ch.sequence_end)
        else:
            inside = [p for p in paragraphs if ch.sequence_start <= p.sequence_start and p.sequence_end <= ch.sequence_end]
            text, end = extractive_chapter_text(inside), ch.sequence_end
        if not text:
            continue
        out.append(
            Chunk(
                chunk_id=chapter_summary_id(ordinal),
                text=text,
                series_id=corpus.series_id,
                book_number=ch.book_number,
                chapter_number=ch.chapter_number,
                sequence_start=ch.sequence_start,
                sequence_end=end,
                content_type=CHAPTER,
                location=f"{ch.label} 요약",
            )
        )
    return out


# ----------------------------------------------------------- 구간 (G)


@dataclass(frozen=True)
class Segment:
    index: int  # 1부터
    chapters: tuple[Chapter, ...]

    @property
    def record_id(self) -> str:
        return f"G{self.index:03d}"

    @property
    def scope_end(self) -> int:
        return self.chapters[-1].sequence_end

    @property
    def label(self) -> str:
        first, last = self.chapters[0], self.chapters[-1]
        if first.book_number == last.book_number:
            return f"{first.book_number}권 {first.chapter_number}~{last.chapter_number}장"
        return f"{first.label}~{last.label}"


def segments_of(corpus: Corpus, size: int = config.SEGMENT_CHAPTERS) -> list[Segment]:
    """작품의 장을 순서대로 `size`개씩 묶는다(권 경계와 상관없이). 마지막 구간은 더 짧을 수 있다."""
    chapters = list(corpus.chapters)
    return [Segment(i // size + 1, tuple(chapters[i : i + size])) for i in range(0, len(chapters), size)]


@dataclass
class DerivedRecord:
    record_id: str
    kind: str
    label: str  # "1권 1~10장"
    book_number: int  # 구간 마지막 장
    chapter_number: int
    sequence_start: int
    sequence_end: int
    text: str
    evidence_chunk_ids: list[str]
    generation_scope_end: int
    source_hash: str
    model: str
    prompt_version: str
    status: str  # verified | extractive | fallback
    created_at: str
    issues: list[str] = field(default_factory=list)

    def location(self) -> str:
        return f"{self.label} 구간 요약"

    def as_chunk(self, series_id: str) -> Chunk:
        # 레코드가 담을 수 있는 정보의 상한은 generation_scope_end다. 이를 chunk의 sequence_end로 쓰면
        # 원문 문단과 똑같이 firewall의 `sequence_end <= cutoff` 검사를 받는다.
        return Chunk(
            chunk_id=self.record_id,
            text=self.text,
            series_id=series_id,
            book_number=self.book_number,
            chapter_number=self.chapter_number,
            sequence_start=self.sequence_start,
            sequence_end=self.generation_scope_end,
            content_type=self.kind,
            location=self.location(),
        )


class SummaryStore:
    """구간 요약 저장소 (JSON 파일 캐시)."""

    def __init__(self, records: list[DerivedRecord] | None = None):
        self._by_id: dict[str, DerivedRecord] = {}
        for r in records or []:
            self._by_id[r.record_id] = r

    @property
    def records(self) -> list[DerivedRecord]:
        return sorted(self._by_id.values(), key=lambda r: (r.generation_scope_end, r.record_id))

    def __len__(self) -> int:
        return len(self._by_id)

    def get(self, record_id: str) -> DerivedRecord | None:
        return self._by_id.get(record_id)

    def put(self, record: DerivedRecord) -> None:
        self._by_id[record.record_id] = record

    def remove(self, record: DerivedRecord) -> None:
        self._by_id.pop(record.record_id, None)

    @classmethod
    def load(cls, path: str | Path | None) -> "SummaryStore":
        if not path or not Path(path).exists():
            return cls()
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            # 예전 캐시의 장·권 요약과 인물 스냅샷(v2 단계 4까지)은 버린다.
            return cls([DerivedRecord(**r) for r in raw.get("records", []) if r.get("kind") in KINDS])
        except (ValueError, TypeError, KeyError):
            return cls()  # 깨진 캐시는 없는 것으로 보고 다시 만든다.

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 2, "records": [asdict(r) for r in self.records]}
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)


# -------------------------------------------------------------- summarizers


@dataclass
class Task:
    label: str  # "1권 1~10장"
    evidence: list[Chunk]  # 구간의 장 요약
    context: list[str] = field(default_factory=list)  # 바로 앞 구간 요약(참고용, 이미 읽은 내용)


class Summarizer(Protocol):
    model: str

    def summarize(self, task: Task, feedback: str | None = None) -> str: ...


class ExtractiveSummarizer:
    """API 없이 쓰는 기본 요약기: 장 요약마다 첫 문장을 골라 장 요약 ID를 붙인다."""

    model = "extractive"

    def summarize(self, task: Task, feedback: str | None = None) -> str:
        lines = []
        for c in task.evidence:
            first = next((s for s in _sentences(CITATION.sub("", c.text)) if s.strip("- ")), "")
            if first:
                lines.append(f"- {first.lstrip('- ').strip()} [{c.chunk_id}]")
        return "\n".join(lines)


class ClaudeSummarizer:
    def __init__(self, client, model: str = DEFAULT_MODEL, effort: str = "low", usage: UsageLogger | None = None):
        self.client = client
        self.model = model
        self.effort = effort
        self.usage = usage

    def summarize(self, task: Task, feedback: str | None = None) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            system=SUMMARY_SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": build_summary_prompt(task.label, format_evidence(task.evidence), task.context, feedback)}],
        )
        if self.usage is not None and getattr(response, "usage", None) is not None:
            self.usage.record("summary:segment", self.model, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            raise RuntimeError("모델이 요청을 거절했습니다.")
        return "".join(b.text for b in response.content if b.type == "text").strip()


def try_create_summarizer(model: str = DEFAULT_MODEL, usage: UsageLogger | None = None) -> tuple[Summarizer | None, str]:
    generator, reason = try_create_claude(model)
    if generator is None:
        return None, reason
    return ClaudeSummarizer(generator.client, model, usage=usage), ""


# ------------------------------------------------------------------ builder


@dataclass
class BuildReport:
    created: int = 0
    skipped: int = 0
    dropped_stale: int = 0
    by_status: dict[str, int] = field(default_factory=dict)


class DerivedBuilder:
    """구간 순서대로 구간 요약을 만든다. 이미 있는 유효한 레코드는 건너뛴다(재개 가능)."""

    def __init__(
        self,
        corpus: Corpus,
        chunks: list[Chunk],
        characters: CharacterDict,
        summarizer: Summarizer,
        store: SummaryStore,
        segment_chapters: int = config.SEGMENT_CHAPTERS,
    ):
        self.corpus = corpus
        self.characters = characters
        self.summarizer = summarizer
        self.store = store
        paragraphs = sorted((c for c in chunks if c.has_position_metadata), key=lambda c: c.sequence_start)
        self.chapter_chunks = chapter_summary_chunks(corpus, paragraphs, characters)
        self.segments = segments_of(corpus, segment_chapters)

    def inputs(self, segment: Segment) -> list[Chunk]:
        """구간 요약의 입력: 그 구간 장들의 장 요약."""
        keys = {(ch.book_number, ch.chapter_number) for ch in segment.chapters}
        return [c for c in self.chapter_chunks if (c.book_number, c.chapter_number) in keys]

    def source_hash(self, segment: Segment, evidence: list[Chunk]) -> str:
        # 입력 텍스트와 사전 지문(검증 기준인 미래 이름이 사전에서 온다)이 같으면 같은 요약이다.
        h = hashlib.sha1(self.characters.fingerprint().encode())
        h.update(f"{segment.record_id}:{segment.scope_end}".encode())
        for c in evidence:
            h.update(f"\0{c.chunk_id}\0{c.text}".encode("utf-8"))
        return h.hexdigest()[:16]

    def _is_stale(self, r: DerivedRecord, current: dict[str, tuple[Segment, str]]) -> bool:
        if r.record_id not in current:
            return True
        segment, digest = current[r.record_id]
        return r.generation_scope_end != segment.scope_end or r.source_hash != digest or r.prompt_version != PROMPT_VERSION

    def _needs(self, existing: DerivedRecord | None) -> bool:
        if existing is None:
            return True
        # 이전에 API 없이 만든 레코드는 LLM 요약기로 다시 만들 때 교체한다.
        return existing.status != "verified" and self.summarizer.model != "extractive"

    def _generate(self, task: Task, scope_end: int, allowed: list[Chunk]) -> tuple[str, str, list[str]]:
        firewall.assert_safe(task.evidence, scope_end)
        if self.summarizer.model == "extractive":
            return self.summarizer.summarize(task), "extractive", []
        feedback: str | None = None
        issues: list[str] = []
        for _ in range(2):
            try:
                text = self.summarizer.summarize(task, feedback)
            except Exception as exc:  # 네트워크·인증 오류 등
                issues = [f"{exc.__class__.__name__}: {exc}"]
                break
            result = verify(text, allowed, scope_end, "", self.characters)
            if text.strip() and result.passed:
                return text, "verified", []
            issues = result.issues or ["빈 응답"]
            feedback = "; ".join(issues)
        return ExtractiveSummarizer().summarize(task), "fallback", issues

    def pending(self) -> list[tuple[Segment, list[Chunk]]]:
        """새로 만들어야 할 구간과 그 입력 (dry-run 어림용). 오래된 레코드도 다시 만들 대상으로 센다."""
        out = []
        for segment in self.segments:
            evidence = self.inputs(segment)
            existing = self.store.get(segment.record_id)
            digest = self.source_hash(segment, evidence)
            if existing is not None and self._is_stale(existing, {segment.record_id: (segment, digest)}):
                existing = None
            if evidence and self._needs(existing):
                out.append((segment, evidence))
        return out

    def run(
        self,
        on_record: Callable[[DerivedRecord], None] | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> BuildReport:
        report = BuildReport()
        current = {s.record_id: (s, self.source_hash(s, self.inputs(s))) for s in self.segments}
        for r in list(self.store.records):
            if self._is_stale(r, current):
                self.store.remove(r)
                report.dropped_stale += 1

        previous: DerivedRecord | None = None
        for segment in self.segments:
            evidence = self.inputs(segment)
            existing = self.store.get(segment.record_id)
            if not evidence or not self._needs(existing):
                report.skipped += bool(existing)
                previous = existing or previous
                continue
            if progress:
                progress(f"{segment.label} 구간 요약 중")
            context = [previous.text] if previous else []
            # 앞 구간 요약도 같은 범위 이전의 근거이므로 인용을 허용한다(안의 S 인용은 verifier가 중첩 인용으로 받는다).
            allowed = evidence + ([previous.as_chunk(self.corpus.series_id)] if previous else [])
            task = Task(segment.label, evidence, context)
            text, status, issues = self._generate(task, segment.scope_end, allowed)
            cited = list(dict.fromkeys(CITATION.findall(text)))
            last = segment.chapters[-1]
            record = DerivedRecord(
                record_id=segment.record_id,
                kind=SEGMENT,
                label=segment.label,
                book_number=last.book_number,
                chapter_number=last.chapter_number,
                sequence_start=segment.chapters[0].sequence_start,
                sequence_end=segment.scope_end,
                text=text,
                evidence_chunk_ids=cited or [c.chunk_id for c in evidence],
                generation_scope_end=segment.scope_end,
                source_hash=current[segment.record_id][1],
                model=self.summarizer.model if status != "fallback" else f"{self.summarizer.model}->extractive",
                prompt_version=PROMPT_VERSION,
                status=status,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                issues=issues,
            )
            self.store.put(record)
            report.created += 1
            report.by_status[status] = report.by_status.get(status, 0) + 1
            if on_record:
                on_record(record)
            previous = record
        return report


# -------------------------------------------------------------------- index


class DerivedIndex:
    """진행도 이하의 요약만 돌려주는 조회기. 반환값은 모두 firewall을 통과하는 Chunk다."""

    def __init__(self, series_id: str, records: list[DerivedRecord], chapter_chunks: list[Chunk] | None = None):
        self.series_id = series_id
        self._records = sorted(records, key=lambda r: r.generation_scope_end)
        self._chapters = sorted(chapter_chunks or [], key=lambda c: c.sequence_end)

    def __bool__(self) -> bool:
        return bool(self._records or self._chapters)

    def chapter_summaries(self, cutoff: int) -> list[Chunk]:
        return [c for c in self._chapters if c.sequence_end <= cutoff]

    def segment_summaries(self, cutoff: int) -> list[Chunk]:
        return [r.as_chunk(self.series_id) for r in self._records if r.generation_scope_end <= cutoff]

    def summary_context(self, cutoff: int, max_items: int = config.SUMMARY_MAX_CHAPTERS) -> list[Chunk]:
        """줄거리 요약용 근거. 장 요약이 `max_items`개보다 많으면 끝난 구간은 구간 요약으로 바꾼다."""
        chapters = self.chapter_summaries(cutoff)
        segments = self.segment_summaries(cutoff)
        if len(chapters) <= max_items or not segments:
            return chapters
        covered = segments[-1].sequence_end
        return segments + [c for c in chapters if c.sequence_start > covered]


def build_in_memory(
    corpus: Corpus,
    chunks: list[Chunk],
    characters: CharacterDict,
    cache_path: str | Path | None = None,
    segment_chapters: int = config.SEGMENT_CHAPTERS,
) -> DerivedIndex:
    """캐시(있으면)를 읽고, 비어 있는 구간은 API 없이 추출식으로 채워 메모리에서 쓴다. 파일은 쓰지 않는다."""
    store = SummaryStore.load(cache_path)
    builder = DerivedBuilder(corpus, chunks, characters, ExtractiveSummarizer(), store, segment_chapters)
    builder.run()
    return DerivedIndex(corpus.series_id, store.records, builder.chapter_chunks)
