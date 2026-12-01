"""질의 처리: 질문 유형 → 유형별 근거 → 방어선 → 생성 → 검증 (CLAUDE.md §5.3, 옛 pipeline.py).

    질문 + 진행도(cutoff)
      -> 질문 유형 판별 (router: 인물 수 × 의도, 모르는 이름)
      -> 유형별 근거 (모든 채널이 seq <= cutoff로 먼저 거른 범위에서)
           FACT          dense+bm25 RRF 상위
           CHAR_DETAIL   사전 후보(질문 유사도 순) 상위 N ∪ RRF 상위 M
           CHAR_ACTIVITY 그 인물의 장별 노트 전부 + 사전 후보 상위 N + RRF 상위
           RELATION      공동 등장 문단(유사도 상위 N) + RRF 상위
           FIRST         첫 (공동) 등장 문단 + RRF 상위
           SUMMARY       장 요약 / 10장 구간 요약 + 최근 원문
           UNKNOWN_NAME  고정 문구 + 이름 제안 + 그 낱말을 뺀 질문으로 FACT
         원문 문단에는 같은 장 앞뒤 ±1문단을 붙이고, 근거마다 채널 출처와 mention type을 적는다.
      -> firewall 재검증 (위반 근거는 LLM에 가지 않음) -> seq 순 정렬
      -> 생성 (prompts.py) -> 출력 검증 (실패 시 1회 재생성, 그래도 실패하면 중립 응답)
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import config, firewall
from .characters import CharacterDict
from .corpus import Corpus, load_novel, paragraph_chunks
from .index import DenseSource
from .intents import IntentClassifier, build_intent_classifier
from .llm import Generator
from .models import NOTE, RAW, Chunk, Progress, Turn
from .names import NameResolver
from .prompts import ANSWER_GUIDES, NEUTRAL_ANSWER
from .retriever import RetrievalTrace, SpoilerSafeRetriever
from .router import QueryRouter, QueryType, Route
from .store import QueryLogger
from .summaries import DerivedIndex, build_in_memory
from .verifier import Verification, verify

__all__ = ["Answer", "NEUTRAL_ANSWER", "SpoilerSafeRAG", "load_sources", "strip_word", "unknown_name_notice"]


@dataclass
class Answer:
    text: str
    evidence: list[Chunk]  # 근거마다 channels(출처 채널)·mention_types가 적혀 있다
    query_type: QueryType
    mode: str  # llm | extractive | fallback | no_evidence
    cutoff: int
    verification: Verification | None = None
    blocked_ids: list[str] = field(default_factory=list)
    note: str = ""
    channels: list[str] = field(default_factory=list)  # 이 질문에서 실제로 쓴 채널
    retrieval_note: str = ""  # 빠진 채널과 그 사유 (예: 키 없음으로 dense 제외)
    route: Route | None = None  # 질문 유형 판별 결과 (인물·의도·모르는 이름)
    notice: str = ""  # 모르는 이름 고정 문구 (text 맨 앞에 붙어 있다)
    question: str = ""  # 사용자가 물은 질문
    asked: str = ""  # 검색·생성에 쓴 질문 (모르는 이름이면 그 낱말을 뺀 것)


def load_sources(
    novel_path: str | Path,
    characters_path: str | Path | None,
) -> tuple[Corpus, list[Chunk], CharacterDict]:
    """소설과 인물 사전(`characters.json`)을 읽는다. 검색 단위는 문단(`P0001`…)이다.

    사전 파일이 아직 없으면(추출 전) 빈 사전으로 진행한다. 이때 인물 인식은 동작하지 않지만
    검색·요약·스포일러 경계는 그대로 동작한다.
    """
    if characters_path and Path(characters_path).exists():
        characters = CharacterDict.load(characters_path)
    else:
        characters = CharacterDict.empty()
    stem = Path(novel_path).stem
    corpus = load_novel(novel_path, characters.series_id or stem, characters.series_title or stem)
    characters.bind(corpus)
    if characters.fixes.describe():
        # 보정 건수는 화면에 내지 않고(읽은 위치와 무관한 정보) 실행 기록으로만 남긴다.
        print(f"[인물 사전] {characters.fixes.describe()} · {characters.fixes.path}", file=sys.stderr)
        for line in characters.fixes.skipped + characters.fixes.evidence_mismatch:
            print(f"  - {line}", file=sys.stderr)
    return corpus, paragraph_chunks(corpus), characters


def _has_batchim(word: str) -> bool | None:
    last = word[-1] if word else ""
    return bool((ord(last) - ord("가")) % 28) if "가" <= last <= "힣" else None


def _josa(word: str, with_batchim: str, without: str) -> str:
    b = _has_batchim(word)
    return f"{with_batchim}({without})" if b is None else (with_batchim if b else without)


def _topic_josa(word: str) -> str:
    """받침 유무에 따라 '은/는'을 고른다."""
    return _josa(word, "은", "는")


def unknown_name_notice(progress_label: str, word: str, suggestion: str) -> str:
    """모르는 이름 고정 문구 (§5.3). 미래 이름과 없는 이름에 똑같이 쓰인다(제안은 cutoff 이하 이름만)."""
    return (
        f"{progress_label}까지의 내용에서는 '{word}'{_josa(word, '이라는', '라는')} 이름을 찾을 수 없어요. "
        f"혹시 '{suggestion}'{_josa(suggestion, '을', '를')} 말씀하신 건가요?"
    )


def strip_word(question: str, word: str) -> str:
    """질문에서 그 낱말이 든 어절(조사·문장부호 포함)을 뺀다: "영자는 지금 어디 있어?" → "지금 어디 있어?"."""
    return re.sub(r"\s+", " ", re.sub(rf"\S*{re.escape(word)}\S*", " ", question)).strip()


def _has_content(question: str) -> bool:
    return any(ch.isalnum() for ch in question)


class EvidenceSet:
    """근거 모음: 같은 근거가 여러 채널에서 나오면 하나로 합치고 채널·mention type을 모은다. 넣은 순서 = 관련도 순."""

    def __init__(self, characters: CharacterDict, character_ids: list[str], cutoff: int):
        self.characters = characters
        self.character_ids = character_ids
        self.cutoff = cutoff
        self._items: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk], channel: str | None = None) -> None:
        for c in chunks:
            channels = (channel,) if channel else c.channels
            types: tuple[str, ...] = ()
            if channel == "dict" and c.content_type == RAW:
                found = self.characters.mentions_in(c.sequence_end, self.character_ids, self.cutoff)
                types = tuple(sorted({m.type for m in found}))
            cur = self._items.get(c.chunk_id)
            if cur is None:
                self._items[c.chunk_id] = replace(c, channels=tuple(channels), mention_types=types)
            else:
                merged = cur.channels + tuple(ch for ch in channels if ch not in cur.channels)
                self._items[c.chunk_id] = replace(
                    cur, channels=merged, mention_types=tuple(sorted(set(cur.mention_types) | set(types)))
                )

    def add_context(self, retriever: SpoilerSafeRetriever, window: int) -> None:
        """검색으로 찾은 원문 문단에 같은 장 앞뒤 `window`문단을 붙인다(최근 원문·노트·요약 제외)."""
        if window <= 0:
            return
        searched = {"dense", "bm25", "dict"}
        for c in list(self._items.values()):
            if c.content_type == RAW and searched & set(c.channels):
                self.add(retriever.neighbors(c, self.cutoff, window), "context")

    def chunks(self) -> list[Chunk]:
        return list(self._items.values())


def _evidence_order(c: Chunk) -> tuple:
    # 서술 순서. 노트·요약(정보 상한 = 장 끝)은 같은 장 원문 문단 뒤에 온다.
    return (c.sequence_end, c.sequence_start, c.content_type != RAW, c.chunk_id)


class SpoilerSafeRAG:
    def __init__(
        self,
        corpus: Corpus,
        chunks: list[Chunk],
        characters: CharacterDict,
        generator: Generator | None = None,
        logger: QueryLogger | None = None,
        history_turns: int = 4,
        derived: DerivedIndex | None = None,
        dense: DenseSource | None = None,
        intents: IntentClassifier | None = None,
    ):
        self.corpus = corpus
        self.chunks = chunks
        self.characters = characters
        self.derived = derived or DerivedIndex(corpus.series_id, [])
        dense = dense or DenseSource(None)
        dense_index, dense_note = dense.build(chunks)
        self.retriever = SpoilerSafeRetriever(chunks, characters, dense_index, dense_note)
        # 의도 예시도 문단과 같은 Chroma 디렉터리(컬렉션 `intents`)·임베딩 모델을 쓴다. 질문 임베딩 캐시는 공유한다.
        # `intents`를 주면 그것을 쓴다(테스트에서 FakeEmbedder 대신 결정적인 키워드 분류기를 넣을 때).
        intents = intents or build_intent_classifier(dense, embed=dense_index.embed_query if dense_index else None)
        self.router = QueryRouter(NameResolver(characters, corpus), intents)
        self.generator = generator
        self.logger = logger or QueryLogger(None)
        self.history_turns = history_turns
        # 장별 인물 노트 ID: N + 사전 노트 순번(seq, 인물 순) 4자리.
        self._note_ids = {(n.char, n.chapter): f"N{i:04d}" for i, n in enumerate(characters.chapter_notes, 1)}

    @classmethod
    def build(
        cls,
        novel_path: str | Path,
        characters_path: str | Path | None,
        generator: Generator | None = None,
        log_path: str | Path | None = None,
        summaries_path: str | Path | None = None,
        dense: DenseSource | None = None,
        intents: IntentClassifier | None = None,
    ) -> "SpoilerSafeRAG":
        """`summaries_path`의 구간 요약 캐시가 유효하면 쓰고, 빠진 부분은 추출식으로 메모리에서 채운다.

        `dense`가 없거나 임베딩 인덱스에 빠진 문단이 있으면 검색은 BM25만 쓴다(사유는 답변·로그에 남는다).
        """
        corpus, chunks, characters = load_sources(novel_path, characters_path)
        derived = build_in_memory(corpus, chunks, characters, summaries_path)
        return cls(
            corpus, chunks, characters, generator, QueryLogger(log_path), derived=derived, dense=dense, intents=intents
        )

    # ---------------------------------------------------------------- progress

    def progress_for(self, book: int, chapter: int, user_id: str = "local") -> Progress:
        """'book권 chapter장까지 읽음' -> 해당 장의 마지막 문단 sequence를 경계로 쓴다."""
        ch = self.corpus.chapter(book, chapter)
        return Progress(user_id, self.corpus.series_id, book, chapter, ch.sequence_end)

    # ----------------------------------------------------------------- notes

    def note_chunks(self, char_id: str, cutoff: int) -> list[Chunk]:
        """그 인물(정체가 공개된 인물은 묶어서)의 장별 노트 `N####`, 시간순. sequence_end = 그 장 끝(정보 상한)."""
        out = []
        for n in self.characters.notes_of(char_id, cutoff):
            book, chapter = n.chapter
            try:
                start = self.corpus.chapter(book, chapter).sequence_start
            except KeyError:
                start = n.seq
            name = self.characters.display_name(n.char, cutoff) or self.characters.name(n.char)
            out.append(
                Chunk(
                    chunk_id=self._note_ids[(n.char, n.chapter)],
                    text=n.text,
                    series_id=self.corpus.series_id,
                    book_number=book,
                    chapter_number=chapter,
                    sequence_start=min(start, n.seq),
                    sequence_end=n.seq,
                    content_type=NOTE,
                    location=f"{book}권 {chapter}장 · {name} 노트",
                )
            )
        return out

    # --------------------------------------------------------------- retrieval

    def gather(self, question: str, cutoff: int, route: Route, trace: RetrievalTrace | None = None) -> list[Chunk]:
        """유형별 근거 (§5.3 표). 관련도 순(채널·mention type 기록). firewall 전 단계다."""
        trace = trace if trace is not None else RetrievalTrace()
        r, limits, qtype = self.retriever, config.EVIDENCE_LIMITS, route.qtype
        ids = route.character_ids
        ev = EvidenceSet(self.characters, ids, cutoff)

        if qtype is QueryType.SUMMARY:
            summaries = self.derived.summary_context(cutoff)
            if summaries:
                ev.add(summaries, "summary")
                ev.add(r.recent(cutoff, limits["summary_recent"]), "recent")
            else:  # 요약이 하나도 없으면(장이 없는 경우 등) 원문을 고르게
                ev.add(r.timeline(cutoff), "recent")
        elif qtype is QueryType.CHAR_ACTIVITY:
            trace.use("note")
            ev.add(self.note_chunks(ids[0], cutoff), "note")
            ev.add(r.by_dict(ids[:1], question, cutoff, limits["activity_dict"], trace=trace), "dict")
            ev.add(r.hybrid(question, cutoff, limits["activity_rrf"], boost_characters=ids, trace=trace))
        elif qtype is QueryType.CHAR_DETAIL:
            ev.add(r.by_dict(ids, question, cutoff, limits["detail_dict"], trace=trace), "dict")
            ev.add(r.hybrid(question, cutoff, limits["detail_rrf"], boost_characters=ids, trace=trace))
        elif qtype is QueryType.RELATION:
            pair = ids[:2]
            ev.add(r.by_dict(pair, question, cutoff, limits["relation_dict"], together=True, trace=trace), "dict")
            ev.add(r.hybrid(question, cutoff, limits["relation_rrf"], boost_characters=pair, trace=trace))
        elif qtype is QueryType.FIRST:
            first = r.first_appearance(ids[:2], cutoff)
            if first is not None:
                trace.use("dict")
                ev.add([first], "dict")
            ev.add(r.hybrid(question, cutoff, limits["first_rrf"], boost_characters=ids, trace=trace))
        else:  # FACT, UNKNOWN_NAME(낱말을 뺀 질문)
            ev.add(r.hybrid(question, cutoff, limits["fact_rrf"], boost_characters=ids, trace=trace))

        ev.add_context(r, config.CONTEXT_WINDOW)
        return ev.chunks()

    def retrieve(
        self, question: str, cutoff: int, trace: RetrievalTrace | None = None, route: Route | None = None
    ) -> tuple[QueryType, list[Chunk], list[str]]:
        """(유형, 근거 후보, 인물 ID). 모르는 이름이면 그 낱말을 뺀 질문으로 찾는다."""
        route = route or self.router.route(question, cutoff)
        query = question
        if route.qtype is QueryType.UNKNOWN_NAME and route.unknown is not None:
            query = strip_word(question, route.unknown.word)
            if not _has_content(query):
                return route.qtype, [], route.character_ids
        return route.qtype, self.gather(query, cutoff, route, trace), route.character_ids

    # -------------------------------------------------------------------- ask

    def ask(
        self,
        question: str,
        progress: Progress,
        history: list[Turn] | None = None,
        use_llm: bool = True,
    ) -> Answer:
        cutoff = progress.current_sequence
        trace = RetrievalTrace()
        route = self.router.route(question, cutoff)
        qtype, candidates, character_ids = self.retrieve(question, cutoff, trace, route)

        notice, asked = "", question
        if qtype is QueryType.UNKNOWN_NAME and route.unknown is not None:
            notice = unknown_name_notice(progress.label, route.unknown.word, route.unknown.suggestion)
            asked = strip_word(question, route.unknown.word)

        # 검색기의 필터만 믿지 않고 최종 후보를 다시 검증한다.
        ranked, blocked = firewall.enforce(candidates, cutoff)
        # LLM에는 서술 순서로, 검색 결과 표시는 관련도 순으로 전달한다.
        evidence = sorted(ranked, key=_evidence_order)

        if not evidence:
            answer = Answer(NEUTRAL_ANSWER, [], qtype, "no_evidence", cutoff)
        elif self.generator is None or not use_llm:
            answer = self._extractive(qtype, ranked, character_ids, cutoff)
        else:
            # 진행도를 뒤로 돌렸을 때 이후 범위에서 생성된 대화는 컨텍스트에서 제외한다.
            safe_history = [t for t in (history or []) if t.cutoff <= cutoff][-self.history_turns :]
            try:
                answer = self._generate(asked, question, progress, qtype, evidence, safe_history, ranked)
            except firewall.SpoilerLeakError:
                raise
            except Exception as exc:  # 네트워크·인증 오류 등은 검색 결과 표시로 대체
                answer = self._extractive(qtype, ranked, character_ids, cutoff)
                answer.note = f"Claude 호출 실패({exc.__class__.__name__}): {exc}"

        if notice:
            answer.notice = notice
            answer.text = f"{notice}\n\n{answer.text}" if answer.evidence else notice
        answer.question, answer.asked = question, asked
        answer.blocked_ids = [c.chunk_id for c in blocked]
        answer.channels = list(trace.channels)
        answer.retrieval_note = trace.note()
        answer.route = route
        self.logger.log(
            {
                "user_id": progress.user_id,
                "series_id": progress.series_id,
                "progress": progress.label,
                "cutoff": cutoff,
                "question": question,
                "query_type": qtype.value,
                "character_ids": character_ids,
                "intent": route.intent.intent,
                "intent_method": route.intent.method,
                "intent_top_sim": route.intent.top_sim,
                "unknown_name": [route.unknown.word, route.unknown.suggestion] if route.unknown else None,
                "evidence": [
                    {"id": c.chunk_id, "channels": list(c.channels), "mention_types": list(c.mention_types)}
                    for c in answer.evidence
                ],
                "blocked_ids": answer.blocked_ids,
                "mode": answer.mode,
                "channels": answer.channels,
                "skipped_channels": trace.skipped,
                "retrieval_note": answer.retrieval_note,
                "issues": answer.verification.issues if answer.verification else [],
                "note": answer.note,
            }
        )
        return answer

    def _guide(self, qtype: QueryType, ranked: list[Chunk]) -> str:
        guide = ANSWER_GUIDES.get(qtype.value, "")
        if qtype is QueryType.FIRST:
            first = next((c for c in ranked if "dict" in c.channels), None)
            where = f"[{first.chunk_id}]({first.location_label})" if first else "근거 중 가장 앞선 장면"
            guide = guide.format(first=where)
        return guide

    def _generate(
        self,
        question: str,
        original_question: str,
        progress: Progress,
        qtype: QueryType,
        evidence: list[Chunk],
        history: list[Turn],
        ranked: list[Chunk],
    ) -> Answer:
        cutoff = progress.current_sequence
        guide = self._guide(qtype, ranked)
        feedback: str | None = None
        verification: Verification | None = None
        for _ in range(2):
            draft = self.generator.generate(
                question=question,
                progress_label=progress.label,
                cutoff=cutoff,
                evidence=evidence,
                history=history,
                feedback=feedback,
                guide=guide,
            )
            # 사용자가 질문에 직접 쓴 낱말(모르는 이름 포함)은 답에 나와도 미래 이름 위반으로 보지 않는다.
            verification = verify(draft, evidence, cutoff, original_question, self.characters)
            if verification.passed:
                return Answer(draft, evidence, qtype, "llm", cutoff, verification)
            feedback = "; ".join(verification.issues)
        return Answer(
            NEUTRAL_ANSWER,
            evidence,
            qtype,
            "fallback",
            cutoff,
            verification,
            note="답변 검증에 실패해 안전한 응답으로 대체했습니다.",
        )

    def _extractive(self, qtype: QueryType, evidence: list[Chunk], character_ids: list[str], cutoff: int) -> Answer:
        if qtype is QueryType.FIRST and character_ids:
            # 이 시점에 독자가 아는 이름으로 부른다 (정체 공개 전이면 공개 전 이름).
            ids = character_ids[:2]
            names = [n for i in ids if (n := self.characters.display_name(i, cutoff))]
            first = self.retriever.first_appearance(ids, cutoff)
            if first and len(names) == len(ids):
                if len(names) == 1:
                    where = f"'{names[0]}'{_topic_josa(names[0])} {first.location_label}에서 처음 언급돼요."
                else:
                    pair = f"'{names[0]}'와(과) '{names[1]}'{_topic_josa(names[1])}"
                    where = f"{pair} {first.location_label}에서 처음 함께 나와요."
                # 근거 표시는 첫 등장 문단을 맨 앞에, 이어서 앞뒤 문단·RRF (첫 등장이 묘사·대명사면 이름은 근처에 있다).
                shown = [c for c in evidence if c.chunk_id == first.chunk_id] or [first]
                rest = [c for c in evidence if c.chunk_id != first.chunk_id]
                return Answer(f"{where} [{first.chunk_id}]", shown + rest, qtype, "extractive", cutoff)

        lines = ["Claude가 연결되지 않아 검색된 근거를 그대로 보여드려요.", ""]
        # 노트·요약은 모두(서술 순서로), 원문 문단은 관련도 상위 4개만.
        derived = sorted((c for c in evidence if c.content_type != RAW), key=_evidence_order)
        raw = [c for c in evidence if c.content_type == RAW and "context" not in c.channels]
        for c in derived:
            lines.append(f"**{c.location_label}** [{c.chunk_id}]\n{c.text}\n")
        for c in raw[: (2 if derived else 4)]:
            excerpt = c.text.replace("\n\n", " ")
            if len(excerpt) > 220:
                excerpt = excerpt[:220] + "…"
            lines.append(f"- **{c.location_label}** [{c.chunk_id}] {excerpt}")
        return Answer("\n".join(lines), evidence, qtype, "extractive", cutoff)
