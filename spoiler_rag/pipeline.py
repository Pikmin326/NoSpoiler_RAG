"""질의 처리 파이프라인.

사용자 질문 + 진행도
  -> 인물 인식(인물 사전, 시점 제한) / 질문 유형 라우팅
  -> 진행도 pre-filter가 걸린 검색 (신경망 임베딩·BM25 채널 + 구조화 조회)
  -> firewall 재검증
  -> 허용된 근거만으로 답변 생성
  -> 출력 검증 (실패 시 1회 재생성, 그래도 실패하면 중립 응답)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import firewall
from .corpus import Corpus, load_novel, paragraph_chunks
from .characters import CharacterDict
from .index import DenseSource
from .llm import Generator
from .models import Chunk, Progress, Turn
from .retriever import RetrievalTrace, SpoilerSafeRetriever
from .intents import IntentClassifier, build_intent_classifier
from .names import NameResolver
from .router import QueryRouter, QueryType, Route
from .store import QueryLogger
from .summaries import DerivedIndex, build_in_memory
from .verifier import Verification, verify

NEUTRAL_ANSWER = "현재 읽은 범위의 근거만으로는 확인할 수 없어요."


@dataclass
class Answer:
    text: str
    evidence: list[Chunk]
    query_type: QueryType
    mode: str  # llm | extractive | fallback | no_evidence
    cutoff: int
    verification: Verification | None = None
    blocked_ids: list[str] = field(default_factory=list)
    note: str = ""
    channels: list[str] = field(default_factory=list)  # 하이브리드 검색에 실제로 쓴 채널
    retrieval_note: str = ""  # 빠진 채널과 그 사유 (예: 키 없음으로 dense 제외)
    route: Route | None = None  # 질문 유형 판별 결과 (인물·의도·모르는 이름)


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
    return corpus, paragraph_chunks(corpus), characters


def _topic_josa(word: str) -> str:
    """받침 유무에 따라 '은/는'을 고른다."""
    last = word[-1] if word else ""
    if "가" <= last <= "힣":
        return "은" if (ord(last) - ord("가")) % 28 else "는"
    return "은(는)"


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
        """`summaries_path`의 캐시가 유효하면 쓰고, 빠진 부분은 추출식으로 메모리에서 채운다.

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

    # --------------------------------------------------------------- retrieval

    def retrieve(
        self, question: str, cutoff: int, trace: RetrievalTrace | None = None, route: Route | None = None
    ) -> tuple[QueryType, list[Chunk], list[str]]:
        # 사람마다 대표 ID 하나. 정체가 공개된 인물은 사전 조회에서 묶인다(공개 전에는 별개).
        route = route or self.router.route(question, cutoff)
        qtype, character_ids = route.qtype, route.character_ids
        r = self.retriever

        # 유형별 근거 구성(§5.3)은 단계 5에서 바꾼다. 지금은 새 7유형을 기존 검색 분기에 대응시킨다.
        # UNKNOWN_NAME의 고정 문구·제안도 단계 5(answer.py)에서 붙이고, 여기서는 사실 질문처럼 찾는다.
        if qtype is QueryType.SUMMARY:
            summaries = self.derived.summary_context(cutoff)
            # 요약이 있으면 요약 + 가장 최근 장면, 없으면 원문 타임라인으로 대체한다.
            candidates = summaries + r.recent(cutoff, 2) if summaries else r.timeline(cutoff)
        elif qtype in (QueryType.CHAR_DETAIL, QueryType.CHAR_ACTIVITY):
            candidates = r.by_characters(character_ids, cutoff, limit=8) + r.hybrid(
                question, cutoff, top_k=4, boost_characters=character_ids, trace=trace
            )
        elif qtype is QueryType.RELATION:
            candidates = r.by_characters(character_ids[:2], cutoff, together=True, limit=8) + r.hybrid(
                question, cutoff, top_k=4, boost_characters=character_ids, trace=trace
            )
        elif qtype is QueryType.FIRST:
            first = r.first_appearance(character_ids[:2], cutoff)
            candidates = ([first] if first else []) + r.hybrid(
                question, cutoff, top_k=3, boost_characters=character_ids, trace=trace
            )
        else:
            candidates = r.hybrid(question, cutoff, top_k=6, boost_characters=character_ids, trace=trace)

        return qtype, candidates, character_ids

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

        # 검색기의 필터만 믿지 않고 최종 후보를 다시 검증한다.
        ranked, blocked = firewall.enforce(candidates, cutoff)
        # LLM에는 서술 순서로, 검색 결과 표시는 관련도 순으로 전달한다.
        evidence = sorted(ranked, key=lambda c: c.sequence_start)

        if not evidence:
            answer = Answer(NEUTRAL_ANSWER, [], qtype, "no_evidence", cutoff)
        elif self.generator is None or not use_llm:
            answer = self._extractive(question, qtype, ranked, character_ids, cutoff)
        else:
            # 진행도를 뒤로 돌렸을 때 이후 범위에서 생성된 대화는 컨텍스트에서 제외한다.
            safe_history = [t for t in (history or []) if t.cutoff <= cutoff][-self.history_turns :]
            try:
                answer = self._generate(question, progress, qtype, evidence, safe_history)
            except firewall.SpoilerLeakError:
                raise
            except Exception as exc:  # 네트워크·인증 오류 등은 검색 결과 표시로 대체
                answer = self._extractive(question, qtype, ranked, character_ids, cutoff)
                answer.note = f"Claude 호출 실패({exc.__class__.__name__}): {exc}"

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
                "evidence_ids": [c.chunk_id for c in answer.evidence],
                "blocked_ids": answer.blocked_ids,
                "mode": answer.mode,
                "channels": answer.channels,
                "skipped_channels": trace.skipped,
                "issues": answer.verification.issues if answer.verification else [],
                "note": answer.note,
            }
        )
        return answer

    def _generate(
        self,
        question: str,
        progress: Progress,
        qtype: QueryType,
        evidence: list[Chunk],
        history: list[Turn],
    ) -> Answer:
        cutoff = progress.current_sequence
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
            )
            verification = verify(draft, evidence, cutoff, question, self.characters)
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

    def _extractive(
        self,
        question: str,
        qtype: QueryType,
        evidence: list[Chunk],
        character_ids: list[str],
        cutoff: int,
    ) -> Answer:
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
                return Answer(f"{where} [{first.chunk_id}]", [first], qtype, "extractive", cutoff)

        lines = ["Claude가 연결되지 않아 검색된 근거 문단을 그대로 보여드려요.", ""]
        limit = len(evidence) if qtype is QueryType.SUMMARY else 4
        for c in evidence[:limit]:
            if c.content_type != "raw_chunk":
                # 요약·상태 레코드는 이미 짧고 줄 단위로 근거 ID가 붙어 있어 자르지 않는다.
                lines.append(f"**{c.location_label}** [{c.chunk_id}]\n{c.text}\n")
                continue
            excerpt = c.text.replace("\n\n", " ")
            if len(excerpt) > 220:
                excerpt = excerpt[:220] + "…"
            lines.append(f"- **{c.location_label}** [{c.chunk_id}] {excerpt}")
        return Answer("\n".join(lines), evidence, qtype, "extractive", cutoff)
