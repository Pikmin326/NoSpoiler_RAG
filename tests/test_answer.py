"""단계 5: 검색 결합과 답변 (CLAUDE.md §5.3). 실제 API 호출 없음(FakeEmbedder·기록용 생성기)."""

from __future__ import annotations

import json

import pytest

from spoiler_rag import SpoilerSafeRAG
from spoiler_rag.answer import strip_word, unknown_name_notice
from spoiler_rag.characters import CharacterDict
from spoiler_rag.config import EVIDENCE_LIMITS
from spoiler_rag.config import SAMPLE_CHARACTERS_PATH as CHARACTERS_PATH
from spoiler_rag.config import SAMPLE_NOVEL_PATH as NOVEL_PATH
from spoiler_rag.corpus import paragraph_chunks, parse_novel
from spoiler_rag.intents import KeywordIntentClassifier
from spoiler_rag.llm import ClaudeGenerator
from spoiler_rag.models import NOTE, RAW, Chunk
from spoiler_rag.retriever import RetrievalTrace
from spoiler_rag.router import QueryType
from spoiler_rag.verifier import verify
from tests.test_spoiler_safety import RecordingGenerator, fake_dense

LIAN, HABEL, SERA, GREY_KNIGHT, KAIDEN = "C001", "C002", "C003", "C005", "C006"


def build(generator=None, dense=True, log_path=None) -> SpoilerSafeRAG:
    return SpoilerSafeRAG.build(
        NOVEL_PATH,
        CHARACTERS_PATH,
        generator=generator,
        log_path=log_path,
        dense=fake_dense() if dense else None,
        intents=KeywordIntentClassifier(),
    )


@pytest.fixture(scope="module")
def rag() -> SpoilerSafeRAG:
    return build()


@pytest.fixture(scope="module")
def rag_bm25() -> SpoilerSafeRAG:
    return build(dense=False)


def cutoffs(rag):
    return [ch.sequence_end for ch in rag.corpus.chapters]


# ------------------------------------------------------------- dict 채널


@pytest.mark.parametrize("together", [False, True])
def test_dict_channel_is_prefiltered_at_every_cutoff(rag, together):
    ids = [LIAN, SERA] if together else [GREY_KNIGHT]
    requested: list[str] = []
    original = rag.retriever.dense.vectors

    def spy(pids):
        requested.extend(pids)
        return original(pids)

    rag.retriever.dense.vectors = spy
    try:
        for cutoff in cutoffs(rag):
            requested.clear()
            got = rag.retriever.by_dict(ids, "등대 불빛", cutoff, limit=50, together=together)
            seqs = (
                rag.characters.co_paragraphs(ids, cutoff) if together else rag.characters.paragraphs_of(ids, cutoff)
            )
            assert sorted(c.sequence_end for c in got) == seqs  # 후보 = 사전이 cutoff 이하에서 준 문단 전부
            # 점수 계산(벡터 조회) 대상부터 cutoff 이하만이다.
            assert all(int(pid[1:]) <= cutoff for pid in requested)
    finally:
        rag.retriever.dense.vectors = original


def test_dict_channel_ranks_by_question_similarity_and_respects_limit(rag):
    cutoff = rag.corpus.max_sequence
    all_lian = rag.retriever.by_dict([LIAN], "리안", cutoff, limit=100)
    top = rag.retriever.by_dict([LIAN], "리안", cutoff, limit=3)
    assert [c.chunk_id for c in top] == [c.chunk_id for c in all_lian[:3]]
    q = rag.retriever.dense.embed_query("리안")
    vecs = rag.retriever.dense.vectors([c.chunk_id for c in all_lian])
    sims = [float(vecs[c.chunk_id] @ q) for c in all_lian]
    assert sims == sorted(sims, reverse=True)


def test_dict_channel_without_embeddings_ranks_by_bm25_and_says_so(rag_bm25):
    trace = RetrievalTrace()
    cutoff = rag_bm25.corpus.max_sequence
    got = rag_bm25.retriever.by_dict([LIAN], "반사경", cutoff, limit=3, trace=trace)
    assert got and "반사경" in got[0].text
    assert "dict" in trace.channels and "BM25" in trace.note()


def test_rank_by_question_drops_candidates_after_cutoff(rag):
    future = rag.retriever._by_seq[20]
    past = rag.retriever._by_seq[3]
    assert rag.retriever.rank_by_question([future, past], "등대", cutoff=10) == [past]


# ------------------------------------------------------------ 유형별 근거


def ask(rag, question, book, chapter, generator=None):
    gen = generator or RecordingGenerator()
    rag.generator = gen
    try:
        answer = rag.ask(question, rag.progress_for(book, chapter))
    finally:
        rag.generator = None
    return answer, gen


def test_relation_evidence_comes_from_the_co_appearance_intersection(rag):
    answer, _ = ask(rag, "리안과 세라는 어떤 사이야?", 2, 4)
    assert answer.query_type is QueryType.RELATION
    cutoff = answer.cutoff
    co = set(rag.characters.co_paragraphs([LIAN, SERA], cutoff))
    from_dict = [c for c in answer.evidence if "dict" in c.channels]
    assert from_dict and {c.sequence_end for c in from_dict} <= co
    assert len(from_dict) <= EVIDENCE_LIMITS["relation_dict"]
    only_one = set(rag.characters.paragraphs_of([LIAN], cutoff)) ^ set(rag.characters.paragraphs_of([SERA], cutoff))
    assert not ({c.sequence_end for c in from_dict} & (only_one - co))


def test_first_question_uses_the_minimum_seq_and_its_neighbors(rag):
    answer, gen = ask(rag, "세라는 언제 처음 나와?", 2, 4)
    assert answer.query_type is QueryType.FIRST
    first = rag.characters.first_seq([SERA], answer.cutoff)
    from_dict = [c for c in answer.evidence if "dict" in c.channels]
    assert [c.sequence_end for c in from_dict] == [first]
    ch = rag.corpus.chapter_at(first)
    context = {c.sequence_end for c in answer.evidence if c.channels == ("context",)}
    assert {s for s in (first - 1, first + 1) if ch.sequence_start <= s <= ch.sequence_end} <= context | {
        c.sequence_end for c in answer.evidence
    }
    assert f"[P{first:04d}]" in gen.calls[0]["guide"]  # 생성기에 첫 등장 문단을 알려 준다


def test_first_joint_appearance_of_two_people(rag):
    answer, _ = ask(rag, "리안과 회색 기사가 처음 만난 건 언제야?", 2, 4)
    assert answer.query_type is QueryType.FIRST
    first = rag.characters.first_seq([LIAN, GREY_KNIGHT], answer.cutoff)
    assert [c.sequence_end for c in answer.evidence if "dict" in c.channels] == [first]


def test_detail_question_unions_dictionary_and_rrf(rag):
    answer, _ = ask(rag, "하벨은 어떤 사람이야?", 1, 4)
    assert answer.query_type is QueryType.CHAR_DETAIL
    channels = {ch for c in answer.evidence for ch in c.channels}
    assert {"dict", "context"} <= channels and channels & {"dense", "bm25"}
    assert len([c for c in answer.evidence if "dict" in c.channels]) <= EVIDENCE_LIMITS["detail_dict"]
    for c in answer.evidence:
        if "dict" in c.channels:
            assert c.mention_types and set(c.mention_types) <= {"name", "pronoun", "description"}


def test_activity_question_adds_all_notes_dictionary_and_rrf(rag):
    answer, _ = ask(rag, "하벨이 지금까지 한 일 정리해 줘", 2, 2)
    assert answer.query_type is QueryType.CHAR_ACTIVITY
    notes = [c for c in answer.evidence if c.content_type == NOTE]
    assert len(notes) == len(rag.characters.notes_of(HABEL, answer.cutoff)) > 0
    assert all(c.channels == ("note",) for c in notes)
    assert any("dict" in c.channels for c in answer.evidence)
    assert any(set(c.channels) & {"dense", "bm25"} for c in answer.evidence)  # 속성 질문 보완용 RRF


def test_notes_follow_the_identity_reveal(rag):
    before = rag.progress_for(1, 4).current_sequence
    after = rag.progress_for(2, 3).current_sequence
    assert rag.note_chunks(KAIDEN, before) == []
    merged = rag.note_chunks(KAIDEN, after)
    assert {c.text for c in merged} >= {n.text for n in rag.characters.notes_of(GREY_KNIGHT, before)}
    assert all(c.sequence_end <= after for c in merged)
    # 공개 전 회색 기사 노트는 그 이름으로 표시한다.
    assert any("회색 기사 노트" in c.location_label for c in merged)


@pytest.mark.parametrize(
    "question",
    ["등대세는 누가 걷어?", "하벨은 어떤 사람이야?", "리안과 세라는 어떤 사이야?", "세라는 언제 처음 나와?",
     "리안이 지금까지 한 일 정리해 줘", "지금까지 줄거리 요약해 줘"],
)
def test_evidence_reaches_the_generator_in_story_order(rag, question):
    for book, chapter in [(1, 3), (2, 2), (2, 4)]:
        answer, gen = ask(rag, question, book, chapter)
        sent = gen.calls[0]["evidence"]
        order = [(c.sequence_end, c.sequence_start, c.content_type != RAW) for c in sent]
        assert order == sorted(order), question
        assert all(c.sequence_end <= answer.cutoff for c in sent)
        assert all(c.channels for c in sent)  # 근거마다 채널 출처가 있다


def test_context_neighbors_stay_inside_the_chapter_and_cutoff(rag):
    for cutoff in cutoffs(rag):
        for chunk in rag.chunks:
            if chunk.sequence_end > cutoff:
                continue
            for n in rag.retriever.neighbors(chunk, cutoff):
                assert n.sequence_end <= cutoff
                assert (n.book_number, n.chapter_number) == (chunk.book_number, chunk.chapter_number)
                assert abs(n.sequence_end - chunk.sequence_end) == 1
    last_of_ch1 = rag.retriever._by_seq[5]
    assert [n.sequence_end for n in rag.retriever.neighbors(last_of_ch1, 30)] == [4]  # 6은 2장


def test_log_records_channels_and_mention_types(tmp_path):
    log = tmp_path / "q.jsonl"
    r = build(log_path=log)
    r.ask("하벨은 어떤 사람이야?", r.progress_for(1, 4), use_llm=False)
    row = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert row["query_type"] == "char_detail"
    assert any("dict" in e["channels"] and e["mention_types"] for e in row["evidence"])


# --------------------------------------------------------------- 모르는 이름

TINY_NOVEL = """# 1권
## 1장
리안은 등대에서 일했다.

리안은 밤마다 바다를 보았다.

## 2장
리온이 마을에 왔다.

리온은 등대에서 리안을 만났다.
"""
TINY_DICT = {
    "series_id": "tiny",
    "characters": [{"id": "C1", "kind": "named", "label": "리안"}, {"id": "C2", "kind": "named", "label": "리온"}],
    "mentions": [
        {"seq": 1, "char": "C1", "form": "리안", "type": "name"},
        {"seq": 2, "char": "C1", "form": "리안", "type": "name"},
        {"seq": 3, "char": "C2", "form": "리온", "type": "name"},
        {"seq": 4, "char": "C2", "form": "리온", "type": "name"},
        {"seq": 4, "char": "C1", "form": "리안", "type": "name"},
    ],
}


@pytest.fixture()
def tiny():
    corpus = parse_novel(TINY_NOVEL, "tiny")
    characters = CharacterDict.from_dict(TINY_DICT)
    characters.bind(corpus)
    return SpoilerSafeRAG(corpus, paragraph_chunks(corpus), characters, intents=KeywordIntentClassifier())


@pytest.mark.parametrize("use_llm", [False, True])
def test_future_name_and_nonexistent_name_get_the_same_answer(tiny, use_llm):
    progress = tiny.progress_for(1, 1)  # 리온(2장)은 아직 모른다
    gen = RecordingGenerator()
    tiny.generator = gen if use_llm else None
    future = tiny.ask("리온은 등대에서 뭐 했어?", progress)  # 미래 이름
    fake = tiny.ask("리운은 등대에서 뭐 했어?", progress)  # 없는 이름
    assert future.query_type is fake.query_type is QueryType.UNKNOWN_NAME
    assert future.text.replace("리온", "리운") == fake.text
    assert [c.chunk_id for c in future.evidence] == [c.chunk_id for c in fake.evidence]
    assert all(c.sequence_end <= progress.current_sequence for c in future.evidence)
    assert future.notice == "1권 1장까지의 내용에서는 '리온'이라는 이름을 찾을 수 없어요. 혹시 '리안'을 말씀하신 건가요?"
    assert future.text.startswith(future.notice)
    if use_llm:
        # 생성기는 그 낱말을 뺀 같은 질문·같은 근거를 받는다.
        a, b = gen.calls
        assert a["question"] == b["question"] == "등대에서 뭐 했어?"
        assert [c.chunk_id for c in a["evidence"]] == [c.chunk_id for c in b["evidence"]]


def test_unknown_name_alone_gives_only_the_notice(tiny):
    answer = tiny.ask("리온은?", tiny.progress_for(1, 1))
    assert answer.query_type is QueryType.UNKNOWN_NAME
    assert answer.text == answer.notice and answer.evidence == []


def test_future_and_nonexistent_names_without_suggestion_match_on_bm25(rag_bm25):
    """제안할 이름이 없는 미래 이름(에일라)과 없는 이름(오르텐)도 같은 근거·같은 응답이다."""
    progress = rag_bm25.progress_for(1, 2)
    future = rag_bm25.ask("에일라는 누구야?", progress, use_llm=False)
    fake = rag_bm25.ask("오르텐은 누구야?", progress, use_llm=False)
    assert future.query_type is fake.query_type is QueryType.FACT
    assert [c.chunk_id for c in future.evidence] == [c.chunk_id for c in fake.evidence]
    assert future.text == fake.text


def test_notice_josa_and_word_stripping():
    assert unknown_name_notice("1권 60장", "영자", "영채") == (
        "1권 60장까지의 내용에서는 '영자'라는 이름을 찾을 수 없어요. 혹시 '영채'를 말씀하신 건가요?"
    )
    assert "'형석'이라는" in unknown_name_notice("1권 3장", "형석", "형식")
    assert "'형식'을 말씀" in unknown_name_notice("1권 3장", "형석", "형식")
    assert strip_word("영자는 지금 어디 있어?", "영자") == "지금 어디 있어?"
    assert strip_word("그럼 '영자'가 평양 간 이유는?", "영자") == "그럼 평양 간 이유는?"


# ---------------------------------------------------------------- 검증·생성


def test_verifier_accepts_ids_cited_inside_given_summaries_but_not_invented_ones(rag):
    cutoff = rag.progress_for(1, 2).current_sequence
    summary = Chunk("G001", "요약 [S0001] [P0003]", "s", 1, 2, 1, cutoff, content_type="segment_summary")
    assert verify("답 [G001] [S0001] [P0003]", [summary], cutoff, "", rag.characters).passed
    v = verify("답 [S0002]", [summary], cutoff, "", rag.characters)
    assert not v.passed and "S0002" in v.issues[0]


def test_generator_gets_a_guide_for_each_type(rag):
    _, gen = ask(rag, "하벨이 지금까지 한 일 정리해 줘", 2, 2)
    assert "인물 노트(N)" in gen.calls[0]["guide"]
    _, gen = ask(rag, "지금까지 줄거리 요약해 줘", 2, 2)
    assert "장 요약(S)" in gen.calls[0]["guide"]


def test_claude_generator_records_token_usage():
    class Usage:
        input_tokens, output_tokens = 120, 30

    class Response:
        stop_reason = "end_turn"
        usage = Usage()
        content = [type("B", (), {"type": "text", "text": "답 [P0001]"})()]

    class Client:
        def __init__(self):
            self.sent = []
            self.messages = self

        def create(self, **kw):
            self.sent.append(kw)
            return Response()

    class Recorder:
        def __init__(self):
            self.rows = []

        def record(self, task, model, i, o=0):
            self.rows.append((task, model, i, o))

    client, usage = Client(), Recorder()
    gen = ClaudeGenerator(model="m", client=client, usage=usage)
    chunk = Chunk("P0001", "본문", "s", 1, 1, 1, 1)
    assert gen.generate(question="q", progress_label="1권 1장", cutoff=1, evidence=[chunk], history=[], guide="지시") == "답 [P0001]"
    assert usage.rows == [("answer", "m", 120, 30)]
    assert "<answer_guide>지시</answer_guide>" in client.sent[0]["messages"][-1]["content"]


def test_extractive_activity_answer_lists_notes(rag):
    answer = rag.ask("하벨이 지금까지 한 일 정리해 줘", rag.progress_for(2, 2), use_llm=False)
    assert answer.mode == "extractive"
    for n in rag.characters.notes_of(HABEL, answer.cutoff):
        assert n.text in answer.text

