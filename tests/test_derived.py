"""요약의 스포일러 안전성과 재현성 테스트: 장 요약 S(사전 추출 결과)와 10장 구간 요약 G (CLAUDE.md §5.3).

샘플 소설은 8장이라 구간 크기를 3장으로 줄여 시험한다: G001 = 1권 1~3장, G002 = 1권 4장~2권 2장, G003 = 2권 3~4장.
"""

from __future__ import annotations

import json

import pytest

from spoiler_rag import SpoilerSafeRAG
from spoiler_rag.characters import CharacterDict
from spoiler_rag.config import SAMPLE_CHARACTERS_PATH as CHARACTERS_PATH
from spoiler_rag.config import SAMPLE_NOVEL_PATH as NOVEL_PATH
from spoiler_rag.corpus import load_novel, paragraph_chunks
from spoiler_rag.firewall import enforce
from spoiler_rag.models import NOTE, RAW, Progress
from spoiler_rag.router import QueryType
from spoiler_rag.summaries import (
    CHAPTER,
    SEGMENT,
    ClaudeSummarizer,
    DerivedBuilder,
    DerivedIndex,
    ExtractiveSummarizer,
    SummaryStore,
    build_in_memory,
    chapter_summary_chunks,
    segments_of,
)
from tests.test_spoiler_safety import RecordingGenerator

SEG = 3  # 시험용 구간 크기


def make_parts(data: dict | None = None):
    catalog = CharacterDict.from_dict(data) if data else CharacterDict.load(CHARACTERS_PATH)
    corpus = load_novel(NOVEL_PATH, catalog.series_id, catalog.series_title)
    chunks = paragraph_chunks(corpus)
    catalog.bind(corpus)
    return corpus, chunks, catalog


def sample_data() -> dict:
    return json.loads(CHARACTERS_PATH.read_text(encoding="utf-8"))


class FakeSummarizer:
    """입력을 기록하고, 근거 첫 항목을 인용하는 요약을 돌려준다."""

    model = "fake"

    def __init__(self, reply: str | None = None):
        self.tasks = []
        self.reply = reply

    def summarize(self, task, feedback=None):
        self.tasks.append((task, feedback))
        return self.reply if self.reply is not None else f"요약입니다. [{task.evidence[0].chunk_id}]"


def run(summarizer, store=None, parts=None):
    corpus, chunks, catalog = parts or make_parts()
    store = store if store is not None else SummaryStore()
    report = DerivedBuilder(corpus, chunks, catalog, summarizer, store, segment_chapters=SEG).run()
    return store, report


@pytest.fixture(scope="module")
def built():
    corpus, chunks, catalog = make_parts()
    store, _ = run(ExtractiveSummarizer(), parts=(corpus, chunks, catalog))
    return corpus, chunks, catalog, store


# ------------------------------------------------------------- 장 요약 (S)


def test_chapter_summaries_come_from_the_dictionary_with_s_ids():
    corpus, chunks, catalog = make_parts()
    summaries = chapter_summary_chunks(corpus, chunks, catalog)
    assert [c.chunk_id for c in summaries] == [f"S{i:04d}" for i in range(1, 9)]
    by_chapter = {s.chapter: s.text for s in catalog.chapter_summary_list}
    for c, ch in zip(summaries, corpus.chapters):
        assert c.content_type == CHAPTER
        assert c.text == by_chapter[(ch.book_number, ch.chapter_number)]
        assert (c.sequence_start, c.sequence_end) == (ch.sequence_start, ch.sequence_end)
        assert c.location_label == f"{ch.label} 요약"


def test_chapter_missing_from_the_dictionary_gets_an_extractive_summary():
    data = sample_data()
    data["chapter_summaries"] = [s for s in data["chapter_summaries"] if s["chapter"] != [1, 2]]
    corpus, chunks, catalog = make_parts(data)
    s2 = chapter_summary_chunks(corpus, chunks, catalog)[1]
    ch2 = corpus.chapter(1, 2)
    assert s2.chunk_id == "S0002" and s2.sequence_end == ch2.sequence_end
    assert "[P0006]" in s2.text  # 그 장 원문 문장에 근거 ID를 붙인다
    cited = [int(x) for x in __import__("re").findall(r"\[P(\d{4})\]", s2.text)]
    assert cited and all(ch2.sequence_start <= s <= ch2.sequence_end for s in cited)


def test_without_a_dictionary_every_chapter_is_extractive():
    corpus, chunks, catalog = make_parts({"characters": [], "mentions": []})
    summaries = chapter_summary_chunks(corpus, chunks, catalog)
    assert len(summaries) == len(corpus.chapters)
    assert all("[P" in c.text for c in summaries)


# -------------------------------------------------------- 구간 요약 입력 범위


def test_segments_group_chapters_in_order_across_books():
    corpus, _, _ = make_parts()
    segs = segments_of(corpus, SEG)
    assert [s.record_id for s in segs] == ["G001", "G002", "G003"]
    assert [s.label for s in segs] == ["1권 1~3장", "1권 4장~2권 2장", "2권 3~4장"]
    assert [s.scope_end for s in segs] == [13, 23, 30]


def test_summarizer_only_sees_chapter_summaries_of_its_segment():
    corpus, chunks, catalog = make_parts()
    fake = FakeSummarizer()
    run(fake, parts=(corpus, chunks, catalog))
    assert [t.label for t, _ in fake.tasks] == ["1권 1~3장", "1권 4장~2권 2장", "2권 3~4장"]
    first, _ = fake.tasks[0]
    assert [c.chunk_id for c in first.evidence] == ["S0001", "S0002", "S0003"]
    assert all(c.sequence_end <= 13 for c in first.evidence)
    assert first.context == []
    sent = "\n".join(c.text for c in first.evidence)
    later = [s.text for s in catalog.chapter_summary_list if s.seq > 13]
    assert later and not any(t in sent for t in later)


def test_segment_context_is_only_the_previous_segment():
    fake = FakeSummarizer()
    run(fake)
    (_, _), (second, _), (third, _) = fake.tasks
    assert second.context == ["요약입니다. [S0001]"]
    assert third.context == ["요약입니다. [S0004]"]


# -------------------------------------------------------------- 레코드 속성


def test_every_record_carries_scope_evidence_and_metadata(built):
    corpus, chunks, catalog, store = built
    assert [r.record_id for r in store.records] == ["G001", "G002", "G003"]
    for r, seg in zip(store.records, segments_of(corpus, SEG)):
        assert r.kind == SEGMENT
        assert r.generation_scope_end == seg.scope_end == r.sequence_end
        assert r.sequence_start == seg.chapters[0].sequence_start
        assert r.evidence_chunk_ids and r.model and r.prompt_version and r.created_at and r.source_hash
        assert r.status == "extractive"
        assert all(i.startswith("S") for i in r.evidence_chunk_ids)


def test_records_contain_no_name_the_reader_has_not_met_yet(built):
    corpus, chunks, catalog, store = built
    for r in store.records:
        for term in catalog.future_terms(r.generation_scope_end):
            assert term not in r.text, (r.record_id, term)


def test_old_cache_with_chapter_book_and_snapshot_records_is_dropped(tmp_path):
    path = tmp_path / "s.json"
    store, _ = run(ExtractiveSummarizer())
    store.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    old = {"record_id": "S0001", "kind": "chapter_summary", "book_number": 1, "chapter_number": 1}
    raw["records"] += [old, dict(old, record_id="B0001", kind="book_summary"), dict(old, kind="character_snapshot")]
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    loaded = SummaryStore.load(path)
    assert [r.record_id for r in loaded.records] == ["G001", "G002", "G003"]


def test_derived_chunks_pass_the_firewall_only_inside_the_range(built):
    corpus, chunks, catalog, store = built
    index = DerivedIndex(corpus.series_id, store.records, chapter_summary_chunks(corpus, chunks, catalog))
    cutoff = corpus.chapter(1, 4).sequence_end
    pool = [r.as_chunk(corpus.series_id) for r in store.records] + index.chapter_summaries(corpus.max_sequence)
    allowed, blocked = enforce(pool, cutoff)
    assert allowed and blocked
    assert all(c.sequence_end <= cutoff for c in allowed)
    # 조회기도 같은 경계를 지킨다.
    for c in index.summary_context(cutoff, max_items=1) + index.chapter_summaries(cutoff) + index.segment_summaries(cutoff):
        assert c.sequence_end <= cutoff


def test_summary_context_uses_finished_segments_when_chapters_are_many(built):
    corpus, chunks, catalog, store = built
    index = DerivedIndex(corpus.series_id, store.records, chapter_summary_chunks(corpus, chunks, catalog))
    ch5 = corpus.chapter(2, 1).sequence_end  # 5장까지 읽음: G001(1~3장) 끝남, G002(4~6장)는 아직
    assert [c.chunk_id for c in index.summary_context(ch5, max_items=10)] == ["S0001", "S0002", "S0003", "S0004", "S0005"]
    assert [c.chunk_id for c in index.summary_context(ch5, max_items=3)] == ["G001", "S0004", "S0005"]
    end = corpus.max_sequence
    assert [c.chunk_id for c in index.summary_context(end, max_items=3)] == ["G001", "G002", "G003"]


# ------------------------------------------------------------------ 검증 실패


def test_leaky_summary_is_rejected_and_replaced_with_extractive():
    fake = FakeSummarizer(reply="회색 기사의 정체는 카이든이다. [S0001]")
    store, _ = run(fake)
    g1 = store.get("G001")
    assert g1.status == "fallback"
    assert "카이든" not in g1.text
    assert any("카이든" in i for i in g1.issues)
    # 1회 재생성 후 포기하고, 재시도 때는 실패 사유가 피드백으로 전달된다.
    first_calls = [(t, fb) for t, fb in fake.tasks if t.label == "1권 1~3장"]
    assert len(first_calls) == 2 and first_calls[1][1]


def test_citing_an_id_outside_the_segment_is_rejected():
    store, _ = run(FakeSummarizer(reply="요약. [S0008]"))
    assert store.get("G001").status == "fallback"
    assert any("S0008" in i for i in store.get("G001").issues)


def test_api_error_falls_back_without_aborting_the_build():
    class Broken:
        model = "broken"

        def summarize(self, task, feedback=None):
            raise ConnectionError("network down")

    store, report = run(Broken())
    assert report.by_status == {"fallback": report.created} and report.created == 3
    assert "ConnectionError" in store.get("G001").issues[0]


# ------------------------------------------------------- 캐시와 재현성


def test_cache_roundtrip_and_resume(tmp_path):
    path = tmp_path / "s.json"
    store, _ = run(ExtractiveSummarizer())
    store.save(path)
    loaded = SummaryStore.load(path)
    assert len(loaded) == len(store)
    _, report = run(ExtractiveSummarizer(), loaded)
    assert report.created == 0 and report.skipped == 3  # 이어서 하기: 유효한 레코드는 건너뛴다


def test_corrupt_cache_is_ignored(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{not json", encoding="utf-8")
    assert len(SummaryStore.load(path)) == 0


def test_changed_chapter_summary_invalidates_only_its_segment():
    store, _ = run(ExtractiveSummarizer())
    data = sample_data()
    for s in data["chapter_summaries"]:
        if s["chapter"] == [2, 3]:  # G003
            s["text"] += " 문장이 하나 더 있다."
    _, report = run(ExtractiveSummarizer(), store, make_parts(data))
    assert report.dropped_stale == 1 and report.created == 1


def test_extractive_records_are_upgraded_by_a_real_summarizer():
    store, _ = run(ExtractiveSummarizer())
    _, report = run(FakeSummarizer(), store)
    assert report.created == 3
    assert {r.status for r in store.records} == {"verified"}
    assert {r.model for r in store.records} == {"fake"}


def test_pending_lists_only_segments_that_need_claude():
    corpus, chunks, catalog = make_parts()
    store, _ = run(FakeSummarizer())  # 모두 verified
    assert DerivedBuilder(corpus, chunks, catalog, FakeSummarizer(), store, SEG).pending() == []
    fresh = DerivedBuilder(corpus, chunks, catalog, FakeSummarizer(), SummaryStore(), SEG).pending()
    assert [seg.record_id for seg, _ in fresh] == ["G001", "G002", "G003"]


def test_claude_prompt_contains_only_given_evidence():
    class FakeClient:
        def __init__(self):
            self.sent = []

            class _M:
                def create(inner, **kw):
                    self.sent.append(kw)

                    class R:
                        stop_reason = "end_turn"
                        content = [type("B", (), {"type": "text", "text": "요약 [S0001]"})()]
                        usage = None

                    return R()

            self.messages = _M()

    corpus, chunks, catalog = make_parts()
    client = FakeClient()
    run(ClaudeSummarizer(client, "m"), parts=(corpus, chunks, catalog))
    first_prompt = client.sent[0]["messages"][0]["content"]
    later = [s.text for s in catalog.chapter_summary_list if s.seq > 13]
    assert not any(t[:20] in first_prompt for t in later)
    assert "<evidence>" in first_prompt and "1권 1~3장" in first_prompt and 'id="S0001"' in first_prompt


# ------------------------------------------------------------- 답변 단계


def test_summary_question_uses_chapter_summaries_within_progress():
    gen = RecordingGenerator()
    rag = SpoilerSafeRAG.build(NOVEL_PATH, CHARACTERS_PATH, generator=gen)
    progress = rag.progress_for(1, 3)
    answer = rag.ask("지금까지 줄거리 요약해 줘", progress)
    assert answer.query_type is QueryType.SUMMARY
    assert all(c.sequence_end <= progress.current_sequence for c in answer.evidence)
    summaries = [c for c in answer.evidence if c.content_type == CHAPTER]
    assert [c.chunk_id for c in summaries] == ["S0001", "S0002", "S0003"]
    assert all(c.channels == ("summary",) for c in summaries)
    recent = [c for c in answer.evidence if c.content_type == RAW]
    assert [c.sequence_end for c in recent] == [12, 13] and all(c.channels == ("recent",) for c in recent)


def test_mid_chapter_progress_excludes_the_current_chapter_summary():
    rag = SpoilerSafeRAG.build(NOVEL_PATH, CHARACTERS_PATH, generator=RecordingGenerator())
    ch3 = rag.corpus.chapter(1, 3)
    mid = Progress("u", rag.corpus.series_id, 1, 3, ch3.sequence_start)  # 3장의 첫 문단까지만 읽음
    answer = rag.ask("지금까지 줄거리 요약해 줘", mid)
    assert all(c.sequence_end <= mid.current_sequence for c in answer.evidence)
    assert not any(c.location_label == "1권 3장 요약" for c in answer.evidence)


def test_activity_question_uses_notes_and_dictionary_paragraphs_within_progress():
    gen = RecordingGenerator()
    rag = SpoilerSafeRAG.build(NOVEL_PATH, CHARACTERS_PATH, generator=gen)
    early = rag.progress_for(1, 2)
    answer = rag.ask("리안은 지금까지 어떤 일을 겪었어?", early)
    assert answer.query_type is QueryType.CHAR_ACTIVITY
    assert {c.content_type for c in answer.evidence} <= {RAW, NOTE}
    notes = [c for c in answer.evidence if c.content_type == NOTE]
    expected = rag.characters.notes_of("C001", early.current_sequence)
    assert [c.text for c in notes] == [n.text for n in expected] and notes
    assert all(c.chunk_id.startswith("N") and c.location_label.endswith("리안 노트") for c in notes)
    lian = set(rag.characters.paragraphs_of(["C001"], early.current_sequence))
    assert lian and {c.sequence_end for c in answer.evidence if "dict" in c.channels} <= lian
    assert all(c.sequence_end <= early.current_sequence for c in answer.evidence)


def test_pipeline_without_cache_still_builds_summaries_in_memory():
    rag = SpoilerSafeRAG.build(NOVEL_PATH, CHARACTERS_PATH)
    assert rag.derived
    assert len(rag.derived.chapter_summaries(rag.corpus.max_sequence)) == 8


def test_build_in_memory_reads_a_valid_cache(tmp_path):
    corpus, chunks, catalog = make_parts()
    path = tmp_path / "s.json"
    store, _ = run(FakeSummarizer(), parts=(corpus, chunks, catalog))
    store.save(path)
    index = build_in_memory(corpus, chunks, catalog, path, segment_chapters=SEG)
    assert [c.text for c in index.segment_summaries(corpus.max_sequence)] == [r.text for r in store.records]
