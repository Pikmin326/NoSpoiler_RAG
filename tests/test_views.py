"""단계 6: 화면용 데이터 (CLAUDE.md §5.4). 실제 API 호출 없음.

샘플 사전: 회색 기사(C005)·하벨의 아들(C007)은 2권 3장(seq 25)에서 카이든(C006)으로 밝혀진다.
"""

from __future__ import annotations

import json

import pytest

from spoiler_rag.answer import load_sources
from spoiler_rag.config import SAMPLE_CHARACTERS_PATH, SAMPLE_NOVEL_PATH
from spoiler_rag.models import NOTE, RAW
from spoiler_rag.router import QueryType
from spoiler_rag.views import (
    Example,
    character_timeline,
    escape_markdown,
    examples_for,
    highlight,
    load_examples,
    option_label,
    reveal_notes,
    search_info,
)
from tests.test_answer import build

LIAN, HABEL, GREY_KNIGHT, KAIDEN, SON = "C001", "C002", "C005", "C006", "C007"
REVEAL = 25


@pytest.fixture(scope="module")
def sources():
    return load_sources(SAMPLE_NOVEL_PATH, SAMPLE_CHARACTERS_PATH)


@pytest.fixture(scope="module")
def rag():
    return build()


def cutoff_of(corpus, book, chapter):
    return corpus.chapter(book, chapter).sequence_end


# ------------------------------------------------------------- 인물 행적 탭


@pytest.mark.parametrize("chapter", [(1, 1), (1, 2), (1, 4), (2, 2), (2, 3), (2, 4)])
def test_timeline_only_up_to_cutoff(sources, chapter):
    corpus, _, characters = sources
    cutoff = cutoff_of(corpus, *chapter)
    for option in characters.character_options(cutoff):
        timeline = character_timeline(characters, corpus, option.id, cutoff)
        assert timeline, option.name
        for item in timeline:
            assert item.chapter.sequence_end <= cutoff
            assert all(p.seq <= cutoff for p in item.paragraphs)
            assert all(m.seq <= cutoff for p in item.paragraphs for m in p.mentions)


def test_timeline_matches_dictionary(sources):
    corpus, _, characters = sources
    cutoff = corpus.max_sequence
    timeline = character_timeline(characters, corpus, HABEL, cutoff)
    seqs = [p.seq for item in timeline for p in item.paragraphs]
    assert seqs == characters.paragraphs_of([HABEL], cutoff)
    notes = [n for item in timeline for n in item.notes]
    assert notes == [n.text for n in characters.notes_of(HABEL, cutoff)]
    starts = [item.chapter.sequence_start for item in timeline]
    assert starts == sorted(starts)
    for item in timeline:
        for p in item.paragraphs:
            assert (item.chapter.book_number, item.chapter.chapter_number) == (
                corpus.chapter_at(p.seq).book_number,
                corpus.chapter_at(p.seq).chapter_number,
            )
            assert p.chunk_id == f"P{p.seq:04d}"


def test_timeline_separate_before_reveal_merged_after(sources):
    corpus, _, characters = sources
    before = cutoff_of(corpus, 2, 2)
    assert before < REVEAL
    knight = character_timeline(characters, corpus, GREY_KNIGHT, before)
    knight_seqs = {p.seq for item in knight for p in item.paragraphs}
    assert knight_seqs == set(characters.paragraphs_of([GREY_KNIGHT], before))
    # 공개 전: 회색 기사의 행적에 하벨의 아들 문단이 섞이지 않는다.
    son_only = set(characters.paragraphs_of([SON], before)) - knight_seqs
    assert son_only
    assert not reveal_notes(characters, corpus, GREY_KNIGHT, before)

    after = cutoff_of(corpus, 2, 3)
    merged = character_timeline(characters, corpus, KAIDEN, after)
    merged_seqs = {p.seq for item in merged for p in item.paragraphs}
    assert son_only <= merged_seqs and knight_seqs <= merged_seqs
    notes = reveal_notes(characters, corpus, KAIDEN, after)
    assert notes and all("2권 3장" in n for n in notes)


def test_timeline_highlights_forms(sources):
    corpus, _, characters = sources
    timeline = character_timeline(characters, corpus, LIAN, corpus.max_sequence)
    named = [p for item in timeline for p in item.paragraphs if "리안" in p.forms]
    assert named
    assert "**리안**" in named[0].markdown


def test_option_label_hides_nothing_future(sources):
    corpus, _, characters = sources
    before = cutoff_of(corpus, 2, 2)
    labels = [option_label(o) for o in characters.character_options(before)]
    assert labels and not any("카이든" in label for label in labels)
    after = [option_label(o) for o in characters.character_options(cutoff_of(corpus, 2, 3))]
    assert any("카이든" in label for label in after)


def test_highlight_and_escape():
    assert highlight("리안이 웃었다.", ["리안"]) == "**리안**이 웃었다\\."
    # 긴 표기가 먼저, 겹치지 않게
    assert highlight("하벨 영감이 왔다", ["하벨", "하벨 영감"]) == "**하벨 영감**이 왔다"
    assert highlight("없음", []) == "없음"
    assert escape_markdown("*별* _밑줄_ #1 $5") == "\\*별\\* \\_밑줄\\_ \\#1 \\$5"


# ------------------------------------------------------------- 검색 정보


def test_search_info_records_channels_and_types(rag):
    progress = rag.progress_for(2, 4, "u")
    answer = rag.ask("하벨은 지금까지 어떤 일을 겪었어?", progress, use_llm=False)
    assert answer.query_type is QueryType.CHAR_ACTIVITY
    info = search_info(answer, rag.characters)
    assert info.query_type == "인물 행적"
    assert info.characters == ["하벨"]
    assert info.intent.startswith("행적·정리")
    assert len(info.rows) == len(answer.evidence)
    kinds = dict(info.kind_counts)
    assert kinds.get("인물 노트") == sum(c.content_type == NOTE for c in answer.evidence)
    assert kinds.get("원문") == sum(c.content_type == RAW for c in answer.evidence)
    counts = dict(info.channel_counts)
    assert counts.get("인물 사전") and counts.get("인물 노트")
    dict_rows = [r for r, c in zip(info.rows, answer.evidence) if "dict" in c.channels]
    assert dict_rows and all(r.mention_types for r in dict_rows)
    assert not info.unknown and not info.searched_question


def test_search_info_unknown_name_shows_stripped_question(rag):
    progress = rag.progress_for(2, 4, "u")
    answer = rag.ask("리온은 지금 어디 있어?", progress, use_llm=False)
    assert answer.query_type is QueryType.UNKNOWN_NAME
    info = search_info(answer, rag.characters)
    assert info.unknown == "'리온' → 혹시 '리안'?"
    assert info.searched_question == "지금 어디 있어?"
    assert answer.question == "리온은 지금 어디 있어?"


def test_search_info_names_use_cutoff_display_name(rag):
    # 공개 전에는 회색 기사로, 공개 후에는 카이든으로 보인다.
    before = rag.ask("회색 기사는 누구야?", rag.progress_for(2, 2, "u"), use_llm=False)
    assert search_info(before, rag.characters).characters == ["회색 기사"]
    after = rag.ask("회색 기사는 누구야?", rag.progress_for(2, 4, "u"), use_llm=False)
    assert search_info(after, rag.characters).characters == ["카이든"]


def test_search_info_hides_startup_retrieval_note(rag):
    answer = rag.ask("등대에 불을 켠 사람은?", rag.progress_for(1, 2, "u"), use_llm=False)
    answer.retrieval_note = "dense 제외: 키 없음"
    assert "dense 제외: 키 없음" in search_info(answer, rag.characters).notes
    assert "dense 제외: 키 없음" not in search_info(answer, rag.characters, retrieval_note=False).notes


# ------------------------------------------------------------- 예시 질문


def test_examples_filtered_by_progress_and_future_names(sources, rag):
    corpus, _, characters = sources
    examples = {
        corpus.series_id: [
            Example("리안은 누구야?", (1, 1)),
            Example("회색 기사는 누구야?", (1, 1)),  # 회색 기사는 1권 2장에 처음 나온다
            Example("카이든은 지금까지 무슨 일을 했어?", (1, 1)),  # 2권 3장
            Example("에일라는 왜 왔어?", (2, 1)),
        ]
    }
    early = [e.question for e in examples_for(examples, corpus.series_id, rag.progress_for(1, 1, "u"), characters)]
    assert early == ["리안은 누구야?"]
    mid = [e.question for e in examples_for(examples, corpus.series_id, rag.progress_for(2, 1, "u"), characters)]
    assert mid == ["리안은 누구야?", "회색 기사는 누구야?", "에일라는 왜 왔어?"]
    late = examples_for(examples, corpus.series_id, rag.progress_for(2, 3, "u"), characters)
    assert len(late) == 4


def test_examples_default_for_unknown_series(sources, rag):
    _, _, characters = sources
    out = examples_for({}, "nope", rag.progress_for(1, 1, "u"), characters)
    assert [e.question for e in out] == ["지금까지 줄거리 요약해 줘"]


def test_example_questions_file(sources, rag):
    corpus, _, characters = sources
    from spoiler_rag.config import EXAMPLE_QUESTIONS_PATH

    data = json.loads(EXAMPLE_QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert "mujeong" in data["series"]
    examples = load_examples(EXAMPLE_QUESTIONS_PATH)
    sample = examples[corpus.series_id]
    for chapter in corpus.chapters:
        progress = rag.progress_for(chapter.book_number, chapter.chapter_number, "u")
        future = characters.future_terms(progress.current_sequence)
        for e in examples_for(examples, corpus.series_id, progress, characters):
            assert not any(t in e.question for t in future), (chapter.label, e.question)
    assert len(examples_for(examples, corpus.series_id, rag.progress_for(2, 4, "u"), characters)) == len(sample)
