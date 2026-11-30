"""인물 사전 조회(`CharacterDict`, v2 단계 2) 테스트.

- 이름을 알게 되는 위치, 정체 공개 전후의 묶음(cluster), display_name, future_terms
- mention type 필터, 공동 등장 창(window), 첫 등장
- 질문 속 이름 인식(최장 일치·조사)
- 손으로 만든 샘플 사전(data/sample_characters.json)의 정합성
"""

from __future__ import annotations

import pytest

from spoiler_rag import config
from spoiler_rag.characters import Character, CharacterDict, Mention
from spoiler_rag.config import SAMPLE_CHARACTERS_PATH, SAMPLE_NOVEL_PATH, parse_mention_types
from spoiler_rag.corpus import load_novel, parse_novel
from spoiler_rag.verifier import META_SPOILER_PHRASES, verify

LIAN, HAVEL, SERA, MORGAN, GREY_KNIGHT, KAIDEN, SON, AYLA = (f"C00{i}" for i in range(1, 9))
CH = {(1, 1): 5, (1, 2): 9, (1, 3): 13, (1, 4): 17, (2, 1): 20, (2, 2): 23, (2, 3): 26, (2, 4): 30}
REVEAL = 25  # 2권 3장 "내 이름은 카이든이다."


@pytest.fixture(scope="module")
def corpus():
    return load_novel(SAMPLE_NOVEL_PATH, "s")


@pytest.fixture(scope="module")
def chars(corpus) -> CharacterDict:
    d = CharacterDict.load(SAMPLE_CHARACTERS_PATH)
    d.bind(corpus)
    return d


def small(mentions: list[tuple], characters=None, links=()) -> CharacterDict:
    """테스트용 작은 사전. mentions = [(seq, char, form, type), ...]"""
    characters = characters or [Character("A", "named", "가람"), Character("B", "named", "나래")]
    return CharacterDict(characters, [Mention(*m) for m in mentions], identity_links=links)


# --------------------------------------------------------- 샘플 사전 정합성


def test_sample_dictionary_matches_the_novel(chars, corpus):
    text = {p.sequence: p.text for p in corpus.paragraphs}
    assert {(c.book_number, c.chapter_number): c.sequence_end for c in corpus.chapters} == CH
    for m in chars.mentions:
        assert 1 <= m.seq <= corpus.max_sequence
        if m.type != "omitted":
            assert m.form in text[m.seq], (m.seq, m.form)  # 표기는 그 문단 본문에 글자 그대로 있다
    for link in chars.identity_links:
        assert link.evidence in text[link.seq]
    # 장별 노트·장 요약의 seq는 그 장 마지막 문단이고, 모든 장에 요약이 있다.
    assert {s.chapter: s.seq for s in chars.chapter_summary_list} == CH
    assert all(CH[n.chapter] == n.seq for n in chars.chapter_notes)


def test_sample_records_every_mention_type(chars):
    assert {m.type for m in chars.mentions} == set(config.ALL_MENTION_TYPES)
    assert chars.kind(SON) == "unnamed"


def test_sample_notes_and_summaries_contain_no_future_name_or_hint(chars):
    banned = META_SPOILER_PHRASES + ("훗날", "장차", "결국")
    records = [(n.seq, n.text) for n in chars.chapter_notes] + [(s.seq, s.text) for s in chars.chapter_summary_list]
    for seq, text in records:
        for term in chars.future_terms(seq):
            assert term not in text, (seq, term)
        for phrase in banned:
            assert phrase not in text, (seq, phrase)


# ------------------------------------------------------ 이름을 알게 되는 위치


def test_names_become_known_at_their_first_name_mention(chars):
    assert "회색 기사" not in chars.names_known(7)
    assert chars.names_known(8)["회색 기사"] == {GREY_KNIGHT}
    assert "에일라" not in chars.names_known(17) and chars.names_known(18)["에일라"] == {AYLA}
    assert "카이든" not in chars.names_known(REVEAL - 1)
    assert chars.names_known(REVEAL)["카이든"] == {KAIDEN}
    # 묘사·대명사 표기는 이름이 아니다.
    assert "회색 갑옷을 입은 기사" not in chars.names_known(30)
    assert "그" not in chars.names_known(30)


def test_future_terms_are_names_the_reader_has_not_met(chars):
    assert chars.future_terms(9) == {"모르간 영주", "에일라", "카이든"}
    assert chars.future_terms(17) == {"에일라", "카이든"}
    assert chars.future_terms(REVEAL) == set()
    assert "하벨의 아들" not in chars.future_terms(1)  # 이름 없는 인물의 묘사 label은 금지어가 아니다


def test_future_terms_skip_strings_already_seen_in_read_text():
    # 인물 "우선"이 3문단에 처음 나오지만, 1문단에 부사 "우선"이 있다. 이미 읽은 글자이므로 금지어가 아니다.
    corpus = parse_novel("# 1권\n## 1장\n우선 밥부터 먹자.\n\n가람이 왔다.\n\n우선이 웃었다.", "s")
    d = small([(2, "A", "가람", "name"), (3, "B", "우선", "name")], [Character("A", "named", "가람"), Character("B", "named", "우선")])
    assert d.future_terms(2) == {"우선"}  # 본문을 모르면 이름 기준으로만 판단한다
    d.bind(corpus)
    assert d.future_terms(2) == set()


def test_verifier_uses_dictionary_future_terms(chars):
    leak = verify("회색 기사는 카이든이에요.", [], 17, "회색 기사는 누구야?", chars)
    assert any("카이든" in i for i in leak.issues)
    assert verify("회색 기사는 카이든이에요.", [], CH[(2, 3)], "회색 기사는 누구야?", chars).passed


# ------------------------------------------------------------ 정체 공개


def test_cluster_links_identities_only_after_the_reveal(chars):
    assert chars.cluster(GREY_KNIGHT, REVEAL - 1) == {GREY_KNIGHT}
    assert chars.cluster(SON, REVEAL - 1) == {SON}
    assert chars.cluster(GREY_KNIGHT, REVEAL) == {GREY_KNIGHT, KAIDEN, SON}
    assert chars.cluster(SON, 30) == {GREY_KNIGHT, KAIDEN, SON}  # 링크 두 개를 거쳐도 묶인다
    assert chars.representative(GREY_KNIGHT, REVEAL - 1) == GREY_KNIGHT
    assert chars.representative(GREY_KNIGHT, REVEAL) == KAIDEN  # 밝혀진 정체 쪽이 대표


def test_paragraphs_of_follow_the_cluster(chars):
    grey_before = chars.paragraphs_of([GREY_KNIGHT], 17)
    assert grey_before == [8, 9, 12, 13, 16, 17]
    assert chars.paragraphs_of([KAIDEN], 17) == []  # 공개 전: 카이든으로는 아무것도 나오지 않는다
    after = chars.paragraphs_of([KAIDEN], 30)
    assert set(grey_before) <= set(after) and 5 in after and 22 in after  # 회색 기사 + 하벨의 아들 + 카이든


def test_display_name_is_what_the_reader_knows(chars):
    assert chars.display_name(GREY_KNIGHT, 7) is None  # 아직 등장 전
    assert chars.display_name(GREY_KNIGHT, 30) == "회색 기사"
    assert chars.display_name(KAIDEN, REVEAL - 1) is None
    assert chars.display_name(KAIDEN, REVEAL) == "카이든"
    assert chars.display_name(SON, 4) is None
    assert chars.display_name(SON, 5) == "하벨의 아들"
    assert chars.display_name("C999", 30) is None


def test_display_name_uses_first_known_form_until_the_label_is_known():
    d = small([(1, "A", "형식", "name"), (4, "A", "이형식", "name")], [Character("A", "named", "이형식")])
    assert d.display_name("A", 3) == "형식"
    assert d.display_name("A", 4) == "이형식"


def test_character_options_merge_revealed_identities(chars):
    early = {o.name for o in chars.character_options(17)}
    assert early == {"리안", "하벨", "세라", "모르간 영주", "회색 기사", "하벨의 아들"}
    late = chars.character_options(30)
    kaiden = next(o for o in late if o.id == KAIDEN)
    assert kaiden.name == "카이든" and set(kaiden.other_names) == {"회색 기사", "하벨의 아들"}
    assert not any(o.id in (GREY_KNIGHT, SON) for o in late)  # 묶인 인물은 따로 나오지 않는다
    counts = [o.paragraphs for o in late]
    assert counts == sorted(counts, reverse=True)
    assert kaiden.paragraphs == len(chars.paragraphs_of([KAIDEN], 30))


def test_notes_follow_the_cluster_and_the_cutoff(chars):
    assert chars.notes_of(KAIDEN, 17) == []
    grey = chars.notes_of(GREY_KNIGHT, 17)
    assert [n.seq for n in grey] == [9, 13, 17]
    merged = chars.notes_of(KAIDEN, 30)
    assert {n.char for n in merged} == {GREY_KNIGHT, KAIDEN, SON}
    assert [n.seq for n in merged] == sorted(n.seq for n in merged)
    assert [s.chapter for s in chars.chapter_summaries(13)] == [(1, 1), (1, 2), (1, 3)]


# ------------------------------------------------------------ type 필터


def test_type_filter_controls_which_paragraphs_count(chars, monkeypatch):
    # 15·20문단의 모르간 영주는 "영주"(묘사)로만 나온다.
    assert chars.paragraphs_of([MORGAN], 20, types=("name",)) == [10, 11, 18]
    assert chars.paragraphs_of([MORGAN], 20) == [10, 11, 15, 18, 20]
    # 하벨의 아들은 묘사로만 나온다.
    assert chars.paragraphs_of([SON], 23, types=("name",)) == []
    assert chars.paragraphs_of([SON], 23) == [5, 22]
    assert [m.form for m in chars.mentions_in(15, [MORGAN], 30)] == ["영주"]
    assert chars.mentions_in(15, [MORGAN], 14) == []


def test_omitted_is_stored_but_excluded_by_default(monkeypatch):
    d = small([(1, "A", "가람", "name"), (3, "A", None, "omitted")])
    assert config.MENTION_TYPES == config.DEFAULT_MENTION_TYPES
    assert d.paragraphs_of(["A"], 5) == [1]
    assert d.paragraphs_of(["A"], 5, types=config.ALL_MENTION_TYPES) == [1, 3]
    monkeypatch.setattr(config, "MENTION_TYPES", config.ALL_MENTION_TYPES)  # D 구성(§8.2)
    assert d.paragraphs_of(["A"], 5) == [1, 3]


def test_mention_types_can_be_set_by_environment_value():
    assert parse_mention_types(None) == ("name", "pronoun", "description")
    assert parse_mention_types("") == config.DEFAULT_MENTION_TYPES
    assert parse_mention_types("name, pronoun,name") == ("name", "pronoun")
    with pytest.raises(ValueError):
        parse_mention_types("name,subject")


# ------------------------------------------------------------ 공동 등장


def test_co_paragraphs_window():
    d = small([(1, "A", "가람", "name"), (2, "B", "나래", "name"), (5, "A", "가람", "name"), (7, "B", "나래", "name")])
    assert d.co_paragraphs(["A", "B"], 10, window=0) == []
    assert d.co_paragraphs(["A", "B"], 10, window=1) == [1, 2]
    assert d.co_paragraphs(["A", "B"], 10, window=2) == [1, 2, 5, 7]
    assert d.co_paragraphs(["A", "B"], 6, window=2) == [1, 2]  # cutoff 뒤의 등장으로 짝을 맞추지 않는다
    assert d.first_seq(["A", "B"], 10) == 1
    assert d.first_seq(["B"], 10) == 2


def test_co_paragraphs_do_not_cross_chapters_once_bound():
    corpus = parse_novel("# 1권\n## 1장\n가람이 왔다.\n\n바람이 분다.\n\n## 2장\n나래가 왔다.", "s")
    d = small([(1, "A", "가람", "name"), (3, "B", "나래", "name")])
    assert d.co_paragraphs(["A", "B"], 3, window=2) == [1, 3]
    d.bind(corpus)
    assert d.co_paragraphs(["A", "B"], 3, window=2) == []


def test_co_paragraphs_in_the_sample(chars):
    assert chars.co_paragraphs([LIAN, SERA], 17, window=0) == [4, 5, 13]
    assert chars.co_paragraphs([LIAN, SERA], 17) == [4, 5, 12, 13]
    # 공개 후 회색 기사와 카이든은 한 사람이므로 공동 등장이 아니라 그 사람의 등장 문단이다.
    assert chars.co_paragraphs([GREY_KNIGHT, KAIDEN], 30) == chars.paragraphs_of([KAIDEN], 30)
    assert chars.first_seq([LIAN, GREY_KNIGHT], 17, window=0) == 9


# -------------------------------------------------------------- 이름 인식


def test_recognize_uses_only_names_known_at_the_cutoff(chars):
    assert chars.recognize("에일라는 누구야?", 17) == []
    assert chars.recognize("에일라는 누구야?", 18) == [AYLA]
    assert chars.recognize("카이든과 회색 기사", 17) == [GREY_KNIGHT]
    assert chars.recognize("카이든과 회색 기사", 30) == [KAIDEN]  # 같은 사람은 한 번만


def test_recognize_prefers_the_longest_name_and_keeps_question_order(chars):
    assert chars.recognize("하벨 영감은 어때?", 17) == [HAVEL]
    assert chars.recognize("세라랑 리안이 만난 곳", 17) == [SERA, LIAN]
    assert chars.recognize("모르간 영주가 배신해?", 17) == [MORGAN]


def test_recognize_requires_a_word_boundary_and_a_particle():
    d = small(
        [(1, "A", "형식", "name"), (1, "A", "이형식", "name"), (2, "B", "영채", "name")],
        [Character("A", "named", "이형식"), Character("B", "named", "영채")],
    )
    assert d.recognize("형식이랑 영채는 무슨 사이야?", 5) == ["A", "B"]
    assert d.recognize("이형식의 친구는?", 5) == ["A"]
    assert d.recognize("영채였어?", 5) == ["B"]
    assert d.recognize("형식적인 질문이야", 5) == []  # "형식" 뒤에 조사가 아닌 글자
    assert d.recognize("세라믹 그릇", 5) == []
    assert d.recognize("월향영채", 5) == []  # 낱말 중간에서 시작


def test_name_that_is_also_a_common_word_is_a_known_limitation():
    # 『무정』의 "우선"(인물)과 부사 "우선"은 글자만으로 구별할 수 없다. 단계 4(names.py)에서 다룰 대상.
    d = small([(1, "A", "우선", "name")], [Character("A", "named", "신우선")])
    assert d.recognize("우선 줄거리부터 알려줘", 5) == ["A"]


# ---------------------------------------------------------------- 검증


def test_malformed_dictionary_is_rejected():
    with pytest.raises(ValueError):
        small([(1, "Z", "가람", "name")])  # 없는 인물
    with pytest.raises(ValueError):
        small([(1, "A", "가람", "omitted")])  # omitted에 표기
    with pytest.raises(ValueError):
        small([(1, "A", None, "name")])  # 표기 없는 name
    with pytest.raises(ValueError):
        small([(1, "A", "가람", "subject")])  # 알 수 없는 type
    with pytest.raises(ValueError):
        CharacterDict([Character("A", "named", "가"), Character("A", "named", "나")], [])


def test_fingerprint_changes_with_content():
    a = small([(1, "A", "가람", "name")])
    b = small([(1, "A", "가람", "name"), (2, "B", "나래", "name")])
    assert a.fingerprint() != b.fingerprint()
    assert a.fingerprint() == small([(1, "A", "가람", "name")]).fingerprint()


def test_empty_dictionary_answers_nothing():
    d = CharacterDict.empty()
    assert not d and len(d) == 0
    assert d.recognize("리안은?", 30) == [] and d.future_terms(30) == set()
    assert d.paragraphs_of(["C001"], 30) == [] and d.character_options(30) == []
