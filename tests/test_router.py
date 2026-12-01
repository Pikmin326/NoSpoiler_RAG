"""단계 4: 질문 유형 판별 (names.py, intents.py, router.py). 실제 API 호출 없음(FakeEmbedder)."""

import json

import pytest

from spoiler_rag import config
from spoiler_rag.characters import Character, CharacterDict, Mention
from spoiler_rag.embeddings import FakeEmbedder
from spoiler_rag.index import DenseSource
from spoiler_rag.intents import (
    EmbeddingIntentClassifier,
    IntentIndex,
    KeywordIntentClassifier,
    build_intent_classifier,
    load_examples,
    parse_examples,
    people_group,
    to_placeholders,
    vote,
)
from spoiler_rag.names import NameResolver, jamo_distance
from spoiler_rag.answer import load_sources
from spoiler_rag.router import QueryRouter, QueryType, decide

LIAN, HABEL, SERA, GRAY, KAIDEN, AYLA = "C001", "C002", "C003", "C005", "C006", "C008"


@pytest.fixture(scope="module")
def sample():
    corpus, _, characters = load_sources(config.SAMPLE_NOVEL_PATH, config.SAMPLE_CHARACTERS_PATH)
    return corpus, characters, NameResolver(characters, corpus)


def end_of(corpus, book, chapter):
    return corpus.chapter(book, chapter).sequence_end


# ------------------------------------------------------------- 결정 순서표


@pytest.mark.parametrize(
    "people, intent, unknown, expected",
    [
        (0, "general", True, QueryType.UNKNOWN_NAME),
        (0, "first", True, QueryType.UNKNOWN_NAME),  # 1번이 먼저
        (1, "first", False, QueryType.FIRST),
        (2, "first", False, QueryType.FIRST),  # 2번(first)이 3번(≥2명)보다 먼저
        (2, "activity", False, QueryType.RELATION),
        (3, "general", False, QueryType.RELATION),
        (1, "activity", False, QueryType.CHAR_ACTIVITY),
        (1, "general", False, QueryType.CHAR_DETAIL),
        (1, "summary", False, QueryType.CHAR_ACTIVITY),  # "영채 이야기 요약해 줘" (§5.2 4번, 2026-12-01)
        (2, "summary", False, QueryType.RELATION),
        (0, "summary", False, QueryType.SUMMARY),
        (0, "activity", False, QueryType.SUMMARY),  # "지금까지 일어난 일 순서대로" (§5.2 6번)
        (0, "first", False, QueryType.FACT),  # 인물 없는 "처음"
        (0, "general", False, QueryType.FACT),
        (1, "general", True, QueryType.CHAR_DETAIL),  # 인물이 있으면 모르는 이름은 보지 않는다
    ],
)
def test_decision_table(people, intent, unknown, expected):
    assert decide(people, intent, unknown) is expected


# ----------------------------------------------------------------- 자리표시


def test_placeholder_single_person_and_its_other_names(sample):
    corpus, characters, _ = sample
    cutoff = end_of(corpus, 1, 4)
    spans = characters.recognize_spans("하벨 영감은 하벨이랑 같은 사람이야?", cutoff)
    assert to_placeholders("하벨 영감은 하벨이랑 같은 사람이야?", spans) == "{인물}은 {인물}이랑 같은 사람이야?"


def test_placeholder_two_people_are_numbered_in_question_order(sample):
    corpus, characters, _ = sample
    q = "세라랑 리안은 처음 어디서 만났어?"
    spans = characters.recognize_spans(q, end_of(corpus, 1, 4))
    assert to_placeholders(q, spans) == "{인물1}랑 {인물2}은 처음 어디서 만났어?"


@pytest.mark.parametrize(
    "question, expected",
    [
        ("세라가 누구였더라?", "{인물}가 누구였더라?"),
        ("리안이가 누구였더라?", "{인물}이가 누구였더라?"),  # 받침 뒤 옛 말투 "이가"
        ("리안이랑 하벨은 처음 언제 봤어?", "{인물1}이랑 {인물2}은 처음 언제 봤어?"),
        ("하벨의 행적", "{인물}의 행적"),
        ("리안에게 무슨 일이 있었어?", "{인물}에게 무슨 일이 있었어?"),
        ("세라였나, 그 사람 누구야?", "{인물}였나, 그 사람 누구야?"),
    ],
)
def test_placeholder_keeps_the_particles(sample, question, expected):
    corpus, characters, _ = sample
    spans = characters.recognize_spans(question, end_of(corpus, 1, 4))
    assert to_placeholders(question, spans) == expected


def test_placeholder_without_names_keeps_question():
    assert to_placeholders("지금까지 줄거리 알려 줘", []) == "지금까지 줄거리 알려 줘"


def test_revealed_aliases_become_one_placeholder(sample):
    corpus, characters, _ = sample
    q = "회색 기사와 카이든은 처음 언제 만났어?"
    before, after = end_of(corpus, 1, 4), end_of(corpus, 2, 4)
    # 공개 전: 카이든은 아직 모르는 이름이라 회색 기사만 인식된다.
    assert to_placeholders(q, characters.recognize_spans(q, before)) == "{인물}와 카이든은 처음 언제 만났어?"
    # 공개 후: 같은 사람이므로 자리표시 하나 (두 명 질문이 되지 않는다).
    assert to_placeholders(q, characters.recognize_spans(q, after)) == "{인물}와 {인물}은 처음 언제 만났어?"


# -------------------------------------------------------------- 이름 인식


def test_recognition_only_uses_names_known_at_cutoff(sample):
    corpus, _, names = sample
    early, late = end_of(corpus, 1, 4), end_of(corpus, 2, 1)
    assert names.analyze("에일라는 누구야?", early).character_ids == []
    assert names.analyze("에일라는 누구야?", late).character_ids == [AYLA]


def test_generic_titles_and_one_letter_forms_are_not_recognized():
    d = CharacterDict(
        [Character("C1", "named", "배명식"), Character("C2", "named", "병욱"), Character("C3", "unnamed", "조모")],
        [
            Mention(1, "C1", "배", "name"),
            Mention(1, "C1", "배학감", "name"),
            Mention(2, "C2", "언니", "name"),
            Mention(2, "C2", "병욱", "name"),
            Mention(3, "C3", "할머니", "name"),
        ],
    )
    assert d.recognize("배가 고파서 언니랑 할머니한테 갔어", 10) == []
    assert d.recognize("배학감이랑 병욱 언니는 무슨 사이야?", 10) == ["C1", "C2"]
    assert "언니" in d.names_known(10)  # 사전 자체(등장 문단·future_terms)에는 남는다


# ------------------------------------------------------------ 모르는 이름


def test_jamo_distance():
    assert jamo_distance("영자", "영채") == 2
    assert jamo_distance("형석", "형식") == 1
    assert jamo_distance("리안", "리안") == 0


def test_unknown_name_suggests_a_known_name(sample):
    corpus, _, names = sample
    a = names.analyze("리앤은 지금 어디 있어?", end_of(corpus, 1, 4))
    assert a.character_ids == []
    assert (a.unknown.word, a.unknown.suggestion, a.unknown.char_id) == ("리앤", "리안", LIAN)


def test_unknown_name_suggestions_come_only_from_names_known_at_cutoff(sample):
    corpus, _, names = sample
    # "에일러"는 에일라와 자모 하나 차이지만, 에일라가 나오기 전에는 제안하지 않는다.
    assert names.analyze("에일러는 누구야?", end_of(corpus, 1, 4)).unknown is None
    after = names.analyze("에일러는 누구야?", end_of(corpus, 2, 1)).unknown
    assert after is not None and after.suggestion == "에일라"


def test_words_from_the_text_and_dissimilar_words_are_not_unknown_names(sample):
    corpus, _, names = sample
    cutoff = end_of(corpus, 2, 4)
    assert names.analyze("지금까지 줄거리 요약해 줘", cutoff).unknown is None
    assert names.analyze("성문 앞에서 무슨 일이 있었어?", cutoff).unknown is None


def test_future_name_and_nonexistent_name_get_the_same_route(sample):
    corpus, characters, names = sample
    router = QueryRouter(names, KeywordIntentClassifier())
    cutoff = end_of(corpus, 1, 4)  # 에일라(2권 1장)·카이든(2권 3장) 등장 전
    future, fake = router.route("에일라는 누구야?", cutoff), router.route("오르텐은 누구야?", cutoff)
    assert future.qtype is fake.qtype is QueryType.FACT
    assert future.character_ids == fake.character_ids == []
    assert future.unknown is None and fake.unknown is None


def test_analysis_depends_only_on_data_up_to_cutoff(sample):
    """사전을 cutoff까지 잘라 만든 결과와 같아야 한다(미래 정보가 판정에 끼지 않는다)."""
    corpus, characters, names = sample
    data = json.loads(config.SAMPLE_CHARACTERS_PATH.read_text(encoding="utf-8"))
    questions = ["에일라는 누구야?", "에일러는 누구야?", "카이든은 처음 어디 나와?", "리앤은 어디 있어?", "회색 기사는 누구야?"]
    for chapter in corpus.chapters:
        cutoff = chapter.sequence_end
        cut = dict(data)
        cut["mentions"] = [m for m in data["mentions"] if m["seq"] <= cutoff]
        cut["identity_links"] = [x for x in data["identity_links"] if x["seq"] <= cutoff]
        truncated = CharacterDict.from_dict(cut)
        truncated.bind(corpus)
        other = NameResolver(truncated, corpus)
        for q in questions:
            a, b = names.analyze(q, cutoff), other.analyze(q, cutoff)
            assert (a.character_ids, a.unknown) == (b.character_ids, b.unknown), (q, cutoff)


# ------------------------------------------------------------- 의도 예시


def test_intent_example_file_is_valid():
    examples = load_examples(config.INTENT_EXAMPLES_PATH)
    by_intent = {i: [e for e in examples if e.intent == i] for i in ("first", "activity", "summary", "general")}
    assert all(25 <= len(v) <= 35 for v in by_intent.values()), {k: len(v) for k, v in by_intent.items()}


def test_intent_examples_do_not_copy_evaluation_questions():
    import re
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_mujeong.py"
    text = script.read_text(encoding="utf-8").replace(" ", "")
    # 평가 질문의 인물 이름 자리를 아무 낱말로 보고, 예시의 나머지 부분이 평가 질문과 통째로 같으면 실패.
    for ex in load_examples(config.INTENT_EXAMPLES_PATH):
        pattern = re.escape(ex.text.replace(" ", ""))
        pattern = re.sub(r"\\\{인물\d*\\\}", "[가-힣]+", pattern)
        assert not re.search(f'"{pattern}"', text), ex.text


@pytest.mark.parametrize(
    "data, message",
    [
        ({}, "intents"),
        ({"intents": {"later": ["x"]}}, "알 수 없는 의도"),
        ({"intents": {"first": ["{이름}은 처음 언제 나와?"]}}, "자리표시"),
        ({"intents": {"first": ["a", "a"]}}, "중복"),
        ({"intents": {"first": ["  "]}}, "빈 예시"),
    ],
)
def test_invalid_examples_are_rejected(data, message):
    with pytest.raises(ValueError, match=message):
        parse_examples(data)


# ----------------------------------------------------------- 임베딩 분류

TINY = {
    "intents": {
        "first": ["{인물}가 처음 나온 곳", "{인물1}와 {인물2}가 처음 만난 장면"],
        "activity": ["{인물}의 지금까지 행적 정리", "{인물}가 그동안 한 일"],
        "summary": ["지금까지 줄거리 요약", "앞 내용 줄거리"],
        "general": ["{인물}는 어떤 성격", "그 집 주인 이름"],
    }
}


@pytest.fixture()
def tiny(tmp_path):
    path = tmp_path / "examples.json"
    path.write_text(json.dumps(TINY, ensure_ascii=False), encoding="utf-8")
    return path


def test_embedding_classifier_votes_for_the_nearest_examples(tiny):
    embedder = FakeEmbedder()
    clf = build_intent_classifier(DenseSource(embedder, None, embed_missing=True), tiny)
    assert isinstance(clf, EmbeddingIntentClassifier)
    clf.k, clf.min_sim = 3, 0.1
    assert clf.classify("{인물}가 처음 나온 곳이 어디야").intent == "first"
    assert clf.classify("지금까지 줄거리 요약해 줘").intent == "summary"
    result = clf.classify("{인물}의 지금까지 행적 정리해 줘")
    assert result.intent == "activity" and result.method == "embedding"
    assert result.neighbors[0][0] == "activity" and result.top_sim == result.neighbors[0][2]


def test_below_min_similarity_is_general(tiny):
    clf = build_intent_classifier(DenseSource(FakeEmbedder(), None, embed_missing=True), tiny)
    clf.min_sim = 0.999
    result = clf.classify("{인물}가 처음 나온 곳이 어디야")
    assert result.intent == "general" and result.top_sim < 0.999


def test_vote_is_similarity_weighted():
    neighbors = [("first", "a", 0.9), ("activity", "b", 0.5), ("activity", "c", 0.5)]
    assert vote(neighbors, 0.4, power=1) == ("activity", {"first": 0.9, "activity": 1.0})
    assert vote(neighbors, 0.95, power=1)[0] == "general"
    assert vote([], 0.4)[0] == "general"


def test_one_close_example_beats_several_middling_ones_with_the_default_power():
    # 2026-12-01 leave-one-out: "{인물}의 직업이 뭐였지?"(0.906 general)가 activity 4개(0.6대)에 지던 경우
    neighbors = [("general", "a", 0.906)] + [("activity", str(i), 0.68 - i * 0.01) for i in range(4)]
    assert vote(neighbors, 0.4, power=1)[0] == "activity"
    assert vote(neighbors, 0.4)[0] == "general"  # 기본값 INTENT_VOTE_POWER=8


def test_only_examples_with_the_same_number_of_people_are_compared(tiny):
    clf = build_intent_classifier(DenseSource(FakeEmbedder(), None, embed_missing=True), tiny)
    clf.min_sim = 0.0
    none = clf.classify("그 집 주인 이름이 뭐였지")  # 인물 0명: 자리표시 있는 예시는 후보가 아니다
    assert none.neighbors and all("{인물" not in text for _, text, _ in none.neighbors)
    one = clf.classify("{인물}가 처음 나온 곳")
    assert all(people_group(text) == 1 for _, text, _ in one.neighbors)
    two = clf.classify("{인물1}와 {인물2}가 처음 만난 장면")
    assert [text for _, text, _ in two.neighbors] == ["{인물1}와 {인물2}가 처음 만난 장면"]


def test_people_group():
    assert [people_group(t) for t in ("줄거리", "{인물}와 {인물}", "{인물1}와 {인물2}", "{인물1}{인물2}{인물3}")] == [0, 1, 2, 2]


def test_metadata_is_filled_without_reembedding(tmp_path, tiny):
    embedder = FakeEmbedder()
    examples = load_examples(tiny)
    index = IntentIndex(tmp_path / "chroma", embedder.model)
    # 인물 수 필드가 생기기 전 형식(의도만)으로 넣어 둔다.
    index._collection.add(
        ids=[e.id for e in examples],
        embeddings=[v.tolist() for v in embedder.embed_texts([e.text for e in examples])],
        documents=[e.text for e in examples],
        metadatas=[{"intent": e.intent} for e in examples],
    )
    calls = len(embedder.calls)
    assert len(index.outdated_metadata(examples)) == len(examples)
    assert index.sync(examples, embedder) == 0
    assert len(embedder.calls) == calls and index.outdated_metadata(examples) == []


def test_query_embeddings_are_cached(tiny):
    embedder = FakeEmbedder()
    clf = build_intent_classifier(DenseSource(embedder, None, embed_missing=True), tiny)
    before = len(embedder.calls)
    clf.classify("{인물}는 어떤 성격이야")
    clf.classify("{인물}는 어떤 성격이야")
    assert len(embedder.calls) == before + 1


def test_intent_index_embeds_only_changed_examples(tmp_path, tiny):
    embedder = FakeEmbedder()
    examples = load_examples(tiny)
    index = IntentIndex(tmp_path / "chroma", embedder.model)
    assert index.sync(examples, embedder) == len(examples)
    assert index.sync(examples, embedder) == 0
    changed = examples[:-1] + [type(examples[-1])("general", "그 집 하인 이름")]
    assert index.sync(changed, embedder) == 1
    assert index.count() == len(examples)
    # 다시 열어도(새 프로세스) 그대로 있다.
    assert IntentIndex(tmp_path / "chroma", embedder.model).missing(changed) == []


def test_classifier_falls_back_to_keywords_without_embeddings(tmp_path, tiny):
    clf = build_intent_classifier(DenseSource(None, reason="OPENAI_API_KEY가 설정되어 있지 않습니다."), tiny)
    assert isinstance(clf, KeywordIntentClassifier) and "OPENAI_API_KEY" in clf.note
    # 앱 기본값(embed_missing=False)은 예시 임베딩이 없으면 만들지 않는다(비용 실행은 prepare --embed).
    missing = build_intent_classifier(DenseSource(FakeEmbedder(), tmp_path / "none", embed_missing=False), tiny)
    assert isinstance(missing, KeywordIntentClassifier) and "prepare --embed" in missing.note
    assert not (tmp_path / "none").exists()


def test_query_embedding_failure_falls_back_to_keywords(tiny):
    clf = build_intent_classifier(DenseSource(FakeEmbedder(), None, embed_missing=True), tiny)

    def broken(_text):
        raise ConnectionError("offline")

    clf.embed = broken
    result = clf.classify("{인물}가 처음 나온 곳이 어디야")
    assert result.method == "keyword" and result.intent == "first" and "ConnectionError" in result.note


@pytest.mark.parametrize(
    "text, intent",
    [
        ("지금까지 줄거리 요약해 줘", "summary"),
        ("처음부터 여기까지 무슨 일이 있었는지 요약해 줘", "summary"),
        ("{인물}는 처음 어디서 나왔어?", "first"),
        ("{인물1}랑 {인물2}가 처음 만난 건 언제야?", "first"),
        ("{인물}가 지금까지 한 일 정리해 줘", "activity"),
        ("{인물} 줄거리 요약해 줘", "activity"),
        ("{인물}는 어떤 사람이야?", "general"),
        ("{인물}가 누구였더라?", "activity"),  # "누구였더라"는 인물 행적 (§5.2)
        ("{인물}에 대해 알려 줘", "activity"),
        ("기차 안에서 무슨 일이 있었어?", "summary"),  # 키워드 규칙의 한계 (임베딩 분류로 해결할 대상)
    ],
)
def test_keyword_fallback(text, intent):
    assert KeywordIntentClassifier().classify(text).intent == intent


# ------------------------------------------------------------- 라우터 전체


@pytest.mark.parametrize(
    "question, chapter, qtype, ids",
    [
        ("리안은 지금까지 어떤 일을 겪었어?", (1, 4), QueryType.CHAR_ACTIVITY, [LIAN]),
        ("하벨은 어떤 사람이야?", (1, 4), QueryType.CHAR_DETAIL, [HABEL]),
        ("리안과 세라는 어떤 사이야?", (1, 4), QueryType.RELATION, [LIAN, SERA]),
        ("세라는 리안을 처음 언제 만났어?", (1, 4), QueryType.FIRST, [SERA, LIAN]),
        ("지금까지 줄거리 요약해 줘", (1, 4), QueryType.SUMMARY, []),
        ("리앤은 어디 있어?", (1, 4), QueryType.UNKNOWN_NAME, []),
        ("성문은 누가 지켰어?", (1, 4), QueryType.FACT, []),
        ("회색 기사는 누구야?", (2, 4), QueryType.CHAR_DETAIL, [KAIDEN]),  # 공개 후: 대표 ID
    ],
)
def test_router_with_keyword_intents(sample, question, chapter, qtype, ids):
    corpus, _, names = sample
    route = QueryRouter(names, KeywordIntentClassifier()).route(question, end_of(corpus, *chapter))
    assert route.qtype is qtype
    assert route.character_ids == ids


def test_router_uses_placeholder_text_for_intent(sample, tiny):
    corpus, _, names = sample
    clf = build_intent_classifier(DenseSource(FakeEmbedder(), None, embed_missing=True), tiny)
    clf.min_sim = 0.0
    route = QueryRouter(names, clf).route("리안이 처음 나온 곳이 어디야", end_of(corpus, 1, 4))
    assert route.intent_text == "{인물}이 처음 나온 곳이 어디야"
    assert route.intent.intent == "first" and route.qtype is QueryType.FIRST


# -------------------------------------------------------------- 『무정』 사전


MUJEONG_DICT = config.DATA_DIR / "derived" / "mujeong" / "characters.json"
MUJEONG_NOVEL = config.DATA_DIR / "novels" / "mujeong"


@pytest.fixture(scope="module")
def mujeong():
    if not (MUJEONG_DICT.exists() and MUJEONG_NOVEL.exists()):
        pytest.skip("『무정』 원문·사전이 없음")
    corpus, _, characters = load_sources(MUJEONG_NOVEL, MUJEONG_DICT)
    return corpus, characters, NameResolver(characters, corpus)


@pytest.mark.parametrize(
    "question, chapter, names",
    [
        ("형식이 영어 가르치러 간 집 딸 이름이 뭐였지?", 10, ["이형식"]),
        ("형식의 학생들은 왜 화가 났어?", 60, ["이형식"]),
        ("신우선은 어떤 사람이야?", 60, ["신우선"]),
        ("할머니가 누구야?", 60, []),  # 일반 호칭
        ("선생님은 어디 갔어?", 60, []),
        ("배가 고파서 뭘 먹었어?", 60, []),  # 배명식의 한 글자 표기 "배"
        ("영채가 평양 간다고 할 때 노파한테 뭐라고 했지?", 60, ["영채"]),  # 노파는 호칭
        ("병욱은 누구야?", 60, []),  # 아직 안 나온 이름
        ("형식적인 인사만 했어?", 60, []),  # "형식" + 다른 낱말
        # 알려진 한계: 부사 "우선"은 신우선으로 인식된다(사전 표기 기준 인식).
        ("우선 형식이 뭐 했는지 알려 줘", 60, ["신우선", "이형식"]),
    ],
)
def test_mujeong_common_word_names(mujeong, question, chapter, names):
    corpus, characters, resolver = mujeong
    cutoff = corpus.chapters[chapter - 1].sequence_end
    ids = resolver.analyze(question, cutoff).character_ids
    assert [characters.display_name(i, cutoff) for i in ids] == names


@pytest.mark.parametrize(
    "question, expected",
    [
        ("영채가 누구였더라?", "{인물}가 누구였더라?"),
        ("선형이가 어떤 사람이었지?", "{인물}이가 어떤 사람이었지?"),  # 『무정』의 옛 표기
        ("형식이는 그동안 뭘 했어?", "{인물}이는 그동안 뭘 했어?"),
        ("우선이랑 형식이가 처음 만난 데", "{인물1}이랑 {인물2}이가 처음 만난 데"),
    ],
)
def test_mujeong_placeholder_keeps_the_particles(mujeong, question, expected):
    corpus, characters, _ = mujeong
    cutoff = corpus.chapters[59].sequence_end
    assert to_placeholders(question, characters.recognize_spans(question, cutoff)) == expected


def test_mujeong_unknown_name_suggestion(mujeong):
    corpus, _, resolver = mujeong
    cutoff = corpus.chapters[59].sequence_end
    unknown = resolver.analyze("영자는 지금 어디 있어?", cutoff).unknown
    assert (unknown.word, unknown.suggestion) == ("영자", "영채")


@pytest.mark.parametrize(
    "question, chapter",
    [
        ("여기까지 이야기 정리 좀 해 줘", 60),  # 조사 없는 '정리'가 '장로'와 자모 거리 2 (2026-12-01 수정 전 오판)
        ("지금까지 내용 짧게", 10),  # '내용' → '부용'
        ("영자 어디 있어?", 60),  # 조사 없는 이름은 후보로 보지 않는다(알려진 한계)
    ],
)
def test_mujeong_words_without_particle_are_not_unknown_names(mujeong, question, chapter):
    corpus, _, resolver = mujeong
    assert resolver.analyze(question, corpus.chapters[chapter - 1].sequence_end).unknown is None
