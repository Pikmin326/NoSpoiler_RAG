"""인물 사전 장 순서 추출 테스트 (CLAUDE.md §5.1, §7 단계 3).

실제 API 대신 `tests/fixtures/sample_characters/`의 장별 가짜 응답을 돌려주는 `FakeCharacterExtractor`를 쓴다.
가짜 응답은 손으로 만든 정답 사전(`data/sample_characters.json`)에서 만들었으므로, 규칙대로 반영하면 정답 사전과
같은 사전(같은 이름 공개 시점, 같은 정체 공개 시점)이 나와야 한다.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from spoiler_rag import extraction
from spoiler_rag.characters import CharacterDict
from spoiler_rag.config import SAMPLE_CHARACTERS_PATH, SAMPLE_NOVEL_PATH
from spoiler_rag.corpus import load_novel, parse_novel
from spoiler_rag.extraction import (
    EXTRACTION_SCHEMA,
    CharacterExtractionBuilder,
    ClaudeCharacterExtractor,
    estimate_extraction,
    extract_characters,
)

FIXTURES = Path(__file__).parent / "fixtures" / "sample_characters"
# 정체 공개("이 본문에 'a'와(과) 'b'가 …")와 same_as("이 장의 'a'이(가) 위 기존 인물 'b'와(과) …") 질문 모두에서 두 이름을 꺼낸다.
_QUESTION = re.compile(r"<question>[^']*'(.+?)'[^']*'(.+?)'")


def load_fixture(label: str) -> dict:
    book, chapter = re.match(r"(\d+)권 (\d+)장", label).groups()
    return json.loads((FIXTURES / f"b{book}_c{chapter}.json").read_text(encoding="utf-8"))


class FakeCharacterExtractor:
    """장 label에 맞는 fixture 응답을 돌려준다. `edit`으로 특정 장의 응답을 바꿔 규칙 위반을 만들 수 있다."""

    model = "fake"

    def __init__(self, edit: dict | None = None, confirm: dict | None = None, fail_at: str | None = None):
        self.edit = edit or {}
        self.confirm_answers = confirm or {}  # frozenset({이름a, 이름b}) → {"explicit", "quote"}
        self.fail_at = fail_at
        self.calls: list[tuple[str, str]] = []
        self.confirms: list[tuple[str, str, str]] = []
        self.input_tokens = 0
        self.output_tokens = 0

    def extract(self, label: str, prompt: str) -> dict:
        self.calls.append((label, prompt))
        if label == self.fail_at:
            raise ConnectionError("네트워크 오류 (가짜)")
        response = copy.deepcopy(load_fixture(label)["response"])
        if label in self.edit:
            response = self.edit[label](response) or response
        return response

    def confirm(self, label: str, prompt: str) -> dict:
        a, b = _QUESTION.search(prompt).groups()
        self.confirms.append((label, a, b))
        key = frozenset({a, b})
        if key in self.confirm_answers:
            return self.confirm_answers[key]
        for entry in load_fixture(label)["confirm"]:
            if frozenset(entry["names"]) == key:
                return {"explicit": entry["explicit"], "quote": entry["quote"]}
        return {"explicit": False, "quote": ""}


def load_sample():
    return load_novel(SAMPLE_NOVEL_PATH, "sample_novel", "sample_novel")


def reference(corpus) -> CharacterDict:
    cd = CharacterDict.load(SAMPLE_CHARACTERS_PATH)
    cd.bind(corpus)
    return cd


def run(edit=None, confirm=None, corpus=None, ref=None, **kw):
    corpus = corpus or load_sample()
    fake = FakeCharacterExtractor(edit, confirm, kw.pop("fail_at", None))
    builder = CharacterExtractionBuilder(corpus, fake, reference=ref)
    report = builder.run(**kw)
    return corpus, fake, builder, report


def reasons(builder) -> list[str]:
    return [r["reason"] for r in builder.rejected]


@pytest.fixture(scope="module")
def full():
    return run()


# ----------------------------------------------------------- 장 순서와 입력 범위


def test_chapters_are_extracted_one_call_each_in_order(full):
    corpus, fake, _, report = full
    assert [label for label, _ in fake.calls] == [ch.label for ch in corpus.chapters]
    assert report.processed == len(corpus.chapters) and not report.error


def test_prompt_for_chapter_k_contains_no_later_text_or_names(full):
    corpus, fake, _, _ = full
    ref = reference(corpus)
    for (label, prompt), chapter in zip(fake.calls, corpus.chapters):
        for p in corpus.paragraphs:
            inside = chapter.sequence_start <= p.sequence <= chapter.sequence_end
            assert (p.text in prompt) == inside, (label, p.sequence)
        # 이 장을 다 읽은 시점에도 아직 모르는 이름(정답 사전 기준)은 프롬프트 어디에도 없다.
        for term in ref.future_terms(chapter.sequence_end):
            assert term not in prompt, (label, term)
    # 첫 장을 읽을 때 사전은 비어 있다.
    assert "(아직 없음)" in fake.calls[0][1]


def test_known_characters_lines_use_the_documented_format(full):
    _, fake, _, _ = full
    second = fake.calls[1][1]
    known = second.split("<known_characters>\n")[1].split("\n</known_characters>")[0].splitlines()
    assert known[0].startswith("C001 | 하벨; 하벨 영감 | ")
    assert any(line.startswith("C004 | (이름 없음) 하벨의 아들 | ") for line in known)
    # 공개 뒤에는 같은 인물임을 알려 준다.
    last = fake.calls[-1][1]
    assert "C005 | 회색 기사" in last and "같은 인물: C004, C008" in last


def test_local_paragraph_numbers_become_global_seq(full):
    corpus, _, builder, _ = full
    for m in builder.mentions:
        text = next(p.text for p in corpus.paragraphs if p.sequence == m["seq"])
        assert m["form"] is None or m["form"] in text, m


# ----------------------------------------------------- 정답 사전과의 비교


def by_label(cd: CharacterDict, cutoff: int) -> dict:
    """ID와 무관하게 비교할 수 있도록 인물 label로 바꾼 조회 결과."""
    label = cd.name
    return {
        "names": {form: sorted(label(c) for c in ids) for form, ids in cd.names_known(cutoff).items()},
        "clusters": sorted(sorted(label(x) for x in cd.cluster(c, cutoff)) for c in cd.characters),
        "display": {label(c): cd.display_name(c, cutoff) for c in cd.characters},
        "paragraphs": {label(c): cd.paragraphs_of([c], cutoff, types=("name", "pronoun", "description", "omitted")) for c in cd.characters},
        "future": sorted(cd.future_terms(cutoff)),
        "notes": sorted((label(n.char), n.seq, n.text) for n in cd.chapter_notes if n.seq <= cutoff),
        "summaries": [(s.seq, s.text) for s in cd.chapter_summaries(cutoff)],
    }


def test_fake_extraction_reproduces_the_hand_written_dictionary(full, tmp_path):
    corpus, _, builder, report = full
    path = tmp_path / "characters.json"
    builder.save(path)
    auto = CharacterDict.load(path)  # 저장 형식은 CharacterDict가 그대로 읽는다.
    auto.bind(corpus)
    ref = reference(corpus)
    for chapter in corpus.chapters:
        assert by_label(auto, chapter.sequence_end) == by_label(ref, chapter.sequence_end), chapter.label
    links = sorted((auto.name(x.a), auto.name(x.b), x.seq, x.evidence) for x in auto.identity_links)
    assert links == sorted((ref.name(x.a), ref.name(x.b), x.seq, x.evidence) for x in ref.identity_links)
    assert report.links == 2 and report.rejected == 0 and report.warnings == 0
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["extraction"]["prompt_version"] == extraction.PROMPT_VERSION and saved["extraction"]["complete"] is True
    assert saved["version"] == 2


def test_reveal_is_linked_only_from_the_reveal_paragraph(full):
    corpus, _, builder, _ = full
    cd = builder.character_dict()
    grey, son, kaiden = "C005", "C004", "C008"
    assert cd.name(grey) == "회색 기사" and cd.name(kaiden) == "카이든"
    assert cd.cluster(grey, 23) == {grey}  # 2권 2장까지: 별개
    assert cd.cluster(grey, 26) == {grey, son, kaiden}  # 2권 3장 끝: 하나
    assert {link.seq for link in cd.identity_links} == {25}


# ------------------------------------------------------------- 검증 규칙별 거부


def edit_mentions(label, fn):
    def apply(response):
        fn(response)
        return response

    return {label: apply}


def test_unknown_character_id_is_rejected():
    _, _, builder, _ = run(edit_mentions("1권 2장", lambda r: r["paragraphs"][0]["mentions"].append(
        {"who": "C099", "form": "하벨", "type": "name"})))
    assert "존재하지 않는 인물 ID" in reasons(builder)
    assert all(m["char"] != "C099" for m in builder.mentions)


def test_paragraph_number_outside_chapter_is_rejected():
    _, _, builder, _ = run(edit_mentions("1권 2장", lambda r: r["paragraphs"].append(
        {"p": 9, "mentions": [{"who": "C002", "form": "리안", "type": "name"}]})))
    assert any(r.startswith("문단 번호가 1..4 밖") for r in reasons(builder))


def test_form_must_appear_in_that_paragraph():
    # 1권 1장 [1]에는 "세라"가 없다(세라는 [4]에 처음 나온다).
    def bad(r):
        r["paragraphs"][0]["mentions"].append({"who": "N3", "form": "세라", "type": "name"})

    _, _, builder, _ = run(edit_mentions("1권 1장", bad))
    assert "표기가 그 문단 본문에 없음" in reasons(builder)
    cd = builder.character_dict()
    assert cd.names_known(1) == {"하벨": {"C001"}}


def test_new_named_character_must_be_named_in_the_chapter_text():
    def bad(r):
        r["new_characters"].append({"key": "N9", "kind": "named", "name": "카이든", "note": ""})
        r["paragraphs"][0]["mentions"].append({"who": "N9", "form": "그", "type": "pronoun"})

    _, _, builder, _ = run(edit_mentions("1권 2장", bad), until=2)
    assert "본문에 없는 이름" in reasons(builder)
    assert "카이든" not in {c["label"] for c in builder.characters}


def test_new_character_without_any_paragraph_is_dropped():
    def bad(r):
        r["new_characters"].append({"key": "N9", "kind": "unnamed", "name": "구조된 선원", "note": ""})

    _, _, builder, _ = run(edit_mentions("1권 2장", bad), until=2)
    assert "새 인물의 등장 문단이 없음" in reasons(builder)


def test_using_another_characters_name_needs_confirmation():
    # 1권 3장 [3]의 "회색 기사"를 하벨의 아들(C004)의 이름으로 보고하면 = 공개 전 정체 연결. 확인이 거절한다.
    def bad(r):
        r["paragraphs"][2]["mentions"].append({"who": "C004", "form": "회색 기사", "type": "name"})

    _, fake, builder, _ = run(edit_mentions("1권 3장", bad), until=3)
    assert ("1권 3장", "회색 기사", "하벨의 아들") in fake.confirms
    assert any("정체 공개 확인을 통과하지 못함" in r for r in reasons(builder))
    assert builder.identity_links == []
    assert builder.character_dict().cluster("C004", 13) == {"C004"}


def test_unconfirmed_reveal_is_rejected_and_not_linked():
    def guess(r):
        r["reveals"].append({"known_as": "N1", "true_name": "C004", "quote": "하벨은 그의 얼굴을 한참 바라보다가"})

    _, fake, builder, _ = run({"1권 2장": lambda r: guess(r) or r}, until=2)
    assert fake.confirms == [("1권 2장", "하벨의 아들", "회색 기사")]  # 기존 인물이 a
    assert "확인 단계: 본문에 명시적 서술 없음" in reasons(builder)
    assert builder.identity_links == []


def test_confirmed_reveal_with_a_quote_not_in_the_text_is_rejected():
    answer = {"explicit": True, "quote": "회색 기사의 정체는 카이든이었다."}
    _, _, builder, _ = run(confirm={frozenset({"회색 기사", "카이든"}): answer})
    assert "확인 단계: 근거 문장이 본문(한 문단)과 일치하지 않음" in reasons(builder)
    links = {(builder.character_dict().name(x.a), x.seq) for x in builder.character_dict().identity_links}
    assert links == {("하벨의 아들", 25)}  # 다른 하나만 남는다


def test_reveal_with_unresolvable_names_is_rejected():
    def bad(r):
        r["reveals"].append({"known_as": "검은 배의 선장", "true_name": "카이든", "quote": "내 이름은 카이든이다."})

    _, _, builder, _ = run({"2권 3장": lambda r: bad(r) or r})
    assert "정체 공개 대상 인물을 특정할 수 없음" in reasons(builder)


def test_duplicate_name_is_warned_not_merged():
    def dup(r):
        r["new_characters"].append({"key": "N9", "kind": "named", "name": "리안", "note": ""})
        r["paragraphs"][0]["mentions"].append({"who": "N9", "form": "리안", "type": "name"})

    _, _, builder, report = run({"1권 2장": lambda r: dup(r) or r}, until=2)
    assert report.warnings == 1 and builder.warnings[0]["reason"].startswith("기존 인물과 이름이 같음")
    # 같은 이름을 쓰려면 확인을 통과해야 하므로, 확인이 없으면 표기는 거부되고 새 인물도 남지 않는다.
    assert [c["label"] for c in builder.characters].count("리안") == 1


# ------------------------------------------------------ 노트·요약의 미래 표현


@pytest.mark.parametrize("phrase", ["훗날", "장차", "나중에 밝혀"])
def test_notes_with_future_hint_phrases_are_rejected(phrase):
    def bad(r):
        r["chapter_notes"][0]["text"] += f" {phrase} 큰 일을 겪는다."

    _, _, builder, _ = run({"1권 2장": lambda r: bad(r) or r}, until=2)
    assert any(r.startswith("미래 암시 표현") for r in reasons(builder))
    assert all(phrase not in n["text"] for n in builder.chapter_notes)


def test_summary_with_future_hint_is_rejected():
    def bad(r):
        r["chapter_summary"] += " 훗날 이 기사가 이야기의 열쇠가 된다."

    _, _, builder, _ = run({"1권 2장": lambda r: bad(r) or r}, until=2)
    assert [s["chapter"] for s in builder.chapter_summaries] == [[1, 1]]


def test_in_chapter_outcome_with_gyeolguk_is_kept():
    # 『무정』에서 "망설이다 결국 승낙하고"처럼 그 장 안의 결말을 말한 요약 5건이 모두 거부됐다 → "결국"은 검사하지 않는다.
    def ok(r):
        r["chapter_summary"] += " 리안은 망설이다 결국 문을 열었다."

    _, _, builder, _ = run({"1권 2장": lambda r: ok(r) or r}, until=2)
    assert [s["chapter"] for s in builder.chapter_summaries] == [[1, 1], [1, 2]]
    assert not builder.rejected


def test_hint_phrase_that_the_chapter_itself_uses_is_allowed():
    # 『무정』 27장: 서술자가 "장차 어떠한 길을 지내어"라고 쓴 것을 요약이 옮긴 경우
    assert extraction.has_future_hint("세 사람의 가슴 위로 장차 불어올 바람", "청년 남녀가 장차 어떠한 길을") is None
    assert extraction.has_future_hint("세 사람의 가슴 위로 장차 불어올 바람", "청년 남녀가 어떠한 길을") == "장차"


def test_future_name_in_a_note_is_rejected_with_a_reference_dictionary():
    def bad(r):
        r["chapter_notes"].append({"who": "N1", "text": "회색 기사(카이든)는 투구를 벗고 물을 마셨다."})

    corpus = load_sample()
    _, _, builder, _ = run({"1권 2장": lambda r: bad(r) or r}, corpus=corpus, ref=reference(corpus), until=2)
    assert "그 장 시점의 미래 이름 '카이든'" in reasons(builder)


def test_future_name_is_scrubbed_after_the_name_becomes_known():
    # 참조 사전이 없으면 1권 2장 시점에는 "카이든"이 미래 이름인지 알 수 없다 → 전체 추출 뒤 다시 걸러진다.
    def bad(r):
        r["chapter_notes"].append({"who": "N1", "text": "회색 기사(카이든)는 투구를 벗고 물을 마셨다."})

    _, _, builder, _ = run({"1권 2장": lambda r: bad(r) or r})
    assert all("카이든" not in n["text"] for n in builder.chapter_notes if n["seq"] < 25)
    assert "그 장 시점의 미래 이름 '카이든'" in reasons(builder)


# --------------------------------------------------------------- 표기 정리


def test_particles_are_removed_from_pronouns_and_known_names():
    def josa(r):
        r["paragraphs"].append({"p": 2, "mentions": [{"who": "C001", "form": "하벨은", "type": "name"}]})
        r["paragraphs"][2]["mentions"].append({"who": "C005", "form": "그는", "type": "pronoun"})

    corpus, _, builder, _ = run({"1권 3장": lambda r: josa(r) or r}, until=3)
    forms = {(m["seq"], m["char"], m["form"]) for m in builder.mentions}
    assert (11, "C001", "하벨") in forms and (11, "C001", "하벨은") not in forms
    assert (12, "C005", "그") in forms


@pytest.mark.parametrize("form", ["하벨이가", "하벨아", "하벨이라고", "하벨라고"])
def test_name_tails_are_removed_when_the_stem_is_a_known_name(form):
    # 『무정』: "형식이가", "영채야", "박영채라고"가 이름 표기로 남아 미래 이름 검사를 잘못 걸었다.
    def tail(r):
        r["paragraphs"].append({"p": 2, "mentions": [{"who": "C001", "form": form, "type": "name"}]})

    _, _, builder, _ = run({"1권 3장": lambda r: tail(r) or r}, until=3)
    forms = {(m["seq"], m["char"], m["form"]) for m in builder.mentions}
    assert (11, "C001", "하벨") in forms and (11, "C001", form) not in forms


def test_recheck_restores_items_the_current_rules_accept_and_cleans_name_tails():
    _, _, builder, _ = run(until=3)
    # 옛 규칙으로 저장된 결과를 흉내 낸다: "결국"으로 버린 1권 2장 요약, "장차"로 버린 노트, 꼬리가 남은 이름 표기
    summary = builder.chapter_summaries.pop(1)
    assert summary["chapter"] == [1, 2]
    builder.rejected.append(
        {"chapter": [1, 2], "item": f"장 요약: {summary['text']} 결국 잠들었다.", "reason": "미래 암시 표현 '결국'"}
    )
    builder.rejected.append({"chapter": [1, 2], "item": "노트 C001: 장차 큰일을 겪는다.", "reason": "미래 암시 표현 '장차'"})
    builder.rejected.append({"chapter": [1, 2], "item": "노트 N9: 아무개.", "reason": "존재하지 않는 인물 ID"})
    builder.mentions.append({"seq": 11, "char": "C001", "form": "하벨이라고", "type": "name"})

    result = builder.recheck()

    assert result["restored"] == 1 and result["renamed_mentions"] == 1
    assert [s["chapter"] for s in builder.chapter_summaries] == [[1, 1], [1, 2], [1, 3]]
    assert builder.chapter_summaries[1]["seq"] == builder.corpus.chapters[1].sequence_end
    assert [r["reason"] for r in builder.rejected] == ["미래 암시 표현 '장차'", "존재하지 않는 인물 ID"]
    assert not any(m["form"] == "하벨이라고" for m in builder.mentions)
    # 이미 있던 (11, C001, "하벨")과 합쳐져 중복이 없다
    keys = [(m["seq"], m["char"], m["form"], m["type"]) for m in builder.mentions]
    assert len(keys) == len(set(keys))
    CharacterDict.from_dict(builder.to_dict())


# ------------------------------------------------------------ 이어서 하기


def test_resume_continues_from_the_next_chapter(tmp_path, full):
    corpus = load_sample()
    path = tmp_path / "characters.json"
    first = FakeCharacterExtractor()
    builder = CharacterExtractionBuilder(corpus, first)
    builder.run(until=3, on_chapter=lambda ch, b: b.save(path))
    assert json.loads(path.read_text(encoding="utf-8"))["extraction"]["complete"] is False

    second = FakeCharacterExtractor()
    resumed = CharacterExtractionBuilder.load(corpus, second, path)
    report = resumed.run()
    assert [label for label, _ in second.calls] == [ch.label for ch in corpus.chapters[3:]]
    assert report.skipped == 3 and not resumed.restarted
    assert resumed.to_dict()["mentions"] == full[2].to_dict()["mentions"]
    assert resumed.identity_links == full[2].identity_links


def test_changed_text_restarts_from_scratch(tmp_path):
    corpus = load_sample()
    path = tmp_path / "characters.json"
    CharacterExtractionBuilder(corpus, FakeCharacterExtractor()).run(until=2, on_chapter=lambda ch, b: b.save(path))
    text = SAMPLE_NOVEL_PATH.read_text(encoding="utf-8").replace("엘른은 바위곶", "엘른은 그 바위곶", 1)
    changed = parse_novel(text, "sample_novel", "sample_novel")
    builder = CharacterExtractionBuilder.load(changed, FakeCharacterExtractor(), path)
    assert builder.restarted and builder.processed == [] and builder.characters == []


def test_api_error_stops_in_chapter_order():
    corpus, fake, builder, report = run(fail_at="1권 3장")
    assert report.processed == 2 and builder.processed == [(1, 1), (1, 2)]
    assert "1권 3장에서 중단" in report.error
    assert [label for label, _ in fake.calls] == ["1권 1장", "1권 2장", "1권 3장"]


# ------------------------------------------------------------- dry-run / CLI


def test_dry_run_estimates_without_creating_a_client(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("dry-run에서 클라이언트를 만들면 안 된다")

    monkeypatch.setattr(extraction, "try_create_extractor", boom)
    lines: list[str] = []
    corpus = load_sample()
    out = tmp_path / "characters.json"
    assert extract_characters(corpus, out, dry_run=True, run=True, until=5, log=lines.append) is None
    assert extract_characters(corpus, out, run=False, log=lines.append) is None  # --extract 없이도 호출 없음
    assert not out.exists()
    assert any("장 5개" in line and "1권 1장 ~ 2권 1장" in line for line in lines)
    est = estimate_extraction(CharacterExtractionBuilder(corpus, FakeCharacterExtractor()), until=5)
    assert est.chapters == 5 and est.input_tokens > 0 and est.output_tokens > 0


def test_claude_extractor_sends_structured_output_and_logs_usage():
    class Usage:
        input_tokens, output_tokens = 1200, 340

    class Block:
        type = "text"
        text = json.dumps({"explicit": False, "quote": ""})

    class Response:
        stop_reason = "end_turn"
        usage = Usage()
        content = [Block()]

    class Stream:
        def __init__(self, kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return Response()

    class Messages:
        def __init__(self):
            self.sent = []

        def stream(self, **kwargs):
            self.sent.append(kwargs)
            return Stream(kwargs)

    class Client:
        messages = Messages()

    class Log:
        def __init__(self):
            self.records = []

        def record(self, *args):
            self.records.append(args)

    log = Log()
    ex = ClaudeCharacterExtractor(Client(), model="claude-haiku-5-5", usage=log)
    assert ex.confirm("1권 1장", "<chapter>…</chapter>") == {"explicit": False, "quote": ""}
    sent = Client.messages.sent[0]
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert log.records == [("extraction:confirm", "claude-haiku-5-5", 1200, 340)]
    assert (ex.input_tokens, ex.output_tokens) == (1200, 340)


def test_extraction_schema_is_strict():
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(EXTRACTION_SCHEMA)


def test_prepare_for_another_novel_does_not_inherit_the_sample_dictionary(tmp_path, monkeypatch):
    from spoiler_rag import config, prepare

    monkeypatch.setattr(prepare, "MANUAL_CHARACTERS", None)
    novel = tmp_path / "other.txt"
    assert config.paths_for(novel, prepare.MANUAL_CHARACTERS).manual_characters is None
    assert config.paths_for(SAMPLE_NOVEL_PATH).manual_characters == SAMPLE_CHARACTERS_PATH


def test_hanja_annotation_is_removed_from_names_and_forms():
    # 모델이 "세라(世羅)"처럼 괄호 병기를 붙여도 이름·표기는 한글만 남는다.
    def hanja(r):
        r["new_characters"][2]["name"] = "세라(世羅)"
        for item in r["paragraphs"]:
            for m in item["mentions"]:
                if m["form"] == "세라":
                    m["form"] = "세라(世羅"

    _, _, builder, _ = run({"1권 1장": lambda r: hanja(r) or r}, until=1)
    assert "세라" in {c["label"] for c in builder.characters}
    assert {m["form"] for m in builder.mentions if m["char"] == "C003" and m["type"] == "name"} == {"세라"}
    assert not builder.rejected


def test_character_note_is_checked_at_the_end_of_its_first_chapter():
    # 하벨(1권 1장 [1]에 처음 나옴)의 설명에 같은 장 [4]에서 알게 되는 "세라"가 나와도 미래 이름이 아니다.
    def note(r):
        r["new_characters"][0]["note"] = "늙은 등대지기. 세라가 웃는 모습을 본 몇 안 되는 사람이다."

    _, _, builder, _ = run({"1권 1장": lambda r: note(r) or r}, until=1)
    assert "세라가" in next(c["note"] for c in builder.characters if c["label"] == "하벨")
    assert not builder.rejected
