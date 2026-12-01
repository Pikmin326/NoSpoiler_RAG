"""인물 쪼개짐·잘못된 병합 방지 (사전 추출 dict-v2, 2026-12-01 『무정』 검수 오류 4건).

샘플 소설 fixture 응답을 바꿔 『무정』에서 나온 유형을 하나씩 재현한다.

① 이름 없는 인물의 이름이 나중에 밝혀짐 (병욱: 87장 부인 → 89장 여학생 → 91장 "여학생의 이름은 병욱이다")
   → namings: 새 인물을 만들지 않고 그 인물에 이름을 붙인다(ID 유지). 이름은 밝혀진 뒤에만 보인다.
② 이름 없는 인물이 다음 장에 이름 있는 새 인물로 쪼개짐 (계향: 58장 "어린 기생" → 59장 계향)
   → same_as 후보 + 확인 호출("이 장을 읽은 독자가 알 수 있음")을 통과할 때만 링크.
③ 일반 호칭이 이름 표기가 됨 (노파가 형식의 하숙 노파 한 사람의 이름이 됨) → description으로 내림.
④ 다른 인물의 이름이 기존 인물에 합쳐짐 (월화 → 월향) → 기존 이름의 변형이 아니면 확인을 통과해야 받음.
"""

from __future__ import annotations

import json

import pytest

from spoiler_rag import extraction
from spoiler_rag.characters import CharacterDict, apply_fixes
from spoiler_rag.config import SAMPLE_CHARACTERS_PATH
from test_extraction import load_sample, reasons, run

# 샘플 사전의 ID (fixture 순서대로 붙는다)
HAVEL, RIAN, SERA, SON, GREY = "C001", "C002", "C003", "C004", "C005"
QUOTE_KAIDEN = "내 이름은 카이든이다. 하벨은 내 아버지였다."  # 2권 3장 [2] (seq 25)


def edit(label, fn):
    def apply(response):
        fn(response)
        return response

    return {label: apply}


def mentions_of(builder, char):
    return {(m["seq"], m["form"], m["type"]) for m in builder.mentions if m["char"] == char}


# ------------------------------------------------------------ ① 이름 붙이기


def name_the_son(r, quote=QUOTE_KAIDEN, who=SON, name="카이든"):
    """2권 3장: 카이든을 새 인물로 만들지 않고, 1권 1장부터 있던 '하벨의 아들'(C004)에 이름을 붙인다."""
    r["new_characters"] = []
    r["namings"] = [{"who": who, "name": name, "quote": quote}]
    r["reveals"] = [{"known_as": GREY, "true_name": SON, "quote": "내 이름은 카이든이다."}]
    for p in r["paragraphs"]:
        for m in p["mentions"]:
            if m["who"] == "N1":
                m["who"] = SON
    for n in r["chapter_notes"]:
        if n["who"] == "N1":
            n["who"] = SON


def son_is_kaiden_in_2_4(r):
    """2권 4장 fixture는 카이든을 C008(2권 3장의 새 인물)로 가리킨다 → 이름을 붙인 C004로 바꾼다."""
    for p in r["paragraphs"]:
        for m in p["mentions"]:
            if m["who"] == "C008":
                m["who"] = SON
    for n in r["chapter_notes"]:
        if n["who"] == "C008":
            n["who"] = SON


def naming_run(fn=name_the_son, **kw):
    return run({**edit("2권 3장", fn), **edit("2권 4장", son_is_kaiden_in_2_4)}, **kw)


NO_CONFIRM = {frozenset({"하벨의 아들", "카이든"}): {"explicit": False, "quote": ""}}


def test_naming_keeps_the_id_and_shows_the_name_only_after_it_is_revealed():
    corpus, _, builder, report = naming_run()
    assert report.namings == 1 and report.new_characters == 7  # 카이든을 새로 만들지 않았다
    son = next(c for c in builder.characters if c["id"] == SON)
    assert son["kind"] == "named" and son["label"] == "카이든" and son["description"] == "하벨의 아들"
    assert builder.namings == [
        {"char": SON, "name": "카이든", "seq": 25, "evidence": QUOTE_KAIDEN, "description": "하벨의 아들"}
    ]
    cd = builder.character_dict()
    # 이름의 첫 등장 seq(25) ≤ cutoff일 때만 이름을 쓴다.
    assert cd.display_name(SON, 5) == "하벨의 아들"
    assert cd.display_name(SON, 23) == "하벨의 아들"
    assert cd.display_name(SON, 26) == "카이든"
    assert "카이든" in cd.future_terms(23) and "카이든" not in cd.future_terms(26)
    assert "카이든" not in cd.names_known(23) and cd.names_known(26)["카이든"] == {SON}
    # 1권 1장의 "아들" 문단부터 2권 3장까지 한 인물이다.
    assert cd.paragraphs_of([SON], 30)[0] == 5
    # 회색 기사 = 카이든(정체 공개)은 그대로 확인을 거쳐 이어지고, 대표는 이름을 아는 쪽이다.
    assert cd.cluster(GREY, 26) == {GREY, SON} and cd.cluster(GREY, 23) == {GREY}
    assert cd.representative(GREY, 26) == SON
    # 저장 → 다시 읽기에서도 원래 묘사가 남는다.
    again = CharacterDict.from_dict(builder.to_dict())
    again.bind(corpus)
    assert again.display_name(SON, 23) == "하벨의 아들" and again.display_name(SON, 26) == "카이든"


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"quote": "내 이름은 카이든이었다."}, "이름 붙이기: 근거 문장이 본문(한 문단)과 일치하지 않음"),
        ({"quote": "하벨은 내 아버지였다."}, "이름 붙이기: 이름이 근거 문장 안에 없음"),
        ({"who": HAVEL}, "이름을 붙일 대상이 기존의 이름 없는 인물이 아님"),
        ({"name": "아들", "quote": "하벨은 내 아버지였다."}, "일반 호칭은 이름이 아님"),
    ],
)
def test_invalid_namings_are_rejected(kwargs, reason):
    # 이름 표기 자체는 확인 경로로 넘어가므로, 확인도 거절하게 한다.
    _, _, builder, report = naming_run(lambda r: name_the_son(r, **kwargs), confirm=NO_CONFIRM)
    assert reason in reasons(builder) and report.namings == 0
    assert next(c for c in builder.characters if c["id"] == SON)["kind"] == "unnamed"


def test_naming_with_another_characters_name_is_rejected():
    _, _, builder, _ = naming_run(lambda r: name_the_son(r, name="하벨", quote="하벨은 내 아버지였다."), confirm=NO_CONFIRM)
    assert "이름 붙이기: 다른 인물(C001)의 이름" in reasons(builder)


def test_name_mention_for_an_unnamed_character_needs_confirmation_and_becomes_a_naming():
    """namings 없이 이름 없는 인물에 이름 표기만 붙여도, 확인을 통과하면 이름 붙이기가 된다."""

    def mention_only(r):
        name_the_son(r)
        r["namings"] = []

    _, fake, builder, report = naming_run(
        mention_only, confirm={frozenset({"하벨의 아들", "카이든"}): {"explicit": True, "quote": QUOTE_KAIDEN}}
    )
    assert ("2권 3장", "하벨의 아들", "카이든") in fake.confirms
    assert report.namings == 1 and builder.namings[0]["seq"] == 25
    # 확인이 없으면 이름 표기를 받지 않는다.
    _, _, builder, report = naming_run(mention_only, confirm=NO_CONFIRM)
    assert report.namings == 0 and not any(m["form"] == "카이든" for m in builder.mentions)
    assert any(r.startswith("기존 이름의 변형이 아닌 새 이름 표기") for r in reasons(builder))


# --------------------------------------------------------------- ② same_as


def kaiden_same_as_son(r, quote="하벨은 내 아버지였다."):
    """2권 3장: 카이든을 새 인물로 만들되 '하벨의 아들'과 같은 인물 후보로 보고한다(정체 공개 보고 없음)."""
    r["new_characters"][0]["same_as"] = SON
    r["new_characters"][0]["same_as_quote"] = quote
    r["reveals"] = [x for x in r["reveals"] if x["known_as"] != SON]


def test_confirmed_same_as_links_from_the_quote_paragraph():
    _, fake, builder, report = run(edit("2권 3장", kaiden_same_as_son))
    assert ("2권 3장", "카이든", "하벨의 아들") in fake.confirms  # same_as 질문(새 인물, 기존 인물)
    assert report.same_as == 1
    link = next(x for x in builder.identity_links if x.get("kind") == "same_as")
    kaiden = next(c["id"] for c in builder.characters if c["label"] == "카이든")
    assert (link["a"], link["b"], link["seq"]) == (kaiden, SON, 25)
    cd = builder.character_dict()
    assert cd.cluster(SON, 23) == {SON} and cd.cluster(SON, 26) >= {SON, kaiden}
    assert cd.representative(SON, 26) == kaiden  # 이름 없는 쪽보다 이름 있는 쪽이 대표


def test_known_lines_show_unnamed_characters_with_their_last_chapter():
    _, _, builder, _ = run(until=6)
    line = builder._line_of(SON)
    assert line.startswith("C004 | (이름 없음) 하벨의 아들 | ") and "마지막 등장: 2권 2장" in line
    prompt = extraction.build_same_as_prompt(builder.corpus.chapters[6], ["본문"], "카이든", line, "하벨의 아들")
    assert line in prompt and "이 장을 읽은 독자가" in prompt


@pytest.mark.parametrize(
    "answer, reason",
    [
        ({"explicit": False, "quote": ""}, "same_as 확인: 이 장만으로 같은 인물임을 알 수 없음"),
        ({"explicit": True, "quote": "카이든은 하벨의 아들이다."}, "same_as 확인: 근거 문장이 본문(한 문단)과 일치하지 않음"),
    ],
)
def test_unconfirmed_same_as_keeps_two_characters(answer, reason):
    _, _, builder, report = run(edit("2권 3장", kaiden_same_as_son), confirm={frozenset({"카이든", "하벨의 아들"}): answer})
    assert reason in reasons(builder) and report.same_as == 0
    assert not any(x.get("kind") == "same_as" for x in builder.identity_links)


def test_same_as_to_an_unknown_id_is_rejected():
    def bad(r):
        r["new_characters"][0]["same_as"] = "C099"
        r["new_characters"][0]["same_as_quote"] = "하벨은 내 아버지였다."

    _, _, builder, _ = run(edit("2권 3장", bad))
    assert "same_as 대상이 기존 인물이 아님" in reasons(builder)


# ------------------------------------------------------------- ③ 일반 호칭


def test_generic_title_reported_as_a_name_becomes_a_description():
    # 1권 3장 [3] "하벨 영감의 등불 이야기": "영감"만 이름으로 보고하면 description으로 내린다.
    def title(r):
        r["paragraphs"][2]["mentions"].append({"who": HAVEL, "form": "영감의", "type": "name"})

    _, fake, builder, report = run(edit("1권 3장", title), until=3)
    assert (12, "영감", "description") in mentions_of(builder, HAVEL)
    assert (12, "영감", "name") not in mentions_of(builder, HAVEL)
    assert report.demoted == 1 and not fake.confirms
    # "하벨 영감"(이름 + 호칭)은 이름으로 남는다.
    assert (2, "하벨 영감", "name") in mentions_of(builder, HAVEL)
    assert "영감" not in builder.character_dict().names_known(13)


def test_same_generic_title_for_two_people_is_not_an_identity_conflict():
    # 『무정』: "노파"가 한 사람의 이름이 되면, 다른 노파에게 쓴 "노파"가 정체 공개 후보로 걸려 거부됐다.
    def first(r):
        r["paragraphs"][2]["mentions"].append({"who": HAVEL, "form": "영감", "type": "name"})

    def second(r):  # 2권 2장 [1] "하벨 영감이 …" 을 다른(새) 인물의 "영감"으로 보고
        r["new_characters"].append({"key": "N9", "kind": "named", "name": "영감", "note": "", "same_as": "", "same_as_quote": ""})
        r["paragraphs"][0]["mentions"].append({"who": "N9", "form": "영감", "type": "name"})

    _, fake, builder, report = run({**edit("1권 3장", first), **edit("2권 2장", second)}, until=6)
    assert not fake.confirms
    new = next(c for c in builder.characters if c["label"] == "영감")
    assert new["kind"] == "unnamed"  # 호칭만으로 된 이름 → 이름 없는 인물
    assert any(w["reason"] == "일반 호칭이라 이름 없는 인물로 등록" for w in builder.warnings)
    assert (21, "영감", "description") in mentions_of(builder, new["id"])


def test_generic_titles_are_not_recognized_in_questions():
    from spoiler_rag.characters import is_recognizable_form

    assert not any(is_recognizable_form(t) for t in ("노파", "여학생", "부인", "목사", "할머니"))
    assert is_recognizable_form("김장로") and is_recognizable_form("배학감")


# --------------------------------------------------------- ④ 잘못된 병합


def test_unrelated_new_name_for_an_existing_character_needs_confirmation():
    # 2권 1장 [3] "세라는 에일라가 영주의 사람이라며": 에일라(새 인물)의 이름을 세라에게 붙이면 = 월화를 월향에 합친 유형
    def merge(r):
        r["paragraphs"][2]["mentions"].append({"who": SERA, "form": "에일라", "type": "name"})

    _, fake, builder, _ = run(edit("2권 1장", merge), until=5)
    assert ("2권 1장", "세라", "에일라") in fake.confirms
    assert not any(m["form"] == "에일라" for m in builder.mentions if m["char"] == SERA)
    assert any("기존 이름의 변형이 아닌 새 이름 표기" in r for r in reasons(builder))
    # 확인이 본문 근거를 대면 받는다.
    quote = "세라는 에일라가 영주의 사람이라며 경계했다."
    _, _, builder, _ = run(edit("2권 1장", merge), until=5, confirm={frozenset({"세라", "에일라"}): {"explicit": True, "quote": quote}})
    assert (20, "에일라", "name") in mentions_of(builder, SERA)


@pytest.mark.parametrize(
    "form, names, expected",
    [
        ("형식", {"이형식"}, True),  # 부분
        ("박영채", {"영채"}, True),  # 성 붙이기
        ("선형이", {"선형"}, True),  # 친근한 꼬리
        ("영채 씨", {"영채"}, True),
        ("미스 선형", {"선형"}, True),  # 호칭 + 이름
        ("이 선생", {"이형식"}, True),  # 성 + 호칭
        ("김 군", {"김종렬"}, True),
        ("월화", {"월향", "계월향"}, False),  # 글자 하나만 겹치는 다른 이름
        ("병국", {"병욱"}, False),
        ("에일라", {"세라"}, False),
    ],
)
def test_name_variants(form, names, expected):
    assert extraction.is_name_variant(form, names) is expected


# ------------------------------------------------------------- 보정 파일


def sample_data():
    return json.loads(SAMPLE_CHARACTERS_PATH.read_text(encoding="utf-8"))


def test_fixes_split_and_link_are_applied_on_load(tmp_path):
    corpus = load_sample()
    data = sample_data()
    sera = next(c["id"] for c in data["characters"] if c["label"] == "세라")
    son = next(c["id"] for c in data["characters"] if c["label"] == "하벨의 아들")
    fixes = {
        # 2권의 세라 mention을 다른 인물로 떼어 낸다(월화를 월향에서 떼어 내는 유형)
        "splits": [{"char": sera, "seqs": [20, 29], "new": {"id": "C900", "kind": "named", "label": "세라2"},
                    "seq": 1, "evidence": "엘른은 바위곶 끝에 매달린 작은 어촌이었다."}],
        # 하벨의 아들과 회색 기사를 2권 3장부터 잇는다(병욱 87장 → 91장을 잇는 유형)
        "links": [{"a": son, "b": "C900", "seq": 25, "evidence": "하벨은 내 아버지였다."}],
    }
    (tmp_path / "characters.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "character_fixes.json").write_text(json.dumps(fixes, ensure_ascii=False), encoding="utf-8")
    cd = CharacterDict.load(tmp_path / "characters.json")
    cd.bind(corpus)
    moved = [m for m in data["mentions"] if m["char"] == sera and m["seq"] in {20, 29}]
    assert cd.fixes.splits == 1 and cd.fixes.links == 1 and cd.fixes.moved_mentions == len(moved) > 0
    assert cd.fixes.applied == 2 and cd.fixes.evidence_mismatch == []
    assert "사전 보정 2건 적용" in cd.fixes.describe()
    assert cd.paragraphs_of([sera], 30, ("name", "pronoun", "description", "omitted")) == [4, 5, 13]
    assert cd.cluster(son, 24) == {son} and {son, "C900"} <= cd.cluster(son, 25)
    assert next(x for x in cd.identity_links if x.b == "C900").kind == "fix"
    # 보정 파일이 없으면 아무것도 바뀌지 않는다.
    plain = CharacterDict.load(SAMPLE_CHARACTERS_PATH)
    assert plain.fixes.applied == 0 and plain.fixes.describe() == ""


def test_fixes_need_evidence_and_report_mismatches():
    corpus = load_sample()
    data = sample_data()
    fixes = {
        "links": [
            {"a": "C001", "b": "C002", "seq": 5},  # 근거 없음 → 적용 안 함
            {"a": "C001", "b": "C099", "seq": 5, "evidence": "x"},  # 없는 인물
            {"a": "C001", "b": "C003", "seq": 5, "evidence": "본문에 없는 문장"},  # 적용하되 불일치 경고
        ],
        "unlinks": [{"a": "C999", "b": "C001"}],
    }
    _, report = apply_fixes(data, fixes)
    assert report.links == 1 and len(report.skipped) == 3
    cd = CharacterDict.from_dict(data, fixes)
    cd.bind(corpus)
    assert cd.fixes.evidence_mismatch == ["seq 5: 본문에 없는 문장"]


# ------------------------------------------------------- 분리 의심 보고서


def load_split_report():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "split_report.py"
    spec = importlib.util.spec_from_file_location("split_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["split_report"] = module
    spec.loader.exec_module(module)
    return module


def test_split_report_lists_the_three_suspect_kinds():
    split_report = load_split_report()
    corpus = load_sample()
    m = lambda seq, char, form, t: {"seq": seq, "char": char, "form": form, "type": t}  # noqa: E731
    data = {
        "characters": [
            {"id": "C001", "kind": "named", "label": "리안"},
            {"id": "C002", "kind": "unnamed", "label": "검은 옷의 사내"},  # 1권 2장
            {"id": "C003", "kind": "named", "label": "로렌"},  # 1권 3장에 처음: 같은 묘사 '사내' → A
            {"id": "C004", "kind": "named", "label": "월향"},  # '월화'가 섞임 → C
            {"id": "C005", "kind": "unnamed", "label": "바닷가 노파"},  # 1권 1장
            {"id": "C006", "kind": "unnamed", "label": "등대 노파"},  # 1권 1장, 다른 문단 → B
        ],
        "mentions": [
            m(6, "C002", "사내", "description"), m(7, "C002", None, "omitted"), m(6, "C001", "리안", "name"),
            m(10, "C003", "로렌", "name"), m(11, "C003", "그 사내", "description"), m(10, "C001", "리안", "name"),
            m(2, "C004", "월향", "name"), m(3, "C004", "계월향", "name"), m(18, "C004", "월화", "name"),
            m(1, "C005", "노파", "description"), m(4, "C006", "노파", "description"),
        ],
    }
    cd = CharacterDict.from_dict(data)
    cd.bind(corpus)
    found = {(s.kind, s.chars) for s in split_report.find_suspects(cd, corpus, window=3)}
    assert ("A", ("C002", "C003")) in found
    assert ("B", ("C005", "C006")) in found
    assert ("C", ("C004",)) in found
    # 같은 인물로 이어 두면(보정 링크) 목록에서 빠진다.
    linked = CharacterDict.from_dict(data, {"links": [{"a": "C002", "b": "C003", "seq": 10, "evidence": "x"}]})
    linked.bind(corpus)
    assert ("A", ("C002", "C003")) not in {(s.kind, s.chars) for s in split_report.find_suspects(linked, corpus)}
    text = split_report.markdown(split_report.find_suspects(cd, corpus), cd, "sample")
    assert "## A." in text and "C004 월향" in text
