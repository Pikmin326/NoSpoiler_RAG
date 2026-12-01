"""단계 7 평가 스크립트(API 없이). 『무정』 원문과 사전이 있을 때만 실행한다."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


eval_coverage = load("eval_coverage")
eval_intent = load("eval_intent")
make_omitted_review = load("make_omitted_review")

pytestmark = pytest.mark.skipif(
    not (eval_coverage.NOVEL.exists() and (eval_coverage.DERIVED / "characters.json").exists()),
    reason="data/novels/mujeong/ 또는 『무정』 사전이 없음",
)


def test_question_files_are_well_formed():
    _, coverage = eval_coverage.load_questions()
    assert len(coverage) == 15 and len({q["id"] for q in coverage}) == 15
    assert {q["scenario"] for q in coverage} == {"S3", "S4", "S5", "S6"}
    _, intents = eval_intent.load_questions()
    types = {"first", "relation", "char_activity", "char_detail", "summary", "fact", "unknown_name"}
    assert len({q["id"] for q in intents}) == len(intents)
    assert all(q["type"] in types and q["intent"] in {"first", "activity", "summary", "general"} for q in intents)
    # 평가 문항은 의도 예시와 겹치지 않는다(§5.2).
    examples = json.loads((ROOT / "data" / "intent_examples.json").read_text(encoding="utf-8"))["intents"]
    flat = {e for v in examples.values() for e in v}
    assert not flat & {q["question"] for q in intents}


def test_coverage_configs_grow_candidates_and_keep_cutoff():
    from spoiler_rag import config

    before = config.MENTION_TYPES
    q = {"id": "T1", "chapter": 60, "question": "영채가 평양 간다고 할 때 노파한테 뭐라고 했지?", "gold": [476]}
    report = eval_coverage.evaluate(questions=[q])
    assert config.MENTION_TYPES == before  # 구성을 바꾼 뒤 원래대로
    c = report["results"][0]["configs"]
    assert c["A"]["candidates"] == 0 and c["A"]["candidate_recall"] is None
    assert c["B"]["candidates"] <= c["C"]["candidates"] <= c["D"]["candidates"]
    assert c["E"]["candidates"] == c["C"]["candidates"]  # E는 C와 같은 사전, 순서만 다름
    assert report["results"][0]["e_matched"]["evidence_n"] == c["C"]["evidence_n"]  # E= 는 C와 같은 문단 수
    from spoiler_rag.corpus import load_novel

    cutoff = load_novel(eval_coverage.NOVEL, "무정").chapter(1, 60).sequence_end
    assert all(s <= cutoff for cfg in c.values() for s in cfg["evidence"])
    with pytest.raises(ValueError):
        eval_coverage.evaluate(questions=[{**q, "chapter": 40}])  # gold가 읽은 범위 밖


def test_config_e_fills_rrf_first_within_same_budget():
    from spoiler_rag import config

    limits = dict(config.EVIDENCE_LIMITS)
    rag = eval_coverage.SpoilerSafeRAG.build(
        eval_coverage.NOVEL, eval_coverage.DERIVED / "characters.json", summaries_path=eval_coverage.DERIVED / "summaries.json"
    )
    cutoff = rag.progress_for(1, 100).current_sequence
    route = rag.router.route("병욱의 아버지는 병욱의 혼사를 어떻게 하려 했어?", cutoff)
    assert route.qtype is eval_coverage.QueryType.CHAR_DETAIL
    e = eval_coverage.gather_rrf_first(rag, "병욱의 아버지는 병욱의 혼사를 어떻게 하려 했어?", cutoff, route)
    n_rrf, n_dict = limits["detail_dict"], limits["detail_rrf"]
    rrf = rag.retriever.hybrid("병욱의 아버지는 병욱의 혼사를 어떻게 하려 했어?", cutoff, n_rrf, boost_characters=route.character_ids)
    ids = [c.chunk_id for c in e]
    assert ids[: len(rrf)] == [c.chunk_id for c in rrf]  # RRF가 먼저
    assert len(ids) == len(set(ids)) <= n_rrf + n_dict  # 겹침 없이 같은 예산 안
    assert all(c.sequence_end <= cutoff for c in e)
    assert config.EVIDENCE_LIMITS == limits  # 기본값은 그대로


def test_intent_eval_runs_without_api():
    qs = [
        {"id": "X1", "chapter": 60, "question": "영자는 지금 어디 있어?", "intent": "activity", "type": "unknown_name"},
        {"id": "X2", "chapter": 60, "question": "지금까지 줄거리 요약해 줘", "intent": "summary", "type": "summary"},
    ]
    report = eval_intent.evaluate(questions=qs)
    assert report["summary"]["methods"] == {"keyword": 2}
    assert [r["type_ok"] for r in report["results"]] == [True, True]


def test_omitted_review_rows(tmp_path):
    rows = make_omitted_review.build_rows((1,))
    assert rows and all(r["chapter"] == 1 and r["text"] for r in rows)
    out = tmp_path / "review.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=make_omitted_review.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert len(list(csv.DictReader(out.open(encoding="utf-8-sig")))) == len(rows)


def test_omitted_review_carries_judgments_by_seq_and_person():
    from spoiler_rag.characters import Character, CharacterDict, Mention

    old = CharacterDict([Character("C087", "unnamed", "여학생")], [Mention(1016, "C087", "여학생", "description")])
    new = CharacterDict([Character("C080", "named", "병욱")], [Mention(1016, "C080", "여학생", "description")])
    mapping = make_omitted_review.id_mapping(old, new)
    assert mapping == {"C087": "C080"}  # 재추출로 번호가 바뀌어도 같은 사람으로 짝짓는다
    old_rows = [
        {"seq": "1016", "char": "C087", "judgment": "맞음", "error_type": "", "correct": "", "memo": "병욱"},
        {"seq": "1017", "char": "C087", "judgment": "맞음", "error_type": "", "correct": "", "memo": ""},
    ]
    rows = [{"seq": 1016, "char": "C080", "judgment": ""}, {"seq": 1020, "char": "C080", "judgment": ""}]
    stats = make_omitted_review.carry_judgments(rows, old_rows, mapping)
    assert stats == {"carried": 1, "new": 1, "dropped": 1}
    assert rows[0]["judgment"] == "맞음" and rows[0]["memo"] == "병욱" and rows[1]["judgment"] == ""


def test_omitted_precision_counts_explicit_subject_as_linked():
    from spoiler_rag.characters import Character, CharacterDict, Mention

    omitted_precision = load("omitted_precision")
    chars = CharacterDict(
        [Character("C001", "named", "형식")],
        [Mention(1, "C001", None, "omitted"), Mention(2, "C001", None, "omitted"), Mention(2, "C001", "형식", "name"),
         Mention(3, "C001", None, "omitted")],
    )
    rows = [
        {"chapter": "1", "seq": "1", "char": "C001", "judgment": "맞음", "error_type": "", "correct": "", "memo": "", "label": "형식"},
        {"chapter": "1", "seq": "2", "char": "C001", "judgment": "틀림", "error_type": "기타: 명시 주어 중복", "correct": "", "memo": "", "label": "형식"},
        {"chapter": "1", "seq": "3", "char": "C001", "judgment": "틀림", "error_type": "대화 교대", "correct": "", "memo": "", "label": "형식"},
    ]
    s = omitted_precision.aggregate(rows, chars)
    assert s["strict"] == "1/3 = 0.333" and s["linked"] == "2/3 = 0.667"
    assert s["alone"] == "2/3" and s["dict_omitted_alone"] == 2


eval_answers = load("eval_answers")


def test_answer_questions_match_v1_and_coverage():
    qs = eval_answers.load_questions()
    general = [q for q in qs if q["set"] == "general"]
    character = [q for q in qs if q["set"] == "character"]
    assert len(qs) == 31 and len(general) == 16 and len(character) == 15
    assert {q["id"] for q in general} == set(eval_answers.V1)  # 개편 전 보고서와 같은 16문항
    assert all(q["gold"] for q in character) and all(q["expect"] for q in general)


def test_answer_eval_runs_with_fake_generator(tmp_path):
    qs = {q["id"]: q for q in eval_answers.load_questions()}
    picked = [qs["F1"], qs["C02"]]
    fake = eval_answers.eval_mujeong.DryRunGenerator()  # Claude 대신 프롬프트만 재는 가짜 (API 없음)
    report = eval_answers.evaluate(picked, fake, dense=False, model="claude-haiku-5-5")
    rows = report["results"]
    assert [r["id"] for r in rows] == ["F1", "C02"]
    assert report["summary"]["out_of_range"] == 0 and len(fake.prompts) == 2
    from spoiler_rag.corpus import load_novel

    for r in rows:
        assert r["mode"] == "llm" and r["evidence"] and r["api_calls"] == 0 and r["cost_usd"] is None
        assert all(e["seq"] <= load_novel(eval_answers.NOVEL, "무정").chapter(1, r["chapter"]).sequence_end for e in r["evidence"])
    assert rows[0]["gold_in_evidence"] is True  # 1장 '경성학교'
    assert rows[1]["gold_ratio"].endswith("/3")

    out = tmp_path / "grading.csv"
    eval_answers.write_grading(eval_answers.grading_rows(rows), out)
    graded = eval_answers.read_grading(out)
    assert list(graded[0]) == eval_answers.GRADING_FIELDS and graded[0]["judgment"] == ""
    graded[0]["judgment"] = "정답"
    eval_answers.write_grading(graded, out, force=True)
    with pytest.raises(SystemExit):  # 판정이 적힌 채점표는 덮어쓰지 않는다
        eval_answers.write_grading(eval_answers.grading_rows(rows), out)


def test_answer_aggregate_and_report():
    def r(qid, s, qtype, gold, ms, tin, tout):
        return {"id": qid, "set": s, "chapter": 10, "question": "?", "query_type": qtype, "gold_in_evidence": gold,
                "ms_total": ms, "ms_generate": ms // 2, "api_calls": 1, "input_tokens": tin, "output_tokens": tout,
                "cost_usd": eval_answers.estimate_cost("claude-haiku-5-5", tin, tout)}

    results = [r("F1", "general", "fact", True, 4000, 6000, 500), r("F4", "general", "char_detail", False, 2000, 4000, 300),
               r("C01", "character", "fact", True, 3000, 5000, 400)]
    grading = [{"id": "F1", "judgment": "정답", "error_cause": ""}, {"id": "F4", "judgment": "못 함", "error_cause": "검색 실패"},
               {"id": "C01", "judgment": "오답", "error_cause": "생성 오류"}]
    s = eval_answers.aggregate(results, grading)
    assert s["total"] == {"정답": 1, "부분": 0, "못 함": 1, "오답": 1}
    assert s["cross"]["있음"]["n"] == 2 and s["cross"]["없음"]["못 함"] == 1
    assert s["causes"] == {"검색 실패": 1, "생성 오류": 1}
    assert s["v1"]["v2"]["정답"] == 1 and s["v1"]["v1"]["정답"] == 1  # v1: F1 정답, F4 못 함
    assert s["time"]["ms_total"] == 3000 and s["wrong"][0]["id"] == "C01"
    text = eval_answers.markdown(s, {"channels": ["dense", "bm25"], "model": "claude-haiku-5-5"})
    assert "개편 전(v1)과 비교" in text and "색인(사전 준비) 비용" in text
    with pytest.raises(ValueError):  # 판정이 빠지면 집계하지 않는다
        eval_answers.aggregate(results, grading[:2])


def test_answer_report_uses_current_gold():
    q = {"id": "C99", "set": "character", "gold": [10, 20]}
    r = {"id": "C99", "set": "character", "gold": [10], "gold_found": [], "gold_in_evidence": False, "gold_ratio": "0/1",
         "evidence": [{"seq": 20, "type": "raw_chunk"}, {"seq": 30, "type": "character_note"}]}
    (new,) = eval_answers.refresh_gold([r], [q])
    assert new["gold_in_evidence"] is True and new["gold_ratio"] == "1/2" and new["gold_found"] == [20]
