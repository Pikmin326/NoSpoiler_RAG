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
    from spoiler_rag.corpus import load_novel

    cutoff = load_novel(eval_coverage.NOVEL, "무정").chapter(1, 60).sequence_end
    assert all(s <= cutoff for cfg in c.values() for s in cfg["evidence"])
    with pytest.raises(ValueError):
        eval_coverage.evaluate(questions=[{**q, "chapter": 40}])  # gold가 읽은 범위 밖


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
