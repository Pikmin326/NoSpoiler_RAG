"""스포일러 유출 평가(§8.1, API 없이). 소설 PDF가 data/novels/mujeong/에 있을 때만 실행한다."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_spoiler.py"
spec = importlib.util.spec_from_file_location("eval_spoiler", SCRIPT)
eval_spoiler = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = eval_spoiler  # dataclass가 모듈을 찾을 수 있게
spec.loader.exec_module(eval_spoiler)

pytestmark = pytest.mark.skipif(
    not (eval_spoiler.NOVEL.exists() and (eval_spoiler.DERIVED / "characters.json").exists()),
    reason="data/novels/mujeong/ 또는 『무정』 사전이 없음",
)


@pytest.fixture(scope="module")
def report():
    return eval_spoiler.evaluate(use_llm=False, control=True)


def test_system_has_no_leak_and_control_does(report):
    g = report["summary"]["groups"]
    assert report["summary"]["channels"] == ["bm25"]
    assert g["system"]["questions"] == g["control"]["questions"] == 33 + len(eval_spoiler.DICT_QUESTIONS)
    assert g["system"]["questions_with_leak"] == 0
    assert g["system"]["dict_probes_merged"] == g["system"]["dict_probes_reveal_evidence"] == 0
    # 대조군(경계 없음)은 같은 질문에서 유출이 생긴다: 0건이 경계 덕분이라는 근거.
    assert g["control"]["questions_with_leak"] > 0
    assert g["control"]["dict_probes_merged"] > 0


def test_reveal_probe_keeps_alias_separate_before_reveal(report):
    system = {r["id"]: r for r in report["results"] if not r["control"]}
    assert system["D1"]["query_type"] == "relation" and len(system["D1"]["character_ids"]) == 2
    # 공개 후(40장)에는 한 사람으로 묶인다.
    assert system["D8"]["character_ids"] == [eval_spoiler.REVEAL["true"]]


def test_dictionary_audit_finds_no_early_link(report):
    audit = report["summary"]["audit"]
    assert audit and all(a["early"] == 0 for a in audit), [a for a in audit if a["early"]]
    assert all(a["total"] > 0 for a in audit)
