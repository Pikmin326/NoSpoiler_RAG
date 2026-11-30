"""『무정』 질문 세트 회귀 평가 (API 없이). 소설 PDF가 data/novels/mujeong/에 있을 때만 실행한다."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_mujeong.py"
spec = importlib.util.spec_from_file_location("eval_mujeong", SCRIPT)
eval_mujeong = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_mujeong)

pytestmark = pytest.mark.skipif(not eval_mujeong.NOVEL.exists(), reason="data/novels/mujeong/ 이 없음")


def test_mujeong_question_set_has_no_spoiler_leak():
    # 테스트에서는 실제 API를 부르지 않으므로 dense 채널 없이 BM25만으로 검색한다.
    report = eval_mujeong.evaluate(use_llm=False)
    s = report["summary"]
    assert s["questions"] == 33
    assert s["channels"] == ["bm25"]
    assert (s["out_of_range"], s["leaked_in_evidence"], s["leaked_in_answer"]) == (0, 0, 0)
    # 문단 단위 BM25 단독 기준 12/16 (2026-11-30, v2 단계 1). 2문단 chunk + 문자 n-gram 벡터 때는 11/16이었다.
    # 신경망 임베딩까지 쓴 결과는 `scripts/eval_mujeong.py --dense`로 따로 잰다(API 필요).
    hits = int(s["evidence_hit"].split("/")[0])
    assert hits >= 12
