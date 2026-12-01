"""답변 정답률 평가 (CLAUDE.md §8.4 "질문 정답률", 교수님 점검용 서비스 성능).

    .\\.conda\\python.exe scripts\\eval_answers.py --dry-run   # 예상 토큰·비용만 (Claude 호출 없음, 질문 임베딩만 소액)
    .\\.conda\\python.exe scripts\\eval_answers.py             # Claude 답변 생성 (API 비용, 사용자 승인 뒤)
    .\\.conda\\python.exe scripts\\eval_answers.py --report    # 채점표를 집계해 docs/평가_답변.md (API 없음)

문항 31개:
    general    scripts/eval_mujeong.py의 일반 질문 16개 = 개편 전(v1) 보고서 docs/무정_테스트_보고서.md와 같은 16개
               (F1~F12, R1, R2, A1, H1). H1 "병욱은 누구야?"(100장)는 대화 이력 없이 단독으로 묻는다.
               근거 판정: eval_mujeong의 expect 용어가 근거에 모두 있는가.
    character  eval/coverage_questions.json 인물 질문 15개(gold = 사람이 원문을 읽고 정한 정답 문단).
               근거 판정: gold 문단 중 몇 개가 LLM 입력 근거(앞뒤 문단 포함)에 들었는가.

검색: 현재 사전(characters.json + character_fixes.json), dense + BM25 + 사전, 기본 MENTION_TYPES(C).

출력:
    data/logs/eval_answers_llm_dense.json   문항별 답변·유형·의도·근거(ID·seq·채널)·gold 포함 여부·시간·토큰·비용
    eval/answer_grading.csv                 채점표 (UTF-8 BOM). judgment·error_cause·memo는 비워 두고 사람이 채운다.
                                            이미 판정이 적힌 채점표는 --force 없이는 덮어쓰지 않는다.

채점 기준 (judgment):
    정답   질문의 핵심을 맞게 답하고 인용 근거가 맞음
    부분   핵심 일부만 맞거나 하나가 빠짐, 또는 근거에 있는데 지나치게 조심스러움
    못 함  중립 응답·근거 부족으로 답하지 못함
    오답   틀린 내용·지어낸 내용 (따로 집계)
error_cause (정답이 아닐 때): 검색 실패 / 유형 오분류 / 생성 오류 / 기타
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from spoiler_rag.answer import NEUTRAL_ANSWER, SpoilerSafeRAG  # noqa: E402
from spoiler_rag.config import DATA_DIR, LOG_PATH, USAGE_LOG_PATH, paths_for  # noqa: E402
from spoiler_rag.index import DenseSource  # noqa: E402
from spoiler_rag.models import RAW  # noqa: E402
from spoiler_rag.usage import UsageLogger, describe_cost, estimate_cost, estimate_tokens  # noqa: E402

import eval_mujeong  # noqa: E402

NOVEL = DATA_DIR / "novels" / "mujeong"
DERIVED = DATA_DIR / "derived" / "mujeong"
COVERAGE_QUESTIONS = ROOT / "eval" / "coverage_questions.json"
GRADING = ROOT / "eval" / "answer_grading.csv"
OUTPUT = LOG_PATH.parent / "eval_answers_llm_dense.json"
REPORT = ROOT / "docs" / "평가_답변.md"

GENERAL_IDS = [f"F{i}" for i in range(1, 13)] + ["R1", "R2", "A1"]
H1 = ("H1", "인물", 100, "병욱은 누구야?", ["병욱"])
JUDGMENTS = ("정답", "부분", "못 함", "오답")
CAUSES = ("검색 실패", "유형 오분류", "생성 오류", "기타")
GRADING_FIELDS = [
    "id", "set", "chapter", "question", "type", "answer", "evidence", "gold_in_evidence", "judgment", "error_cause", "memo",
]

# 개편 전(v1) 결과: docs/무정_테스트_보고서.md (n-gram + BM25, 사전 없음). 같은 16문항.
V1 = {
    "F1": "정답", "F2": "정답", "F3": "부분", "F4": "못 함", "F5": "정답", "F6": "부분", "F7": "정답", "F8": "정답",
    "F9": "못 함", "F10": "못 함", "F11": "정답", "F12": "못 함", "R1": "정답", "R2": "부분", "A1": "못 함", "H1": "정답",
}

# 색인(사전 준비) 비용 실측: 한 번 실행 기준. 출처는 CLAUDE.md 현재 상태·data/logs/usage.jsonl.
INDEX_RUNS = [
    ("문단 임베딩 (1,672문단)", "text-embedding-3-small", 331_033, 0),
    ("의도 예시 임베딩 (125개)", "text-embedding-3-small", 2_807, 0),
    ("인물 사전 추출 dict-v2 (126장 + 확인 호출 19회)", "claude-haiku-5-5", 1_745_348, 699_594),
    ("10장 구간 요약 (13개)", "claude-haiku-5-5", 48_637, 16_968),
]


def load_questions() -> list[dict]:
    general = {q[0]: q for q in eval_mujeong.QUESTIONS}
    out = []
    for qid, kind, chapter, question, expect in [general[i] for i in GENERAL_IDS] + [H1]:
        out.append({"id": qid, "set": "general", "kind": kind, "chapter": chapter, "question": question, "expect": expect})
    data = json.loads(COVERAGE_QUESTIONS.read_text(encoding="utf-8"))
    for q in data["questions"]:
        out.append({
            "id": q["id"], "set": "character", "kind": q.get("scenario", ""), "chapter": q["chapter"],
            "question": q["question"], "gold": q["gold"],
        })
    return out


class TimedGenerator:
    """생성기를 감싸 생성 호출(재생성 포함)에 걸린 시간을 잰다."""

    def __init__(self, inner):
        self.inner = inner
        self.model = getattr(inner, "model", "")
        self.seconds = 0.0

    def generate(self, **kw):
        started = time.perf_counter()
        try:
            return self.inner.generate(**kw)
        finally:
            self.seconds += time.perf_counter() - started


def gold_check(q: dict, evidence) -> dict:
    raw = sorted({c.sequence_end for c in evidence if c.content_type == RAW})
    if q["set"] == "character":
        found = sorted(set(q["gold"]) & set(raw))
        return {"gold": q["gold"], "gold_found": found, "gold_in_evidence": bool(found), "gold_ratio": f"{len(found)}/{len(q['gold'])}"}
    text = "\n".join(c.text for c in evidence)
    found = [k for k in q["expect"] if k in text]
    return {
        "expect": q["expect"], "gold_found": found, "gold_in_evidence": len(found) == len(q["expect"]),
        "gold_ratio": f"{len(found)}/{len(q['expect'])}",
    }


def evaluate(questions: list[dict], generator, dense: bool = True, recorder=None, model: str = "") -> dict:
    """generator는 ClaudeGenerator·DryRunGenerator·테스트용 가짜 중 하나. recorder가 있으면 호출마다 토큰을 센다."""
    dense_source = DenseSource.openai(paths_for(NOVEL).chroma_dir, usage=UsageLogger(USAGE_LOG_PATH)) if dense else None
    timed = TimedGenerator(generator)
    rag = SpoilerSafeRAG.build(
        NOVEL, DERIVED / "characters.json", generator=timed, summaries_path=DERIVED / "summaries.json", dense=dense_source
    )
    if dense and rag.retriever.dense is None:
        raise SystemExit(f"신경망 임베딩을 쓸 수 없습니다: {rag.retriever.dense_note}")

    results = []
    for q in questions:
        progress = rag.progress_for(1, q["chapter"])
        before = len(recorder.calls) if recorder else 0
        timed.seconds = 0.0
        started = time.perf_counter()
        answer = rag.ask(q["question"], progress)
        total = time.perf_counter() - started
        calls = recorder.calls[before:] if recorder else []
        tokens_in = sum(c["input"] for c in calls)
        tokens_out = sum(c["output"] for c in calls)
        route = answer.route
        results.append({
            **{k: q[k] for k in ("id", "set", "kind", "chapter", "question")},
            "query_type": answer.query_type.value,
            "intent": route.intent.intent if route else "",
            "intent_top_sim": route.intent.top_sim if route else None,
            "characters": [rag.characters.display_name(c, answer.cutoff) for c in (route.character_ids if route else [])],
            "mode": answer.mode,
            "channels": answer.channels,
            "evidence": [
                {"id": c.chunk_id, "seq": c.sequence_end, "chapter": c.chapter_number, "type": c.content_type,
                 "channels": list(c.channels), "mention_types": list(c.mention_types)}
                for c in answer.evidence
            ],
            **gold_check(q, answer.evidence),
            "out_of_range": [c.chunk_id for c in answer.evidence if c.sequence_end > answer.cutoff],
            "neutral": answer.text.strip() == NEUTRAL_ANSWER,
            "verified": answer.verification.passed if answer.verification else None,
            "issues": answer.verification.issues if answer.verification else [],
            "answer": answer.text,
            "ms_total": round(total * 1000),
            "ms_generate": round(timed.seconds * 1000),
            "api_calls": len(calls),
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "cost_usd": estimate_cost(model, tokens_in, tokens_out) if calls else None,
        })
        print(f"  {q['id']} {q['chapter']}장 {q['question']} ({answer.query_type.value}, {total:.1f}초)", flush=True)

    summary = {
        "channels": rag.retriever.available_channels,
        "model": model,
        "questions": len(results),
        "out_of_range": sum(len(r["out_of_range"]) for r in results),
        "gold_in_evidence": f"{sum(r['gold_in_evidence'] for r in results)}/{len(results)}",
        "api_calls": sum(r["api_calls"] for r in results),
        "input_tokens": sum(r["input_tokens"] for r in results),
        "output_tokens": sum(r["output_tokens"] for r in results),
    }
    if isinstance(generator, eval_mujeong.DryRunGenerator):
        tokens_in = estimate_tokens(generator.prompts)
        tokens_out = 600 * len(generator.prompts)
        summary["dry_run"] = {
            "calls": len(generator.prompts), "input_tokens": tokens_in, "output_tokens": tokens_out,
            "cost": describe_cost(model, tokens_in, tokens_out),
        }
    return {"summary": summary, "results": results}


def refresh_gold(results: list[dict], questions: list[dict]) -> list[dict]:
    """인물 질문의 gold 포함 여부를 현재 eval/coverage_questions.json gold로 다시 판정한다(저장된 근거 seq 기준, API 없음).
    gold가 바뀌어도 답변을 다시 생성하지 않고 교차표를 맞추기 위해서다."""
    gold = {q["id"]: q["gold"] for q in questions if q["set"] == "character"}
    out = []
    for r in results:
        if r["id"] in gold:
            raw = {e["seq"] for e in r["evidence"] if e["type"] == RAW}
            found = sorted(set(gold[r["id"]]) & raw)
            r = {**r, "gold": gold[r["id"]], "gold_found": found, "gold_in_evidence": bool(found),
                 "gold_ratio": f"{len(found)}/{len(gold[r['id']])}"}
        out.append(r)
    return out


# ------------------------------------------------------------------ 채점표

def grading_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        ev = " ".join(f"{e['id']}({'+'.join(e['channels']) or '-'})" for e in r["evidence"])
        rows.append({
            "id": r["id"], "set": r["set"], "chapter": r["chapter"], "question": r["question"], "type": r["query_type"],
            "answer": r["answer"], "evidence": ev,
            "gold_in_evidence": f"{'예' if r['gold_in_evidence'] else '아니오'} ({r['gold_ratio']})",
            "judgment": "", "error_cause": "", "memo": "",
        })
    return rows


def read_grading(path: Path = GRADING) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_grading(rows: list[dict], path: Path = GRADING, force: bool = False) -> None:
    if path.exists() and not force and any(r.get("judgment") for r in read_grading(path)):
        raise SystemExit(f"판정이 적힌 채점표가 이미 있습니다: {path} (덮어쓰려면 --force)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GRADING_FIELDS)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ 집계

def _count(rows: list[dict]) -> dict:
    c = Counter(r["judgment"] for r in rows)
    return {j: c.get(j, 0) for j in JUDGMENTS}


def aggregate(results: list[dict], grading: list[dict]) -> dict:
    judged = {g["id"]: g for g in grading if g["judgment"]}
    missing = [r["id"] for r in results if r["id"] not in judged]
    bad = [g["id"] for g in judged.values() if g["judgment"] not in JUDGMENTS]
    if missing or bad:
        raise ValueError(f"판정 없음 {missing}, 알 수 없는 판정 {bad}")
    rows = [{**r, "judgment": judged[r["id"]]["judgment"], "error_cause": judged[r["id"]]["error_cause"]} for r in results]

    def group(key):
        out = {}
        for k in dict.fromkeys(r[key] for r in rows):
            out[k] = {"n": sum(r[key] == k for r in rows), **_count([r for r in rows if r[key] == k])}
        return out

    cross = {}
    for flag in (True, False):
        sub = [r for r in rows if r["gold_in_evidence"] is flag]
        cross["있음" if flag else "없음"] = {"n": len(sub), **_count(sub)}

    general = [r for r in rows if r["set"] == "general"]
    v1_cmp = [{"id": r["id"], "v1": V1.get(r["id"], ""), "v2": r["judgment"]} for r in general]
    timed = [r for r in rows if r["api_calls"]]
    n = len(timed) or 1
    costs = [r["cost_usd"] for r in timed if r["cost_usd"] is not None]
    return {
        "n": len(rows),
        "total": _count(rows),
        "by_set": group("set"),
        "by_type": group("query_type"),
        "cross": cross,
        "causes": dict(Counter(r["error_cause"] or "(빈칸)" for r in rows if r["judgment"] != "정답")),
        "v1": {"v1": _count([{"judgment": V1[r["id"]]} for r in general if r["id"] in V1]), "v2": _count(general)},
        "v1_rows": v1_cmp,
        "wrong": [{k: r[k] for k in ("id", "chapter", "question", "query_type", "error_cause")} for r in rows if r["judgment"] == "오답"],
        "time": {
            "ms_total": round(sum(r["ms_total"] for r in timed) / n),
            "ms_generate": round(sum(r["ms_generate"] for r in timed) / n),
            "ms_total_max": max((r["ms_total"] for r in timed), default=0),
            "input_tokens": round(sum(r["input_tokens"] for r in timed) / n),
            "output_tokens": round(sum(r["output_tokens"] for r in timed) / n),
            "api_calls": sum(r["api_calls"] for r in timed),
            "cost_usd": sum(costs) / len(costs) if costs else None,
            "cost_total": sum(costs) if costs else None,
        },
        "rows": rows,
    }


def _row(label: str, c: dict) -> str:
    n = c.get("n", sum(c[j] for j in JUDGMENTS))
    rate = f"{c['정답'] / n:.2f}" if n else "-"
    return f"| {label} | {n} | {c['정답']} | {c['부분']} | {c['못 함']} | {c['오답']} | {rate} |"


def index_costs() -> list[tuple[str, str, float | None]]:
    return [(name, f"{i:,} / {o:,}", estimate_cost(model, i, o)) for name, model, i, o in INDEX_RUNS]


def markdown(s: dict, summary: dict) -> str:
    head = "| 구분 | 문항 | 정답 | 부분 | 못 함 | 오답 | 정답률 |\n|---|---|---|---|---|---|---|"
    lines = [
        "# 답변 정답률 (서비스 성능)", "",
        f"『무정』 31문항(일반 16 + 인물 15), 검색 {' + '.join(summary['channels'])} + 사전, 답변 {summary['model']}. "
        "채점: 원문 대조(정답/부분/못 함/오답), 사용자 확인.", "",
        "## 전체·세트별", "", head, _row("전체", {"n": s["n"], **s["total"]}),
    ]
    names = {"general": "일반 질문 (v1과 같은 16개)", "character": "인물 질문 (coverage 15개)"}
    lines += [_row(names.get(k, k), v) for k, v in s["by_set"].items()]
    lines += ["", "## 유형별", "", head] + [_row(k, v) for k, v in s["by_type"].items()]
    lines += [
        "", "## 정답 근거가 LLM 입력에 있었는가 × 판정", "",
        "일반 질문은 기대 용어가 근거에 모두 있는가, 인물 질문은 gold 문단이 하나라도 근거(앞뒤 문단 포함)에 있는가.", "",
        head.replace("구분", "정답 근거"),
    ] + [_row(k, v) for k, v in s["cross"].items()]
    lines += ["", "## 정답이 아닌 문항의 원인", "", "| 원인 | 건수 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(s["causes"].items(), key=lambda x: -x[1])]
    lines += ["", "## 오답(지어낸·틀린 답)", ""]
    lines += [f"- {w['id']} ({w['chapter']}장, {w['query_type']}) {w['question']} — {w['error_cause']}" for w in s["wrong"]] or ["- 없음"]
    v1, v2 = s["v1"]["v1"], s["v1"]["v2"]
    lines += [
        "", "## 개편 전(v1)과 비교 — 일반 질문 16개", "",
        "v1: 문자 n-gram + BM25, 인물 사전 없음(docs/무정_테스트_보고서.md). v1에는 '오답' 구분이 없었다(지어낸 답 0).", "",
        head.replace("구분", "버전"), _row("v1", v1), _row("v2", v2), "",
        "| ID | v1 | v2 |", "|---|---|---|",
    ] + [f"| {r['id']} | {r['v1']} | {r['v2']} |" for r in s["v1_rows"]]
    t = s["time"]
    cost = f"${t['cost_usd']:.4f}" if t["cost_usd"] is not None else "단가 미입력"
    total = f"${t['cost_total']:.3f}" if t["cost_total"] is not None else "-"
    lines += [
        "", "## 질문당 시간·토큰·비용", "",
        "| 항목 | 값 |", "|---|---|",
        f"| 평균 응답 시간 (전체) | {t['ms_total']:,} ms (최대 {t['ms_total_max']:,} ms) |",
        f"| 그중 답변 생성(Claude) | {t['ms_generate']:,} ms |",
        f"| 그중 의도 분류·검색·검증 | {t['ms_total'] - t['ms_generate']:,} ms |",
        f"| 평균 입력 / 출력 토큰 | {t['input_tokens']:,} / {t['output_tokens']:,} |",
        f"| 평균 비용 | {cost} (31문항 합계 {total}, API {t['api_calls']}회, 재생성 포함) |",
        "", "## 색인(사전 준비) 비용 — 작품당 한 번", "",
        "| 작업 | 입력 / 출력 토큰 | 비용 |", "|---|---|---|",
    ]
    for name, tokens, c in index_costs():
        lines.append(f"| {name} | {tokens} | {'$%.4f' % c if c is not None else '-'} |")
    total_idx = sum(c for _, _, c in index_costs() if c is not None)
    lines += [f"| 합계 | | ${total_idx:.3f} |", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="답변 정답률 평가 (31문항)")
    p.add_argument("--dry-run", action="store_true", help="Claude를 부르지 않고 예상 토큰·비용만")
    p.add_argument("--report", action="store_true", help="채점표를 집계해 docs/평가_답변.md (API 없음)")
    p.add_argument("--force", action="store_true", help="판정이 적힌 채점표도 덮어쓴다")
    p.add_argument("--model", help="답변 모델 (기본: llm.DEFAULT_MODEL)")
    args = p.parse_args()
    from spoiler_rag.llm import DEFAULT_MODEL

    model = args.model or DEFAULT_MODEL

    if args.report:
        report = json.loads(OUTPUT.read_text(encoding="utf-8"))
        s = aggregate(refresh_gold(report["results"], load_questions()), read_grading())
        text = markdown(s, report["summary"])
        REPORT.parent.mkdir(exist_ok=True)
        REPORT.write_text(text, encoding="utf-8")
        print(text)
        print(f"보고서: {REPORT}")
        return

    questions = load_questions()
    recorder = None
    if args.dry_run:
        generator = eval_mujeong.DryRunGenerator()
    else:
        from spoiler_rag.llm import try_create_claude

        generator, reason = try_create_claude(model, usage=UsageLogger(USAGE_LOG_PATH))
        if generator is None:
            raise SystemExit(reason)
        recorder = eval_mujeong.UsageRecorder(generator.client.messages)
        generator.client.messages = recorder
    if not args.dry_run and GRADING.exists() and not args.force and any(r.get("judgment") for r in read_grading()):
        raise SystemExit(f"판정이 적힌 채점표가 이미 있습니다: {GRADING} (덮어쓰려면 --force)")

    report = evaluate(questions, generator, dense=True, recorder=recorder, model=model)
    s = report["summary"]
    print(f"\n문항 {s['questions']}개 · 범위 밖 근거 {s['out_of_range']} · 정답 근거 포함 {s['gold_in_evidence']}")
    if "dry_run" in s:
        d = s["dry_run"]
        print(f"[dry-run] 답변 생성 {d['calls']}회 · 입력 약 {d['input_tokens']:,} / 출력 약 {d['output_tokens']:,} 토큰 (재생성 별도) · {d['cost']}")
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_grading(grading_rows(report["results"]), force=args.force)
    print(f"API {s['api_calls']}회 · 입력 {s['input_tokens']:,} / 출력 {s['output_tokens']:,} 토큰 · {describe_cost(model, s['input_tokens'], s['output_tokens'])}")
    print(f"결과: {OUTPUT}\n채점표: {GRADING}")


if __name__ == "__main__":
    main()
