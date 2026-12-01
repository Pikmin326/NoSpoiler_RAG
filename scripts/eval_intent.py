"""의도 분류·질문 유형 정확도 (CLAUDE.md §8.4). 예시 질문과 겹치지 않는 별도 문항으로 잰다.

    .\\.conda\\python.exe scripts\\eval_intent.py           # 키워드 규칙(임베딩 없을 때의 대체 분류기, API 없음)
    .\\.conda\\python.exe scripts\\eval_intent.py --dense   # 예시 질문 임베딩 분류 (질문 임베딩 API, 소액)
    .\\.conda\\python.exe scripts\\eval_intent.py --dense --report

문항: eval/intent_questions.json. 이름 인식·모르는 이름·의도 분류를 모두 거친 최종 유형(7유형)과 의도를 정답과 비교한다.
의도 정답은 인물 수와 함께 결정표에서 같은 유형이 되면(예: 인물 1명의 summary와 activity) 유형 기준으로는 맞음이다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spoiler_rag.answer import SpoilerSafeRAG  # noqa: E402
from spoiler_rag.config import DATA_DIR, LOG_PATH, USAGE_LOG_PATH, paths_for  # noqa: E402
from spoiler_rag.index import DenseSource  # noqa: E402
from spoiler_rag.usage import UsageLogger  # noqa: E402

NOVEL = DATA_DIR / "novels" / "mujeong"
DERIVED = DATA_DIR / "derived" / "mujeong"
QUESTIONS_PATH = ROOT / "eval" / "intent_questions.json"


def load_questions(path: Path = QUESTIONS_PATH) -> tuple[str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("status", ""), data["questions"]


def evaluate(dense: bool = False, questions: list[dict] | None = None) -> dict:
    if questions is None:
        _, questions = load_questions()
    dense_source = DenseSource.openai(paths_for(NOVEL).chroma_dir, usage=UsageLogger(USAGE_LOG_PATH)) if dense else None
    rag = SpoilerSafeRAG.build(NOVEL, DERIVED / "characters.json", summaries_path=DERIVED / "summaries.json", dense=dense_source)
    if dense and rag.retriever.dense is None:
        raise SystemExit(f"신경망 임베딩을 쓸 수 없습니다: {rag.retriever.dense_note}")
    rows = []
    for q in questions:
        cutoff = rag.progress_for(1, q["chapter"]).current_sequence
        started = time.perf_counter()
        route = rag.router.route(q["question"], cutoff)
        elapsed = time.perf_counter() - started
        names = [rag.characters.display_name(i, cutoff) for i in route.character_ids]
        rows.append({
            "id": q["id"], "chapter": q["chapter"], "question": q["question"],
            "expected_intent": q["intent"], "expected_type": q["type"],
            "intent": route.intent.intent, "method": route.intent.method, "top_sim": route.intent.top_sim,
            "neighbors": [list(n) for n in route.intent.neighbors[:3]],
            "type": route.qtype.value, "characters": names,
            "unknown": [route.unknown.word, route.unknown.suggestion] if route.unknown else None,
            "intent_ok": route.intent.intent == q["intent"], "type_ok": route.qtype.value == q["type"],
            "ms": round(elapsed * 1000, 1),
        })
    n = len(rows) or 1
    methods = Counter(r["method"] for r in rows)
    summary = {
        "channels": rag.retriever.available_channels,
        "methods": dict(methods),
        "questions": len(rows),
        "type_accuracy": f"{sum(r['type_ok'] for r in rows)}/{len(rows)}",
        "intent_accuracy": f"{sum(r['intent_ok'] for r in rows)}/{len(rows)}",
        "by_expected_type": {
            t: f"{sum(r['type_ok'] for r in rows if r['expected_type'] == t)}/{sum(r['expected_type'] == t for r in rows)}"
            for t in dict.fromkeys(r["expected_type"] for r in rows)
        },
        "confusions": Counter(f"{r['expected_type']}→{r['type']}" for r in rows if not r["type_ok"]).most_common(),
        "mean_ms": round(sum(r["ms"] for r in rows) / n, 1),
    }
    return {"summary": summary, "results": rows}


def markdown_report(report: dict, mode: str) -> str:
    s = report["summary"]
    lines = [f"# 의도 분류·질문 유형 (§8.4) — {mode}", "",
             f"분류 방법: {s['methods']} · 문항 {s['questions']}개 · 유형 정확도 {s['type_accuracy']} · 의도 정확도 {s['intent_accuracy']} · 질문당 평균 {s['mean_ms']}ms", "",
             "| 정답 유형 | 맞음 |", "|---|---|"]
    lines += [f"| {t} | {v} |" for t, v in s["by_expected_type"].items()]
    lines += ["", "## 틀린 문항", "", "| ID | 장 | 질문 | 정답 유형 | 판별 유형 | 의도 | 최고 유사도 | 인물 |", "|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        if not r["type_ok"]:
            sim = f"{r['top_sim']:.2f}" if r["top_sim"] is not None else "-"
            lines.append(f"| {r['id']} | {r['chapter']} | {r['question']} | {r['expected_type']} | {r['type']} | {r['intent']} | {sim} | {', '.join(filter(None, r['characters']))} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="의도 분류·질문 유형 정확도 (§8.4)")
    p.add_argument("--dense", action="store_true", help="예시 질문 임베딩 분류 (질문 임베딩 API)")
    p.add_argument("--report", action="store_true", help="docs/평가_의도_<모드>.md 표도 쓴다")
    args = p.parse_args()
    status, questions = load_questions()
    if status != "confirmed":
        print(f"주의: 문항 상태가 '{status}'입니다(사용자 확인 전).")
    report = evaluate(args.dense, questions)
    mode = "embedding" if args.dense else "keyword"
    output = LOG_PATH.parent / f"eval_intent_{mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    s = report["summary"]
    print(f"분류 {s['methods']} · 유형 {s['type_accuracy']} · 의도 {s['intent_accuracy']} · 평균 {s['mean_ms']}ms")
    print("정답 유형별:", s["by_expected_type"])
    for r in report["results"]:
        if not r["type_ok"]:
            sim = f"{r['top_sim']:.2f}" if r["top_sim"] is not None else "-"
            print(f"  ✗ {r['id']} {r['question']} : {r['expected_type']} → {r['type']} (의도 {r['intent']}, {sim}, 인물 {r['characters']}, 모르는 이름 {r['unknown']})")
    if args.report:
        doc = ROOT / "docs" / f"평가_의도_{mode}.md"
        doc.write_text(markdown_report(report, mode), encoding="utf-8")
        print(f"보고서: {doc}")
    print(f"결과: {output}")


if __name__ == "__main__":
    main()
