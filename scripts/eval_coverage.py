"""인물 질문 coverage 평가 (CLAUDE.md §8.2, §8.3). 사전이 기본 RAG의 누락을 얼마나 메우는가.

    .\\.conda\\python.exe scripts\\eval_coverage.py              # BM25 + 사전 (API 없음)
    .\\.conda\\python.exe scripts\\eval_coverage.py --dense      # dense + BM25 + 사전 (질문 임베딩 API, 소액)
    .\\.conda\\python.exe scripts\\eval_coverage.py --dense --report   # docs/평가_coverage_<모드>.md 표도

문항: eval/coverage_questions.json (gold = 사람이 원문을 읽고 정한 정답 문단 seq. 추출기 출력은 쓰지 않는다).

구성 (같은 사전, `config.MENTION_TYPES`만 바꾼다):
    A  dense + BM25 (사전 없음). 사전 몫만큼 RRF 문단을 더 받아 같은 예산으로 비교한다.
    B  A + 사전 (name)
    C  B + pronoun·description (기본값)
    D  C + omitted

단계별 지표:
    후보   사전 후보 집합(확장 전)의 gold recall과 후보 문단 수 (A는 없음)
    근거   LLM에 줄 원문 문단(앞뒤 문단 붙이기 전, 관련도 순)의 coverage와 MRR(첫 gold의 1/순위)
    입력   같은 장 앞뒤 ±1문단을 붙인 뒤의 coverage와 문단 수 (잡음 증가)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spoiler_rag import config  # noqa: E402
from spoiler_rag.answer import SpoilerSafeRAG  # noqa: E402
from spoiler_rag.config import DATA_DIR, LOG_PATH, USAGE_LOG_PATH, paths_for  # noqa: E402
from spoiler_rag.index import DenseSource  # noqa: E402
from spoiler_rag.models import RAW, Chunk  # noqa: E402
from spoiler_rag.router import QueryType  # noqa: E402
from spoiler_rag.usage import UsageLogger  # noqa: E402

NOVEL = DATA_DIR / "novels" / "mujeong"
DERIVED = DATA_DIR / "derived" / "mujeong"
QUESTIONS_PATH = ROOT / "eval" / "coverage_questions.json"

CONFIGS = {
    "A": (),
    "B": ("name",),
    "C": ("name", "pronoun", "description"),
    "D": ("name", "pronoun", "description", "omitted"),
}


def load_questions(path: Path = QUESTIONS_PATH) -> tuple[str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("status", ""), data["questions"]


def paragraph_budget(qtype: QueryType) -> int:
    """구성 A가 받을 RRF 문단 수 = 그 유형에서 시스템이 받는 원문 문단 수(사전 + RRF)."""
    lim = config.EVIDENCE_LIMITS
    return {
        QueryType.CHAR_DETAIL: lim["detail_dict"] + lim["detail_rrf"],
        QueryType.CHAR_ACTIVITY: lim["activity_dict"] + lim["activity_rrf"],
        QueryType.RELATION: lim["relation_dict"] + lim["relation_rrf"],
        QueryType.FIRST: 1 + lim["first_rrf"],
    }.get(qtype, lim["fact_rrf"])


def seqs_of(chunks: list[Chunk]) -> list[int]:
    out: list[int] = []
    for c in chunks:
        if c.content_type == RAW and c.sequence_end not in out:
            out.append(c.sequence_end)
    return out


def expand(rag: SpoilerSafeRAG, chunks: list[Chunk], cutoff: int, window: int) -> list[int]:
    seen = seqs_of(chunks)
    for c in list(chunks):
        if c.content_type == RAW:
            for n in rag.retriever.neighbors(c, cutoff, window):
                if n.sequence_end not in seen:
                    seen.append(n.sequence_end)
    return seen


def metrics(gold: set[int], ranked: list[int]) -> tuple[float, float]:
    found = gold & set(ranked)
    rank = next((i for i, s in enumerate(ranked, 1) if s in gold), None)
    return len(found) / len(gold), (1 / rank if rank else 0.0)


def candidate_seqs(rag: SpoilerSafeRAG, qtype: QueryType, ids: list[str], cutoff: int) -> list[int]:
    """사전 후보 집합(확장 전). 관계·첫 만남은 공동 등장 문단, 그 밖은 인물(들)의 등장 문단."""
    chars = rag.characters
    if not ids:
        return []
    if qtype in (QueryType.RELATION, QueryType.FIRST) and len(ids) > 1:
        return chars.co_paragraphs(ids[:2], cutoff)
    if qtype is QueryType.CHAR_ACTIVITY:
        return chars.paragraphs_of(ids[:1], cutoff)
    return chars.paragraphs_of(ids, cutoff)


def evaluate(dense: bool = False, questions: list[dict] | None = None) -> dict:
    if questions is None:
        _, questions = load_questions()
    questions = [q for q in questions if q.get("gold")]
    dense_source = DenseSource.openai(paths_for(NOVEL).chroma_dir, usage=UsageLogger(USAGE_LOG_PATH)) if dense else None
    rag = SpoilerSafeRAG.build(NOVEL, DERIVED / "characters.json", summaries_path=DERIVED / "summaries.json", dense=dense_source)
    if dense and rag.retriever.dense is None:
        raise SystemExit(f"신경망 임베딩을 쓸 수 없습니다: {rag.retriever.dense_note}")

    saved_types, saved_window = config.MENTION_TYPES, config.CONTEXT_WINDOW
    rows = []
    try:
        for q in questions:
            cutoff = rag.progress_for(1, q["chapter"]).current_sequence
            gold = {s for s in q["gold"] if s <= cutoff}
            if len(gold) != len(q["gold"]):
                raise ValueError(f"{q['id']}: gold에 읽은 범위 밖 문단이 있습니다")
            config.MENTION_TYPES = CONFIGS["C"]
            route = rag.router.route(q["question"], cutoff)  # 이름 인식은 type=name 표기만 쓰므로 구성과 무관
            row = {
                "id": q["id"], "scenario": q.get("scenario", ""), "chapter": q["chapter"], "question": q["question"],
                "query_type": route.qtype.value, "characters": route.character_ids, "gold": sorted(gold),
                # gold 문단에서 그 인물이 사전에 어떤 type으로 기록됐는지 (B→C 차이 해석용)
                "gold_types": {
                    s: sorted({m.type for m in rag.characters.mentions_in(s, route.character_ids, cutoff, config.ALL_MENTION_TYPES)})
                    for s in sorted(gold)
                },
                "configs": {},
            }
            for name, types in CONFIGS.items():
                config.MENTION_TYPES = types
                config.CONTEXT_WINDOW = 0
                if name == "A":
                    cands: list[int] = []
                    evidence = rag.retriever.hybrid(q["question"], cutoff, paragraph_budget(route.qtype))
                else:
                    cands = candidate_seqs(rag, route.qtype, route.character_ids, cutoff)
                    evidence = rag.gather(q["question"], cutoff, route)
                ranked = seqs_of(evidence)
                cov, mrr = metrics(gold, ranked)
                inputs = expand(rag, evidence, cutoff, saved_window)
                row["configs"][name] = {
                    "candidates": len(cands),
                    "candidate_recall": len(gold & set(cands)) / len(gold) if name != "A" else None,
                    "evidence": ranked, "coverage": cov, "mrr": mrr,
                    "input": len(inputs), "input_coverage": len(gold & set(inputs)) / len(gold),
                }
            rows.append(row)
            print(f"  {q['id']} {q['chapter']}장 {q['question']} ({route.qtype.value})", flush=True)
    finally:
        config.MENTION_TYPES, config.CONTEXT_WINDOW = saved_types, saved_window

    summary = {"channels": rag.retriever.available_channels, "questions": len(rows), "configs": {}}
    for name in CONFIGS:
        cs = [r["configs"][name] for r in rows]
        n = len(cs) or 1
        summary["configs"][name] = {
            "candidate_recall": None if name == "A" else round(sum(c["candidate_recall"] for c in cs) / n, 3),
            "candidates": round(sum(c["candidates"] for c in cs) / n, 1),
            "coverage": round(sum(c["coverage"] for c in cs) / n, 3),
            "mrr": round(sum(c["mrr"] for c in cs) / n, 3),
            "input_coverage": round(sum(c["input_coverage"] for c in cs) / n, 3),
            "input": round(sum(c["input"] for c in cs) / n, 1),
        }
    return {"summary": summary, "results": rows}


def markdown_report(report: dict, mode: str) -> str:
    s = report["summary"]
    lines = [f"# 인물 질문 coverage (§8.2) — {mode}", "", f"검색 채널: {' + '.join(s['channels'])} · 문항 {s['questions']}개", ""]
    lines += ["| 구성 | 사전 후보 recall | 후보 문단 수 | 근거 coverage | MRR | 입력 coverage | 입력 문단 수 |", "|---|---|---|---|---|---|---|"]
    for name, c in s["configs"].items():
        rec = "-" if c["candidate_recall"] is None else f"{c['candidate_recall']:.3f}"
        lines.append(f"| {name} | {rec} | {c['candidates']} | {c['coverage']:.3f} | {c['mrr']:.3f} | {c['input_coverage']:.3f} | {c['input']} |")
    lines += ["", "## 문항별 근거 coverage", "", "| ID | 장 | 질문 | 유형 | gold (사전 type) | A | B | C | D |", "|---|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        gold = ", ".join(f"{s}({'/'.join(t) or '-'})" for s, t in r["gold_types"].items())
        cells = " | ".join(f"{r['configs'][n]['coverage']:.2f}" for n in CONFIGS)
        lines.append(f"| {r['id']} | {r['chapter']} | {r['question']} | {r['query_type']} | {gold} | {cells} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="인물 질문 coverage 평가 (§8.2)")
    p.add_argument("--dense", action="store_true", help="신경망 임베딩 채널 사용 (질문 임베딩 API)")
    p.add_argument("--report", action="store_true", help="docs/평가_coverage_<모드>.md 표도 쓴다")
    args = p.parse_args()
    status, questions = load_questions()
    if status != "confirmed":
        print(f"주의: 문항 상태가 '{status}'입니다(사용자 확인 전).")
    if not any(q.get("gold") for q in questions):
        sys.exit("gold가 채워진 문항이 없습니다.")
    report = evaluate(args.dense, questions)
    mode = "dense" if args.dense else "bm25"
    output = LOG_PATH.parent / f"eval_coverage_{mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    for name, c in report["summary"]["configs"].items():
        rec = "-" if c["candidate_recall"] is None else f"{c['candidate_recall']:.3f}"
        print(f"{name}: 후보 recall {rec} ({c['candidates']}개) · 근거 coverage {c['coverage']:.3f} · MRR {c['mrr']:.3f} · 입력 coverage {c['input_coverage']:.3f} ({c['input']}문단)")
    if args.report:
        doc = ROOT / "docs" / f"평가_coverage_{mode}.md"
        doc.write_text(markdown_report(report, mode), encoding="utf-8")
        print(f"보고서: {doc}")
    print(f"결과: {output}")


if __name__ == "__main__":
    main()
