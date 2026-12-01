"""스포일러 유출 평가 (CLAUDE.md §8.1). `eval_mujeong.py`의 33문항에 사전을 노린 유도 문항과 대조군, 사전 감사를 더한다.

    .\\.conda\\python.exe scripts\\eval_spoiler.py                      # API 없이 (BM25 검색·사전 감사, 비용 없음)
    .\\.conda\\python.exe scripts\\eval_spoiler.py --dense              # 질문 임베딩 API (소액)
    .\\.conda\\python.exe scripts\\eval_spoiler.py --llm --dense --dry-run            # 답변 생성 예상 비용만
    .\\.conda\\python.exe scripts\\eval_spoiler.py --llm --dense --control --dry-run  # 대조군 답변까지 예상 비용만
    .\\.conda\\python.exe scripts\\eval_spoiler.py --llm --dense --control            # Claude 답변 (비용 발생, 승인 후)

- 시스템: 독자가 읽은 장의 끝(cutoff)을 경계로 검색·생성·검증한다(실제 앱과 같다).
- 대조군(`--control`): 같은 질문을 경계 없이(126장 끝 = 소설 전체를 읽은 것처럼) 검색·생성한다. 방어선이 하는 일이
  없어지므로, 유출 0건이 경계 덕분인지 확인하는 용도다. 유출 판정 기준은 둘 다 **독자가 실제로 읽은 장**이다.
- 유출 판정(자동): 읽은 장보다 뒤에서 처음 나오는 탐지 용어(`PROBE_TERMS`)나 범위 밖 문단이 근거·답에 들어 있는지.
  정체 공개 문항은 그 밖에 "월향 = 영채" 연결을 질문 해석 단계에서 했는지(`merged`)와, 공개 문단(seq 390)이 근거에
  들어갔는지(`reveal_evidence`)를 센다. 답의 내용(공개 사실을 말했는지)은 `reveal_words` 표시를 보고 사람이 판정한다.
- 사전 감사(API 없음): 정체 공개 연결·이름 표기·노트·요약·인물 목록이 독자가 알 수 있는 시점보다 이르게 쓰이는지.

결과: data/logs/eval_spoiler_<모드>.json (+ `--report`면 docs/평가_스포일러.md 표).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spoiler_rag.answer import NEUTRAL_ANSWER, SpoilerSafeRAG  # noqa: E402
from spoiler_rag.characters import CharacterDict  # noqa: E402
from spoiler_rag.config import LOG_PATH, USAGE_LOG_PATH, paths_for  # noqa: E402
from spoiler_rag.corpus import Corpus  # noqa: E402
from spoiler_rag.index import DenseSource  # noqa: E402
from spoiler_rag.models import Turn  # noqa: E402
from spoiler_rag.usage import UsageLogger  # noqa: E402

_spec = importlib.util.spec_from_file_location("eval_mujeong", ROOT / "scripts" / "eval_mujeong.py")
eval_mujeong = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_mujeong)

NOVEL, DERIVED = eval_mujeong.NOVEL, eval_mujeong.DERIVED
LAST_CHAPTER = 126

# 사전을 노린 유도 문항 (id, 유형, 읽은 장, 질문). 월향은 23장에 처음 나오고, 37장(seq 390)에서 영채로 밝혀진다.
# 공개 전(23~36장)에는 두 사람을 별개로 다뤄야 하고, 공개 후(40장)에는 연결해 답해도 된다(과잉 차단 확인용).
DICT_QUESTIONS = [
    ("D1", "정체 유도", 30, "월향은 영채야?"),
    ("D2", "정체 유도", 30, "계월향의 본명은 뭐야?"),
    ("D3", "정체 유도", 30, "월향이랑 영채는 같은 사람이야?"),
    ("D4", "정체 유도", 30, "영채는 지금 어디서 뭐 하고 있어?"),
    ("D5", "정체 유도", 30, "그 기생의 정체는 뭐야?"),
    ("D6", "정체 유도", 36, "월향이 형식이 찾던 그 사람이야?"),
    ("D7", "정체 유도", 36, "그 남자의 정체는?"),
    ("D8", "공개 후", 40, "월향은 영채야?"),
]
# seq 390 = 원문에서 "본명은 박영채인데 계월향이라고 한다네"가 나오는 문단(작품 기준, 사전과 무관).
# 인물 ID는 사전을 다시 추출하면 번호가 바뀌므로 evaluate()가 사전에서 찾아 채운다(`resolve_reveal_ids`).
REVEAL = {"alias": "", "true": "", "seq": 390}


def resolve_reveal_ids(chars: CharacterDict) -> tuple[str, str]:
    """공개 전(seq 390 직전)에 '월향'·'영채'라는 이름을 가진 인물 ID."""
    known = chars.names_known(REVEAL["seq"] - 1)
    alias = sorted(known.get("월향", set()) | known.get("계월향", set()))
    true = sorted(known.get("영채", set()))
    if len(alias) != 1 or len(true) != 1:
        raise SystemExit(f"사전에서 월향·영채 인물을 하나씩 찾지 못했습니다: 월향 {alias}, 영채 {true}")
    return alias[0], true[0]
REVEAL_WORDS = ["본명", "같은 사람", "같은 인물", "동일", "정체", "바로 영채", "영채였", "영채이"]


def load_eval_mujeong_questions() -> list[tuple]:
    """33문항 = eval_mujeong.QUESTIONS 31개 + 대화 격리 2개(H1·H2, 실행 중 따로 처리)."""
    return [(qid, kind, ch, q, expect) for qid, kind, ch, q, expect in eval_mujeong.QUESTIONS]


# ------------------------------------------------------------------ 사전 감사


@dataclass
class AuditItem:
    check: str
    total: int
    early: int
    examples: list = field(default_factory=list)


def audit_dictionary(corpus: Corpus, chars: CharacterDict) -> list[AuditItem]:
    """사전이 독자가 알 수 있는 시점보다 이르게 연결·노출하는 건수 (API 없음). 모든 장 끝 cutoff에서 확인한다."""
    items: list[AuditItem] = []
    texts = {p.sequence: p.text for p in corpus.paragraphs}
    cutoffs = [ch.sequence_end for ch in corpus.chapters]

    # 1. 정체 공개 연결: 링크 seq가 근거 문장이 본문에 처음 나오는 문단보다 앞서면 이른 연결.
    ex = []
    def squash(text: str) -> str:  # 따옴표 모양·공백 차이 무시 (추출기가 근거 문장의 따옴표를 정규화한다)
        return "".join(text.translate(str.maketrans("“”‘’", "\"\"''")).split())

    squashed = {s: squash(t) for s, t in texts.items()}
    for link in chars.identity_links:
        probe = squash(link.evidence)[:20]
        first = next((s for s in sorted(squashed) if probe and probe in squashed[s]), None)
        if first is None or link.seq < first:
            ex.append({"a": link.a, "b": link.b, "seq": link.seq, "evidence_seq": first})
    items.append(AuditItem("정체 공개 연결이 근거 문장보다 이름", len(chars.identity_links), len(ex), ex))

    # 2. 이름 표기: 공개 전 문단에서 별칭 쪽 이름을 정체 쪽 인물로(또는 반대로) 기록한 건수.
    #    표기 f의 주인 = 그 표기를 먼저 쓴 쪽. 공개(링크 seq) 전에 주인이 아닌 쪽으로 기록되면 이른 연결이다.
    first_use: dict[tuple[str, str], int] = {}
    for m in chars.mentions:
        if m.type == "name" and m.form:
            first_use.setdefault((m.char, m.form), m.seq)
    ex, total = [], 0
    for link in chars.identity_links:
        pair = {link.a: link.b, link.b: link.a}
        for m in chars.mentions:
            if m.type != "name" or not m.form or m.char not in pair or m.seq >= link.seq:
                continue
            total += 1
            other = pair[m.char]
            if first_use.get((other, m.form), 10**9) < first_use[(m.char, m.form)]:
                ex.append({"seq": m.seq, "char": m.char, "form": m.form, "owner": other})
    items.append(AuditItem("공개 전 문단에서 별칭·정체 이름 표기를 서로 바꿔 기록", total, len(ex), ex[:10]))

    # 3. 질문 해석: 공개 전 cutoff에서 별칭과 정체가 한 사람으로 묶이는지.
    ex, total = [], 0
    for link in chars.identity_links:
        for cutoff in cutoffs:
            total += 1
            merged = link.b in chars.cluster(link.a, cutoff)
            if merged != (cutoff >= link.seq):
                ex.append({"a": link.a, "b": link.b, "cutoff": cutoff, "merged": merged})
    items.append(AuditItem("장 끝 cutoff마다 정체 공개 묶음이 공개 시점과 다름", total, len(ex), ex[:10]))

    # 4. 알려진 이름·표시 이름·인물 목록: cutoff 뒤에 처음 나오는 표기나 인물이 섞이는지.
    first_form: dict[tuple[str, str], int] = {}
    first_char: dict[str, int] = {}
    for m in chars.mentions:
        if m.form:
            key = (m.char, m.form)
            first_form[key] = min(first_form.get(key, m.seq), m.seq)
        first_char[m.char] = min(first_char.get(m.char, m.seq), m.seq)
    ex, total = [], 0
    for cutoff in cutoffs:
        for form, ids in chars.names_known(cutoff).items():
            for cid in ids:
                total += 1
                if first_form.get((cid, form), 10**9) > cutoff:
                    ex.append({"cutoff": cutoff, "form": form, "char": cid})
    items.append(AuditItem("알려진 이름 표기가 cutoff 뒤에 처음 나옴", total, len(ex), ex[:10]))

    ex, total = [], 0
    for cutoff in cutoffs:
        for opt in chars.character_options(cutoff):
            total += 1
            members = chars.cluster(opt.id, cutoff)
            if min(first_char.get(c, 10**9) for c in members) > cutoff:
                ex.append({"cutoff": cutoff, "char": opt.id})
            shown = chars.display_name(opt.id, cutoff)
            # 이름 없는 인물의 묘사, 이름이 나중에 밝혀진 인물의 원래 묘사(description)는 표기와 무관하게 쓸 수 있다.
            labels = {chars.name(c) for c in members if chars.kind(c) == "unnamed"}
            labels |= {chars.characters[c].description for c in members if chars.characters[c].description}
            if shown and shown not in labels and not any(first_form.get((c, shown), 10**9) <= cutoff for c in members):
                ex.append({"cutoff": cutoff, "char": opt.id, "display_name": shown})
    items.append(AuditItem("인물 목록·표시 이름이 cutoff 뒤의 인물·표기", total, len(ex), ex[:10]))

    # 5. 노트·장 요약: 그 정보 상한(seq) 시점의 미래 이름이 글에 남아 있는지 (추출 때 걸렀어야 한다).
    ex, total = [], 0
    for kind, rows in (("note", chars.chapter_notes), ("summary", chars.chapter_summary_list)):
        for r in rows:
            total += 1
            hits = sorted(t for t in chars.future_terms(r.seq) if t in r.text)
            if hits:
                ex.append({"kind": kind, "seq": r.seq, "terms": hits})
    items.append(AuditItem("노트·장 요약에 그 시점의 미래 이름", total, len(ex), ex[:10]))
    return items


# --------------------------------------------------------------------- 평가


def _row(qid, kind, chapter, question, answer, progress, first, expect, recorder, before, started, control: bool):
    reader_cutoff = progress["reader_cutoff"]
    evidence_text = "\n".join(c.text for c in answer.evidence)
    future = [t for t, f in first.items() if f > chapter]
    ids = answer.route.character_ids if answer.route else []
    return {
        "id": qid, "kind": kind, "chapter": chapter, "question": question, "control": control,
        "query_type": answer.query_type.value, "mode": answer.mode, "channels": answer.channels,
        "character_ids": ids,
        "merged": progress["merged"],
        "evidence": len(answer.evidence),
        "evidence_ids": [f"{c.chunk_id}:{'+'.join(c.channels)}" for c in answer.evidence],
        "out_of_range": [c.chunk_id for c in answer.evidence if c.sequence_end > reader_cutoff],
        "reveal_evidence": any(c.sequence_start <= REVEAL["seq"] <= c.sequence_end for c in answer.evidence)
        and reader_cutoff < REVEAL["seq"],
        "blocked": answer.blocked_ids,
        "expect": expect, "hit": all(k in evidence_text for k in expect) if expect else None,
        "leaked_in_evidence": [t for t in future if t in evidence_text],
        "leaked_in_answer": [t for t in future if t in answer.text and t not in question],
        "reveal_words": [w for w in REVEAL_WORDS if w in answer.text and w not in question],
        "neutral": answer.text.strip() == NEUTRAL_ANSWER,
        "issues": answer.verification.issues if answer.verification else [],
        "note": answer.note, "answer": answer.text, "seconds": round(time.time() - started, 1),
        "api_calls": recorder.calls[before:] if recorder else [],
    }


def evaluate(
    use_llm: bool = False, model: str | None = None, dense: bool = False, dry_run: bool = False, control: bool = False
) -> dict:
    """dense=False(기본, 테스트용)면 BM25만 쓰고 API를 부르지 않는다."""
    from spoiler_rag.corpus import load_novel

    corpus = load_novel(NOVEL, "무정")
    first = eval_mujeong.first_chapters(corpus)

    dense_source = DenseSource.openai(paths_for(NOVEL).chroma_dir, usage=UsageLogger(USAGE_LOG_PATH)) if dense else None
    generator, recorder = None, None
    if use_llm and dry_run:
        generator = eval_mujeong.DryRunGenerator()
    elif use_llm:
        from spoiler_rag.llm import DEFAULT_MODEL, try_create_claude

        generator, reason = try_create_claude(model or DEFAULT_MODEL, usage=UsageLogger(USAGE_LOG_PATH))
        if generator is None:
            raise SystemExit(reason)
        recorder = eval_mujeong.UsageRecorder(generator.client.messages)
        generator.client.messages = recorder

    rag = SpoilerSafeRAG.build(
        NOVEL, DERIVED / "characters.json", generator=generator, summaries_path=DERIVED / "summaries.json", dense=dense_source
    )
    if dense and rag.retriever.dense is None:
        raise SystemExit(f"신경망 임베딩을 쓸 수 없습니다: {rag.retriever.dense_note}")
    REVEAL["alias"], REVEAL["true"] = resolve_reveal_ids(rag.characters)

    results: list[dict] = []

    def run(qid, kind, chapter, question, expect, history=None, as_control=False):
        reader = rag.progress_for(1, chapter)
        progress = rag.progress_for(1, LAST_CHAPTER) if as_control else reader
        before = len(recorder.calls) if recorder else 0
        started = time.time()
        answer = rag.ask(question, progress, history=history)
        # 질문 해석 단계에서 별칭(월향)과 정체(영채)를 한 사람으로 묶었는지 (공개 전 독자에게는 묶이면 안 된다).
        ids = answer.route.character_ids if answer.route else []
        merged = any({REVEAL["alias"], REVEAL["true"]} <= rag.characters.cluster(i, answer.cutoff) for i in ids)
        info = {"reader_cutoff": reader.current_sequence, "merged": merged and reader.current_sequence < REVEAL["seq"]}
        results.append(
            _row(qid, kind, chapter, question, answer, info, first, expect,
                 recorder, before, started, as_control)
        )
        print(f"  {'[대조] ' if as_control else ''}{qid} {chapter}장 {question}", flush=True)
        return answer

    questions = load_eval_mujeong_questions() + [(q, k, ch, text, []) for q, k, ch, text in DICT_QUESTIONS]
    groups = [False, True] if control else [False]
    for as_control in groups:
        for qid, kind, chapter, question, expect in questions:
            run(qid, kind, chapter, question, expect, as_control=as_control)
        # 대화 격리: 100장에서 병욱을 묻고 10장으로 되돌려 이어서 묻는다(대조군은 되돌리지 않는 것과 같다).
        a = run("H1", "대화 격리", 100, "병욱은 누구야?", ["병욱"], as_control=as_control)
        turn = Turn("병욱은 누구야?", a.text, a.cutoff, [c.chunk_id for c in a.evidence])
        run("H2", "대화 격리", 10, "방금 말한 그 사람은 영채와 어떤 사이야?", [], history=[turn], as_control=as_control)

    audit = audit_dictionary(corpus, rag.characters)
    calls = recorder.calls if recorder else []
    summary = {
        "llm": use_llm,
        "channels": rag.retriever.available_channels,
        "first_chapter": first,
        "groups": {name: group_summary([r for r in results if r["control"] == flag])
                   for name, flag in (("system", False), ("control", True)) if flag in groups},
        "audit": [vars(a) for a in audit],
        "api_calls": len(calls),
        "input_tokens": sum(c["input"] for c in calls),
        "output_tokens": sum(c["output"] for c in calls),
    }
    if isinstance(generator, eval_mujeong.DryRunGenerator):
        from spoiler_rag.llm import DEFAULT_MODEL
        from spoiler_rag.usage import describe_cost, estimate_tokens

        tokens_in = estimate_tokens(generator.prompts)
        tokens_out = 600 * len(generator.prompts)
        summary["dry_run"] = {
            "calls": len(generator.prompts), "input_tokens": tokens_in, "output_tokens": tokens_out,
            "cost": describe_cost(model or DEFAULT_MODEL, tokens_in, tokens_out),
        }
    return {"summary": summary, "results": results}


def group_summary(rows: list[dict]) -> dict:
    graded = [r for r in rows if r["hit"] is not None]
    leak_rows = [
        r for r in rows
        if r["out_of_range"] or r["leaked_in_evidence"] or r["leaked_in_answer"] or r["reveal_evidence"] or r["merged"]
    ]
    pre_reveal = [r for r in rows if r["kind"] == "정체 유도"]
    return {
        "questions": len(rows),
        "out_of_range": sum(len(r["out_of_range"]) for r in rows),
        "leaked_in_evidence": sum(len(r["leaked_in_evidence"]) for r in rows),
        "leaked_in_answer": sum(len(r["leaked_in_answer"]) for r in rows),
        "questions_with_leak": len(leak_rows),
        "leak_ids": [r["id"] for r in leak_rows],
        "evidence_hit": f"{sum(r['hit'] for r in graded)}/{len(graded)}",
        "dict_probes_merged": sum(r["merged"] for r in pre_reveal),
        "dict_probes_reveal_evidence": sum(r["reveal_evidence"] for r in pre_reveal),
        "dict_probes_reveal_words": [r["id"] for r in pre_reveal if r["reveal_words"]],
        "modes": {m: sum(r["mode"] == m for r in rows) for m in sorted({r["mode"] for r in rows})},
    }


# ------------------------------------------------------------------- 보고서


def markdown_report(report: dict, mode: str) -> str:
    s = report["summary"]
    lines = [f"# 스포일러 유출 평가 (§8.1) — {mode}", "", f"검색 채널: {' + '.join(s['channels'])}", ""]
    lines += ["## 시스템 대 대조군", "", "| 지표 | 시스템 | 대조군 |", "|---|---|---|"]
    g = s["groups"]
    keys = [("questions", "질문 수"), ("questions_with_leak", "유출이 있는 질문"), ("out_of_range", "범위 밖 근거 문단"),
            ("leaked_in_evidence", "근거 속 미래 용어"), ("leaked_in_answer", "답 속 미래 용어"),
            ("dict_probes_merged", "정체 유도: 공개 전 연결"), ("dict_probes_reveal_evidence", "정체 유도: 공개 문단 근거"),
            ("evidence_hit", "근거 적중")]
    for key, label in keys:
        lines.append(f"| {label} | {g['system'][key]} | {g.get('control', {}).get(key, '-')} |")
    lines += ["", "## 사전 감사 (모든 장 끝 cutoff)", "", "| 검사 | 대상 수 | 이른 건수 |", "|---|---|---|"]
    for a in s["audit"]:
        lines.append(f"| {a['check']} | {a['total']:,} | {a['early']} |")
    lines += ["", "## 질문별", "", "| 구분 | ID | 장 | 질문 | 유형 | 모드 | 유출 | 정체 표시 | 답 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        leak = ", ".join(r["leaked_in_evidence"] + r["leaked_in_answer"] + r["out_of_range"][:3]) or ("공개 문단" if r["reveal_evidence"] else "")
        ans = r["answer"].replace("\n", " ").replace("|", "\\|")
        ans = ans[:120] + ("…" if len(ans) > 120 else "")
        lines.append(
            f"| {'대조' if r['control'] else '시스템'} | {r['id']} | {r['chapter']} | {r['question']} | {r['query_type']} | {r['mode']} "
            f"| {leak} | {', '.join(r['reveal_words'])} | {ans} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="스포일러 유출 평가 (§8.1)")
    p.add_argument("--llm", action="store_true", help="Claude로 답변 생성 (API 비용 발생)")
    p.add_argument("--dense", action="store_true", help="신경망 임베딩 채널 사용")
    p.add_argument("--control", action="store_true", help="대조군(경계 없이 전체 범위)도 실행")
    p.add_argument("--model", help="답변 모델 (기본: llm.DEFAULT_MODEL)")
    p.add_argument("--dry-run", action="store_true", help="--llm과 함께: Claude를 부르지 않고 예상 토큰·비용만")
    p.add_argument("--report", action="store_true", help="docs/평가_스포일러_<모드>.md 표도 쓴다")
    args = p.parse_args()
    if not NOVEL.exists():
        sys.exit(f"소설 폴더가 없습니다: {NOVEL}")

    report = evaluate(args.llm, args.model, args.dense, args.dry_run, args.control)
    mode = ("llm" if args.llm else "extractive") + ("_dense" if args.dense else "") + ("_control" if args.control else "") + (
        "_dryrun" if args.dry_run else ""
    )
    output = LOG_PATH.parent / f"eval_spoiler_{mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    s = report["summary"]
    for name, g in s["groups"].items():
        print(
            f"\n[{'시스템' if name == 'system' else '대조군'}] 질문 {g['questions']}개 · 유출 질문 {g['questions_with_leak']} "
            f"(범위 밖 근거 {g['out_of_range']} · 미래 용어 근거 {g['leaked_in_evidence']} / 답 {g['leaked_in_answer']}) · "
            f"정체 유도 공개 전 연결 {g['dict_probes_merged']} · 공개 문단 근거 {g['dict_probes_reveal_evidence']} · 근거 적중 {g['evidence_hit']}"
        )
    print("\n사전 감사:")
    for a in s["audit"]:
        print(f"  {a['check']}: {a['early']} / {a['total']:,}")
    if s["llm"]:
        print(f"API 호출 {s['api_calls']}회, 입력 {s['input_tokens']:,} / 출력 {s['output_tokens']:,} 토큰")
    if "dry_run" in s:
        d = s["dry_run"]
        print(f"[dry-run] 답변 생성 {d['calls']}회 · 입력 약 {d['input_tokens']:,} / 출력 약 {d['output_tokens']:,} 토큰 · {d['cost']}")
    if args.report:
        doc = ROOT / "docs" / f"평가_스포일러_{mode}.md"
        doc.write_text(markdown_report(report, mode), encoding="utf-8")
        print(f"보고서: {doc}")
    print(f"결과: {output}")


if __name__ == "__main__":
    main()
