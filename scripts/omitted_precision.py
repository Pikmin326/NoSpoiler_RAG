"""생략 주어(omitted) 검수 집계 (CLAUDE.md §8.3). API 없음.

    .\\.conda\\python.exe scripts\\omitted_precision.py            # 화면 출력
    .\\.conda\\python.exe scripts\\omitted_precision.py --report   # docs/평가_omitted.md 도

검수표: eval/omitted_review.csv (judgment 맞음/틀림/판단 불가, error_type, correct).
판정 기준(사용자, 2026-12-01): 화자뿐 아니라 대사가 묘사하는 행동의 주체도 인정.

지표:
    엄격 정밀도      맞음 / (맞음 + 틀림). 판단 불가는 분모에서 뺀다.
    문단 연결 정밀도  그 인물이 그 문단에 실제로 나오는가(검색에 쓰는 것은 '인물 → 문단'이다).
                     '명시 주어 중복'(주어가 이름으로 적혀 있는데 omitted로 기록)은 인물·문단이 맞으므로 맞음으로 센다.
    단독 기록        그 문단에 그 인물의 다른 표기(name·pronoun·description) 기록이 없는 omitted.
                     D(omitted 포함)가 C에 새로 더하는 후보는 이것뿐이다.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spoiler_rag.characters import CharacterDict  # noqa: E402
from spoiler_rag.config import DATA_DIR  # noqa: E402

REVIEW = ROOT / "eval" / "omitted_review.csv"
CHARACTERS = DATA_DIR / "derived" / "mujeong" / "characters.json"
OTHER_TYPES = ("name", "pronoun", "description")
EXPLICIT = "명시 주어 중복"


def ratio(a: int, b: int) -> str:
    return f"{a}/{b} = {a / b:.3f}" if b else "-"


def aggregate(rows: list[dict], chars: CharacterDict) -> dict:
    others = {(m.seq, m.char) for m in chars.mentions if m.type in OTHER_TYPES}
    judged = [r for r in rows if r["judgment"] in ("맞음", "틀림")]
    alone = [r for r in judged if (int(r["seq"]), r["char"]) not in others]
    linked = [r for r in judged if r["judgment"] == "맞음" or r["error_type"].endswith(EXPLICIT)]
    by_chapter = {}
    for ch in dict.fromkeys(r["chapter"] for r in rows):
        sub = [r for r in judged if r["chapter"] == ch]
        by_chapter[ch] = ratio(sum(r["judgment"] == "맞음" for r in sub), len(sub))
    omitted = [m for m in chars.mentions if m.type == "omitted"]
    omitted_alone = {(m.seq, m.char) for m in omitted} - others
    return {
        "rows": len(rows),
        "judgments": dict(Counter(r["judgment"] or "(빈칸)" for r in rows)),
        "strict": ratio(sum(r["judgment"] == "맞음" for r in judged), len(judged)),
        "by_chapter": by_chapter,
        "errors": dict(Counter(r["error_type"] for r in judged if r["judgment"] == "틀림")),
        "linked": ratio(len(linked), len(judged)),
        "alone": f"{len(alone)}/{len(judged)}",
        "alone_explicit": [r["seq"] for r in alone if r["error_type"].endswith(EXPLICIT)],
        "dict_omitted": len(omitted),
        "dict_omitted_alone": len(omitted_alone),
        "wrong": [
            {k: r[k] for k in ("seq", "label", "error_type", "correct", "memo")} for r in judged if r["judgment"] == "틀림"
        ],
    }


def markdown(s: dict) -> str:
    lines = [
        "# 생략 주어(omitted) 검수 (§8.3)", "",
        "검수표 `eval/omitted_review.csv`(『무정』 1·89·103장, dict-v2 사전). 판정 기준: 화자뿐 아니라 대사가 묘사하는 행동의 주체도 인정.", "",
        "| 지표 | 값 |", "|---|---|",
        f"| 검수 건수 | {s['rows']} ({s['judgments']}) |",
        f"| 엄격 정밀도 | {s['strict']} |",
        f"| 문단 연결 정밀도 (인물이 그 문단에 나옴) | {s['linked']} |",
        f"| 검수 건 중 단독 기록 (D만 찾는 문단) | {s['alone']} |",
        f"| 명시 주어 중복인데 단독 기록 (이름 기록이 빠져 C는 놓치는 문단) | {', '.join(s['alone_explicit']) or '-'} |",
        f"| 사전 전체 omitted / 그중 단독 기록 | {s['dict_omitted']} / {s['dict_omitted_alone']} |",
        "", "| 장 | 엄격 정밀도 |", "|---|---|",
    ]
    lines += [f"| {ch}장 | {v} |" for ch, v in s["by_chapter"].items()]
    lines += ["", "## 틀린 기록", "", "| seq | 인물 | 유형 | 실제 | 메모 |", "|---|---|---|---|---|"]
    lines += [f"| {w['seq']} | {w['label']} | {w['error_type']} | {w['correct']} | {w['memo']} |" for w in s["wrong"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="omitted 검수 집계 (§8.3)")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    with REVIEW.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    s = aggregate(rows, CharacterDict.load(CHARACTERS))
    text = markdown(s)
    print(text)
    if args.report:
        out = ROOT / "docs" / "평가_omitted.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"저장: {out}")


if __name__ == "__main__":
    main()
