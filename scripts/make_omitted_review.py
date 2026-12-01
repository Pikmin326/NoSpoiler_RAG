"""생략 주어(omitted) 전수 검수표 만들기 (CLAUDE.md §8.3). API 없음.

    .\\.conda\\python.exe scripts\\make_omitted_review.py                # 기본 3개 장 → eval/omitted_review.csv
    .\\.conda\\python.exe scripts\\make_omitted_review.py --chapters 1 89 103

장 선택(2026-12-01): omitted가 많은 장 중 초반·중반·후반, 대화·서술이 섞이게.
    1장(형식·우선 대화), 89장(기차 안 영채·여학생 대화), 103장(영채·병욱 서술).
prev = 같은 장의 앞 문단(대화 교대 판단용). 검수자는 judgment(맞음/틀림/판단 불가), 틀리면 error_type과 correct(실제 주어)를 적는다.
error_type: 대화 교대 / 목적어 인물의 반응 / 장면 전환 / 복수 주체 / 인물 아닌 주체 / 내면 서술 / 기타.
엑셀에서 한글이 깨지지 않게 UTF-8 BOM으로 쓴다. 이미 적힌 검수 결과가 있으면 덮어쓰지 않는다(--force로만).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spoiler_rag.characters import CharacterDict  # noqa: E402
from spoiler_rag.config import DATA_DIR  # noqa: E402
from spoiler_rag.corpus import load_novel  # noqa: E402

NOVEL = DATA_DIR / "novels" / "mujeong"
CHARACTERS = DATA_DIR / "derived" / "mujeong" / "characters.json"
OUTPUT = ROOT / "eval" / "omitted_review.csv"
DEFAULT_CHAPTERS = (1, 89, 103)
COLUMNS = [
    "no", "chapter", "p", "seq", "char", "label", "same_paragraph", "prev", "text",
    "judgment", "error_type", "correct", "memo",
]


def build_rows(chapters: tuple[int, ...]) -> list[dict]:
    corpus = load_novel(NOVEL, "무정")
    chars = CharacterDict.load(CHARACTERS)
    texts = {p.sequence: p.text for p in corpus.paragraphs}
    rows = []
    for number in chapters:
        ch = corpus.chapter(1, number)
        for m in chars.mentions:
            if m.type != "omitted" or not ch.sequence_start <= m.seq <= ch.sequence_end:
                continue
            others = [
                f"{chars.name(o.char)}:{o.form or '(생략)'}/{o.type}"
                for o in chars.mentions
                if o.seq == m.seq and not (o.char == m.char and o.type == "omitted")
            ]
            rows.append({
                "no": len(rows) + 1, "chapter": number, "p": m.seq - ch.sequence_start + 1, "seq": m.seq,
                "char": m.char, "label": chars.name(m.char), "same_paragraph": "; ".join(others),
                "prev": texts.get(m.seq - 1, "") if m.seq > ch.sequence_start else "",
                "text": texts[m.seq], "judgment": "", "error_type": "", "correct": "", "memo": "",
            })
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="omitted 검수표 만들기 (§8.3)")
    p.add_argument("--chapters", type=int, nargs="+", default=list(DEFAULT_CHAPTERS))
    p.add_argument("--output", default=str(OUTPUT))
    p.add_argument("--force", action="store_true", help="검수 결과가 적힌 파일도 덮어쓴다")
    args = p.parse_args()
    out = Path(args.output)
    if out.exists() and not args.force:
        with out.open(encoding="utf-8-sig", newline="") as f:
            if any(r.get("judgment") for r in csv.DictReader(f)):
                sys.exit(f"검수 결과가 적혀 있어 덮어쓰지 않습니다: {out} (--force)")
    rows = build_rows(tuple(args.chapters))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}건 → {out}")


if __name__ == "__main__":
    main()
