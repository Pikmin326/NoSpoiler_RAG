"""생략 주어(omitted) 전수 검수표 만들기 (CLAUDE.md §8.3). API 없음.

    .\\.conda\\python.exe scripts\\make_omitted_review.py                # 기본 3개 장 → eval/omitted_review.csv
    .\\.conda\\python.exe scripts\\make_omitted_review.py --chapters 1 89 103

장 선택(2026-12-01): omitted가 많은 장 중 초반·중반·후반, 대화·서술이 섞이게.
    1장(형식·우선 대화), 89장(기차 안 영채·여학생 대화), 103장(영채·병욱 서술).
prev = 같은 장의 앞 문단(대화 교대 판단용). 검수자는 judgment(맞음/틀림/판단 불가), 틀리면 error_type과 correct(실제 주어)를 적는다.
error_type: 대화 교대 / 목적어 인물의 반응 / 장면 전환 / 복수 주체 / 인물 아닌 주체 / 내면 서술 / 기타.
엑셀에서 한글이 깨지지 않게 UTF-8 BOM으로 쓴다. 이미 적힌 검수 결과가 있으면 덮어쓰지 않는다(--force로만).

사전을 다시 추출한 뒤 검수 결과 옮기기:
    .\\.conda\\python.exe scripts\\make_omitted_review.py --carry --old-characters data/derived/mujeong/characters_dict-v1.json
같은 (seq, 인물) 줄은 기존 판정을 옮기고 새로 생긴 줄만 비워 둔다. 재추출로 인물 ID 번호가 바뀌므로, 옛 사전을
주면 옛 ID → 새 ID를 두 사전의 mention(같은 문단·같은 표기)이 가장 많이 겹치는 인물로 짝짓는다.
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


def build_rows(chapters: tuple[int, ...], characters: Path = CHARACTERS) -> list[dict]:
    corpus = load_novel(NOVEL, "무정")
    chars = CharacterDict.load(characters)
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


JUDGED = ("judgment", "error_type", "correct", "memo")


def id_mapping(old: CharacterDict, new: CharacterDict) -> dict[str, str]:
    """옛 인물 ID → 새 인물 ID: 표기가 있는 mention (seq, form)이 가장 많이 겹치는 새 인물."""
    new_by_key: dict[tuple, set[str]] = {}
    for m in new.mentions:
        if m.form:
            new_by_key.setdefault((m.seq, m.form), set()).add(m.char)
    votes: dict[str, dict[str, int]] = {}
    for m in old.mentions:
        for c in new_by_key.get((m.seq, m.form), ()) if m.form else ():
            votes.setdefault(m.char, {}).setdefault(c, 0)
            votes[m.char][c] += 1
    return {o: max(v, key=lambda c: (v[c], c)) for o, v in votes.items()}


def carry_judgments(rows: list[dict], old_rows: list[dict], mapping: dict[str, str] | None = None) -> dict[str, int]:
    """같은 (seq, 인물) 줄의 판정을 옮긴다. 반환: 옮긴 줄·새 줄·사라진 옛 줄 수."""
    old = {}
    for r in old_rows:
        if any(r.get(k) for k in JUDGED):
            char = (mapping or {}).get(r["char"], r["char"])
            old[(int(r["seq"]), char)] = r
    used = set()
    carried = 0
    for r in rows:
        prev = old.get((int(r["seq"]), r["char"]))
        if prev:
            r.update({k: prev.get(k, "") for k in JUDGED})
            used.add((int(r["seq"]), r["char"]))
            carried += 1
    return {"carried": carried, "new": len(rows) - carried, "dropped": len(old) - len(used)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="omitted 검수표 만들기 (§8.3)")
    p.add_argument("--chapters", type=int, nargs="+", default=list(DEFAULT_CHAPTERS))
    p.add_argument("--output", default=str(OUTPUT))
    p.add_argument("--force", action="store_true", help="검수 결과가 적힌 파일도 덮어쓴다")
    p.add_argument("--carry", action="store_true", help="기존 파일의 판정을 같은 (seq, 인물) 줄로 옮기고 새 줄만 비운다")
    p.add_argument("--old-characters", help="--carry: 기존 검수표를 만든 옛 사전 (인물 ID 짝짓기용)")
    args = p.parse_args()
    out = Path(args.output)
    if args.carry:
        with out.open(encoding="utf-8-sig", newline="") as f:
            old_rows = list(csv.DictReader(f))
        rows = build_rows(tuple(args.chapters))
        mapping = None
        if args.old_characters:
            mapping = id_mapping(CharacterDict.load(args.old_characters), CharacterDict.load(CHARACTERS))
        stats = carry_judgments(rows, old_rows, mapping)
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)}건 → {out} · 판정 옮김 {stats['carried']} · 새 줄 {stats['new']} · 사라진 옛 줄 {stats['dropped']}")
        return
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
