"""인물 사전 '분리·병합 의심' 보고서 (API 없음). 추출 뒤 사람이 검수할 후보를 나열한다.

    .\\.conda\\python.exe scripts\\split_report.py                         # 『무정』, 화면 출력
    .\\.conda\\python.exe scripts\\split_report.py --report                # docs/사전_분리의심_<작품>.md 도
    .\\.conda\\python.exe scripts\\split_report.py --novel data/novels/다른소설 --window 2

찾는 것 (어느 소설에도 쓰는 규칙, 판정은 사람이 한다):
    A. 이어 나온 인물: 이름 없는 인물 U가 마지막으로 나온 뒤 N장 안에 처음 나오는 인물 X 중, 함께 나오는
       인물이 겹치는 경우(U와 X는 한 번도 같이 나오지 않는다). 『무정』 87장 부인 → 89장 여학생 → 91장 병욱 유형.
    B. 같은 호칭의 이름 없는 인물: 묘사의 끝말(노파, 부인…)이 같고 한 문단에 같이 나온 적이 없는 두 인물.
       『무정』 영채를 기른 노파(42장)와 형식과 함께 온 노파(57장) 유형.
    C. 서로 닮지 않은 이름 표기: 한 인물의 이름 표기가 서로의 변형이 아닌 두 무리로 나뉘는 경우.
       『무정』 월향에 '월화'가 섞인 유형.
이미 같은 인물로 이어진(정체 공개·same_as·보정) 쌍은 빼고, 보정 파일(character_fixes.json)은 적용한 상태로 본다.
고칠 것은 `data/derived/<작품>/character_fixes.json`에 근거 문장과 함께 적는다(형식은 characters.py 참고).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spoiler_rag.characters import CharacterDict  # noqa: E402
from spoiler_rag.config import DATA_DIR, GENERIC_TITLES, paths_for  # noqa: E402
from spoiler_rag.corpus import Corpus, load_novel  # noqa: E402
from spoiler_rag.extraction import is_name_variant  # noqa: E402

DEFAULT_NOVEL = DATA_DIR / "novels" / "mujeong"
END = 10**9
ALL_TYPES = ("name", "pronoun", "description", "omitted")


@dataclass
class Suspect:
    kind: str  # A / B / C
    chars: tuple[str, ...]
    detail: str
    score: float = 0.0


def _chapter_index(corpus: Corpus) -> dict[int, int]:
    return {p.sequence: i for i, ch in enumerate(corpus.chapters) for p in corpus.paragraphs
            if ch.sequence_start <= p.sequence <= ch.sequence_end}


def _label(cd: CharacterDict, char: str) -> str:
    c = cd.characters[char]
    return f"{char} {c.label}" + ("" if c.kind == "named" else " (이름 없음)")


def _companions(cd: CharacterDict, seqs: list[int], exclude: set[str]) -> set[str]:
    """그 문단들(±1)에 함께 나온 인물."""
    near = {s + d for s in seqs for d in (-1, 0, 1)}
    return {m.char for m in cd.mentions if m.seq in near} - exclude


# 장의 이 비율 이상에 나오는 인물(주인공급)은 '함께 나온 인물' 비교에서 뺀다.
MAIN_SHARE = 0.15
# 묘사 표기에서 머리말로 보지 않는 말 (지시어·수량·너무 일반적인 말)
_DETERMINERS = ("그", "이", "저", "그런", "이런", "저런", "한", "두", "세", "네")
_WEAK_HEADS = frozenset({"사람", "이", "분", "자", "놈", "년", "것", "사람들", "둘", "셋", "모두", "일행", "식구", "자기", "나", "너"})


_PARTICLES = ("에게", "한테", "은", "는", "이", "가", "을", "를", "의", "도", "와", "과")


def _strip_particle(word: str) -> str:
    for p in _PARTICLES:
        if word.endswith(p) and len(word) - len(p) >= 2:
            return word[: -len(p)]
    return word


def _description_heads(cd: CharacterDict, char: str) -> set[str]:
    """그 인물을 가리킨 묘사 표기와 label의 끝말(지시어를 뗀 것): "그 어린 기생" → {"어린 기생", "기생"}."""
    forms = {m.form for m in cd.mentions if m.char == char and m.type == "description" and m.form}
    if cd.kind(char) == "unnamed" or cd.characters[char].description:
        forms.add(cd.characters[char].description or cd.name(char))
    out: set[str] = set()
    for form in forms:
        words = [_strip_particle(w) for w in form.split() if w not in _DETERMINERS]
        if not words or words[-1] in _WEAK_HEADS:
            continue
        out.add(words[-1])
        if len(words) >= 2:
            out.add(" ".join(words[-2:]))
    return out


def find_suspects(cd: CharacterDict, corpus: Corpus, window: int = 3, min_overlap: float = 0.5) -> list[Suspect]:
    idx = _chapter_index(corpus)
    label_of = {ch_i: ch.label for ch_i, ch in enumerate(corpus.chapters)}
    seqs: dict[str, list[int]] = {}
    for m in cd.mentions:
        seqs.setdefault(m.char, []).append(m.seq)
    for v in seqs.values():
        v.sort()
    present = [c for c in cd.characters if c in seqs]
    clusters = {c: cd.cluster(c, END) for c in present}
    out: list[Suspect] = []

    # A. 이름 없는 인물 뒤에 이어 나온 인물
    #    근거 두 가지: (1) 같은 묘사 낱말("여학생", "어린 기생")로 불림 (2) 주인공급을 뺀 함께 나온 인물이 겹침.
    #    거의 모든 장에 나오는 인물(장의 MAIN_SHARE 이상)은 누구와도 겹치므로 (2)에서 뺀다.
    chapters_of = {c: {idx[s] for s in v} for c, v in seqs.items()}
    main = {c for c, chs in chapters_of.items() if len(chs) >= MAIN_SHARE * len(corpus.chapters)}
    heads = {c: _description_heads(cd, c) for c in present}
    for u in present:
        if cd.kind(u) != "unnamed":
            continue
        last_u = seqs[u][-1]
        for x in present:
            if x in clusters[u] or seqs[x][0] <= last_u:
                continue
            gap = idx[seqs[x][0]] - idx[last_u]
            if not 1 <= gap <= window:
                continue
            exclude = clusters[u] | clusters[x] | main
            comp_u = _companions(cd, seqs[u], exclude)
            early = sorted(chapters_of[x])[:3]
            comp_x = _companions(cd, [s for s in seqs[x] if idx[s] in early], exclude)
            shared = comp_u & comp_x
            overlap = len(shared) / min(len(comp_u), len(comp_x)) if comp_u and comp_x else 0.0
            same_words = heads[u] & heads[x]
            if not same_words and not (len(shared) >= 2 and overlap >= min_overlap):
                continue
            reasons = []
            if same_words:
                reasons.append("같은 묘사 낱말 " + ", ".join(f"'{w}'" for w in sorted(same_words)))
            if shared:
                reasons.append(f"함께 나온 인물 겹침 {overlap:.0%} ({', '.join(cd.name(c) for c in sorted(shared)[:4])})")
            out.append(Suspect(
                "A", (u, x),
                f"{label_of[idx[last_u]]} 마지막 등장 → {gap}장 뒤 {label_of[idx[seqs[x][0]]]} 첫 등장 · " + " · ".join(reasons),
                len(same_words) + overlap - gap * 0.01,
            ))

    # B. 같은 호칭으로 끝나는 이름 없는 인물
    def head(label: str) -> str:
        words = label.split()
        return words[-1] if words else ""

    unnamed = [c for c in present if cd.kind(c) == "unnamed"]
    in_a = {frozenset(s.chars) for s in out}
    for i, a in enumerate(unnamed):
        for b in unnamed[i + 1:]:
            h = head(cd.name(a))
            if h != head(cd.name(b)) or h not in GENERIC_TITLES or b in clusters[a] or frozenset((a, b)) in in_a:
                continue
            if set(seqs[a]) & set(seqs[b]):
                continue  # 한 문단에 같이 나왔으면 다른 사람이다.
            ra = (idx[seqs[a][0]], idx[seqs[a][-1]])
            rb = (idx[seqs[b][0]], idx[seqs[b][-1]])
            if max(ra[0], rb[0]) - min(ra[1], rb[1]) > window:
                continue  # 등장 시기가 window장보다 멀리 떨어진 쌍은 보지 않는다.
            out.append(Suspect(
                "B", (a, b),
                f"끝말 '{h}' 같음 · {label_of[idx[seqs[a][0]]]}~{label_of[idx[seqs[a][-1]]]} / "
                f"{label_of[idx[seqs[b][0]]]}~{label_of[idx[seqs[b][-1]]]} · 같은 문단에 나온 적 없음",
                0.5,
            ))

    # C. 서로 닮지 않은 이름 표기 무리
    for c in present:
        counts: dict[str, int] = {}
        first: dict[str, int] = {}
        for m in cd.mentions:
            if m.char == c and m.type == "name":
                counts[m.form] = counts.get(m.form, 0) + 1
                first.setdefault(m.form, m.seq)
        groups: list[set[str]] = []
        for form in sorted(counts, key=lambda f: first[f]):
            hits = [g for g in groups if is_name_variant(form, g)]
            merged = {form}.union(*hits) if hits else {form}
            groups = [g for g in groups if g not in hits] + [merged]
        if len(groups) < 2:
            continue
        parts = []
        for g in sorted(groups, key=lambda g: min(first[f] for f in g)):
            n = sum(counts[f] for f in g)
            parts.append(f"{'·'.join(sorted(g, key=lambda f: first[f]))} ({n}회, seq {min(first[f] for f in g)}~)")
        out.append(Suspect("C", (c,), " / ".join(parts), 1.0))

    order = {"A": 0, "B": 1, "C": 2}
    return sorted(out, key=lambda s: (order[s.kind], -s.score, s.chars))


TITLES = {
    "A": "A. 이름 없는 인물 뒤에 이어 나온 인물",
    "B": "B. 같은 호칭의 이름 없는 인물",
    "C": "C. 서로 닮지 않은 이름 표기 (잘못된 병합 의심)",
}


def markdown(suspects: list[Suspect], cd: CharacterDict, title: str) -> str:
    lines = [f"# 사전 분리·병합 의심: {title}", ""]
    if cd.fixes.describe():
        lines += [f"- {cd.fixes.describe()} (`{cd.fixes.path}`)", ""]
    lines.append("판정은 사람이 원문을 보고 한다. 고칠 것은 `character_fixes.json`에 근거 문장과 함께 적는다.")
    for kind, head in TITLES.items():
        rows = [s for s in suspects if s.kind == kind]
        lines += ["", f"## {head} ({len(rows)}건)", "", "| # | 인물 | 근거 |", "|---|---|---|"]
        for i, s in enumerate(rows, 1):
            lines.append(f"| {kind}{i} | {' → '.join(_label(cd, c) for c in s.chars)} | {s.detail} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="인물 사전 분리·병합 의심 보고서 (API 없음)")
    ap.add_argument("--novel", default=str(DEFAULT_NOVEL))
    ap.add_argument("--window", type=int, default=3, help="이름 없는 인물의 마지막 등장 뒤 몇 장 안을 볼지")
    ap.add_argument("--no-fixes", action="store_true", help="보정 파일을 적용하지 않고 본다")
    ap.add_argument("--report", action="store_true", help="docs/사전_분리의심_<작품>.md 로도 저장")
    args = ap.parse_args()

    paths = paths_for(args.novel)
    corpus = load_novel(paths.novel, paths.novel.stem)
    fixes = Path("__none__") if args.no_fixes else None
    cd = CharacterDict.load(paths.auto_characters, fixes)
    cd.bind(corpus)
    suspects = find_suspects(cd, corpus, args.window)
    text = markdown(suspects, cd, paths.novel.stem)
    print(text)
    if args.report:
        out = ROOT / "docs" / f"사전_분리의심_{paths.novel.stem}.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"저장: {out}")


if __name__ == "__main__":
    main()
