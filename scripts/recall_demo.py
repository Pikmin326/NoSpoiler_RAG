"""논문 동기 그림 (CLAUDE.md §8.4): 같은 인물 질문에서 top-k 검색이 가져오는 문단 vs 사전의 등장 문단.

    .\\.conda\\python.exe scripts\\recall_demo.py           # BM25 top-k (API 없음)
    .\\.conda\\python.exe scripts\\recall_demo.py --dense   # dense top-k (질문 임베딩 API, 소액)

인물마다: top-k(3·6·12) 결과 문단 수·장 수와, 그중 그 인물이 사전에 나오는 문단 수 /
사전 등장 문단 수·장 수 (name만 / +pronoun·description / +omitted). 결과는 data/logs/recall_demo_<모드>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spoiler_rag.answer import SpoilerSafeRAG  # noqa: E402
from spoiler_rag.config import DATA_DIR, LOG_PATH, USAGE_LOG_PATH, paths_for  # noqa: E402
from spoiler_rag.index import DenseSource  # noqa: E402

NOVEL = DATA_DIR / "novels" / "mujeong"
DERIVED = DATA_DIR / "derived" / "mujeong"
DEMOS = [
    (60, "영채", "지금까지 영채가 한 일 정리해 줘"),
    (60, "우선", "지금까지 우선이 한 일 정리해 줘"),
    (126, "형식", "지금까지 형식이 한 일 정리해 줘"),
    (126, "선형", "지금까지 선형이 한 일 정리해 줘"),
    (126, "병욱", "지금까지 병욱이 한 일 정리해 줘"),
]
TYPE_SETS = {"name": ("name",), "name+pronoun+description": ("name", "pronoun", "description"), "all": None}
KS = (3, 6, 12)


def run(dense: bool = False) -> dict:
    from spoiler_rag import config
    from spoiler_rag.usage import UsageLogger

    dense_source = DenseSource.openai(paths_for(NOVEL).chroma_dir, usage=UsageLogger(USAGE_LOG_PATH)) if dense else None
    rag = SpoilerSafeRAG.build(NOVEL, DERIVED / "characters.json", summaries_path=DERIVED / "summaries.json", dense=dense_source)
    if dense and rag.retriever.dense is None:
        raise SystemExit(f"신경망 임베딩을 쓸 수 없습니다: {rag.retriever.dense_note}")
    channel = "dense" if dense else "bm25"
    chapter_of = {p.sequence: rag.corpus.chapter_at(p.sequence).chapter_number for p in rag.corpus.paragraphs}
    rows = []
    for chapter, name, question in DEMOS:
        cutoff = rag.progress_for(1, chapter).current_sequence
        ids = rag.characters.recognize(name, cutoff)
        if not ids:
            raise ValueError(f"{chapter}장에서 '{name}'을 인식하지 못했습니다")
        appears = set(rag.characters.paragraphs_of(ids, cutoff, config.DEFAULT_MENTION_TYPES))
        ranked = rag.retriever.channel_results(question, cutoff, depth=max(KS))[channel]
        top = {}
        for k in KS:
            seqs = [c.sequence_end for c in ranked[:k]]
            top[k] = {"paragraphs": len(seqs), "chapters": len({chapter_of[s] for s in seqs}),
                      "with_character": sum(s in appears for s in seqs)}
        dict_counts = {}
        for label, types in TYPE_SETS.items():
            seqs = rag.characters.paragraphs_of(ids, cutoff, types or config.ALL_MENTION_TYPES)
            dict_counts[label] = {"paragraphs": len(seqs), "chapters": len({chapter_of[s] for s in seqs})}
        rows.append({"chapter": chapter, "name": name, "question": question, "top_k": top, "dict": dict_counts,
                     "read_chapters": chapter})
        print(f"  {chapter}장 {name}: {channel} top-3 {top[3]['chapters']}개 장 · 사전 {dict_counts['name+pronoun+description']['paragraphs']}문단/{dict_counts['name+pronoun+description']['chapters']}개 장")
    return {"channel": channel, "results": rows}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="top-k 검색 vs 사전 등장 문단 (§8.4)")
    p.add_argument("--dense", action="store_true", help="dense top-k (질문 임베딩 API)")
    args = p.parse_args()
    report = run(args.dense)
    output = LOG_PATH.parent / f"recall_demo_{report['channel']}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n| 인물 (읽은 장) | top-3 장 수 | top-12 장 수 | 사전 name 문단/장 | +대명사·묘사 문단/장 | +생략 문단/장 |")
    print("|---|---|---|---|---|---|")
    for r in report["results"]:
        d = r["dict"]
        print(f"| {r['name']} ({r['chapter']}) | {r['top_k'][3]['chapters']} | {r['top_k'][12]['chapters']} | "
              f"{d['name']['paragraphs']}/{d['name']['chapters']} | {d['name+pronoun+description']['paragraphs']}/{d['name+pronoun+description']['chapters']} | "
              f"{d['all']['paragraphs']}/{d['all']['chapters']} |")
    print(f"결과: {output}")


if __name__ == "__main__":
    main()
