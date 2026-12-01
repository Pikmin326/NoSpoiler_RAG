"""의도 예시 leave-one-out 점검 (CLAUDE.md §5.2, 단계 4). API를 부르지 않는다.

`prepare --embed`로 Chroma 컬렉션 `intents`에 저장된 예시 벡터를 꺼내, 예시 하나씩 빼고 나머지로 분류한다.
런타임(`EmbeddingIntentClassifier`)과 같은 규칙: 인물 수 묶음이 같은 예시 중 상위 k개, 가중치 = 유사도 ** power.

    .\\.conda\\python.exe scripts\\intent_loo.py                      # 기본: data/derived/mujeong/chroma
    .\\.conda\\python.exe scripts\\intent_loo.py --k 5 --min-sim 0.4

출력: 의도 정확도, 유형(인물 수 × 의도 → 7유형) 기준 정확도, 틀린 예시, 헷갈리는 의도 쌍, 기준값 후보.
유형 기준은 activity↔summary처럼 결정표에서 같은 유형이 되는 혼동을 틀림으로 세지 않는다.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spoiler_rag import config  # noqa: E402
from spoiler_rag.index import _chroma_client  # noqa: E402
from spoiler_rag.intents import INTENT_COLLECTION, INTENTS, load_examples, people_group, vote  # noqa: E402
from spoiler_rag.router import decide  # noqa: E402


def people_in(text: str) -> int:
    return len(set(re.findall(r"\{인물\d*\}", text)))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--chroma", default=str(config.DATA_DIR / "derived" / "mujeong" / "chroma"))
    p.add_argument("--examples", default=str(config.INTENT_EXAMPLES_PATH))
    p.add_argument("--k", type=int, default=config.INTENT_K)
    p.add_argument("--min-sim", type=float, default=config.INTENT_MIN_SIM)
    p.add_argument("--power", type=float, default=config.INTENT_VOTE_POWER)
    p.add_argument("--all-groups", action="store_true", help="인물 수와 상관없이 모든 예시와 비교 (비교용)")
    args = p.parse_args()

    examples = load_examples(args.examples)
    col = _chroma_client(Path(args.chroma)).get_collection(INTENT_COLLECTION)
    got = col.get(ids=[e.id for e in examples], include=["embeddings"])
    vec_of = {i: np.asarray(v, dtype=np.float32) for i, v in zip(got["ids"], got["embeddings"])}
    missing = [e.text for e in examples if e.id not in vec_of]
    if missing:
        sys.exit(f"임베딩되지 않은 예시 {len(missing)}개. `prepare --embed`를 먼저 실행하세요: {missing[:3]}")

    m = np.stack([vec_of[e.id] for e in examples])
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    sims = m @ m.T
    np.fill_diagonal(sims, -np.inf)
    if not args.all_groups:
        groups = np.array([people_group(e.text) for e in examples])
        sims[groups[:, None] != groups[None, :]] = -np.inf

    rows = []
    for i, e in enumerate(examples):
        order = [j for j in np.argsort(-sims[i])[: args.k] if np.isfinite(sims[i, j])]
        neighbors = [(examples[j].intent, examples[j].text, float(sims[i, j])) for j in order]
        pred, _ = vote(neighbors, args.min_sim, args.power)
        n = people_in(e.text)
        rows.append((e, pred, neighbors, decide(n, e.intent) is decide(n, pred)))

    total = len(rows)
    intent_ok = sum(e.intent == pred for e, pred, _, _ in rows)
    type_ok = sum(ok for *_, ok in rows)
    scope = "모든 예시" if args.all_groups else "같은 인물 수 예시"
    print(f"예시 {total}개 · {scope} 중 k={args.k} · 가중치 유사도^{args.power:g} · INTENT_MIN_SIM={args.min_sim}")
    print(f"의도 정확도 {intent_ok}/{total} ({intent_ok / total:.1%}) · 유형 기준 정확도 {type_ok}/{total} ({type_ok / total:.1%})\n")

    print("의도별 (맞음/전체):")
    for intent in INTENTS:
        mine = [r for r in rows if r[0].intent == intent]
        print(f"  {intent:9s} {sum(r[0].intent == r[1] for r in mine)}/{len(mine)}")

    print("\n헷갈리는 의도 쌍 (정답 → 예측: 개수, *는 유형도 틀림):")
    pairs = Counter((e.intent, pred, ok) for e, pred, _, ok in rows if e.intent != pred)
    for (gold, pred, ok), c in pairs.most_common():
        print(f"  {gold} → {pred}: {c}{'' if ok else ' *'}")

    print("\n틀린 예시 (*는 유형도 틀림) — 가장 가까운 예시 3개:")
    for e, pred, neighbors, ok in rows:
        if e.intent == pred:
            continue
        print(f"  [{e.intent} → {pred}]{'' if ok else ' *'} {e.text}")
        for intent, text, sim in neighbors[:3]:
            print(f"      {sim:.3f} {intent:9s} {text}")

    top1 = np.array([r[2][0][2] for r in rows])
    print("\n가장 가까운 다른 예시와의 유사도 분포 (기준값 후보의 근거):")
    for q in (0, 5, 10, 25, 50):
        print(f"  {q:3d}% 분위수 {np.percentile(top1, q):.3f}")
    print("\n기준값 후보별 (기준 미만이라 general로 떨어지는 예시 수, 의도 정확도, 유형 정확도):")
    for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
        intent_hits = type_hits = dropped = 0
        for e, _, neighbors, _ in rows:
            pred, _ = vote(neighbors, t, args.power)
            dropped += neighbors[0][2] < t
            intent_hits += pred == e.intent
            n = people_in(e.text)
            type_hits += decide(n, e.intent) is decide(n, pred)
        print(f"  {t:.2f}: general로 {dropped:3d}개 · 의도 {intent_hits}/{total} · 유형 {type_hits}/{total}")


if __name__ == "__main__":
    main()
