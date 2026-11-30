"""API 사용량 기록과 `--dry-run` 비용 어림 (CLAUDE.md §9).

- 모든 LLM·임베딩 호출의 토큰을 `data/logs/usage.jsonl`에 남긴다(작업 이름, 모델, 입력·출력 토큰).
- `--dry-run`은 글자 수로 토큰을 어림하고, `config.PRICES_USD_PER_MTOK`의 단가로 비용을 계산한다.
  단가가 비어 있으면(None) 비용 대신 "단가 미입력"으로 표시한다.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .config import PRICES_USD_PER_MTOK
from .store import QueryLogger

# 글자 수 → 토큰 수 어림값(넉넉한 쪽). 한글은 BPE에서 한 글자가 여러 토큰으로 갈라지기도 해서 크게 잡는다.
# 실제 사용량은 usage.jsonl에 남으므로, 첫 실행 뒤 실측치와 비교해 고친다.
TOKENS_PER_ASCII_CHAR = 0.3
TOKENS_PER_OTHER_CHAR = 1.5


class UsageLogger:
    """호출마다 토큰 사용량을 JSON Lines로 기록하고, 이 실행의 합계도 들고 있는다."""

    def __init__(self, path: str | Path | None):
        self._log = QueryLogger(path)
        self.totals: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])  # 입력, 출력, 호출 수

    def record(self, task: str, model: str, input_tokens: int, output_tokens: int = 0) -> None:
        total = self.totals[(task, model)]
        total[0] += input_tokens
        total[1] += output_tokens
        total[2] += 1
        self._log.log(
            {"task": task, "model": model, "input_tokens": input_tokens, "output_tokens": output_tokens}
        )


def estimate_tokens(texts: Iterable[str]) -> int:
    chars_ascii = chars_other = 0
    for t in texts:
        n_ascii = sum(1 for ch in t if ch.isascii())
        chars_ascii += n_ascii
        chars_other += len(t) - n_ascii
    return round(chars_ascii * TOKENS_PER_ASCII_CHAR + chars_other * TOKENS_PER_OTHER_CHAR)


def estimate_cost(model: str, input_tokens: int, output_tokens: int = 0) -> float | None:
    """단가가 모두 입력돼 있으면 달러 비용, 아니면 None."""
    prices = PRICES_USD_PER_MTOK.get(model)
    if not prices:
        return None
    needed = [("input", input_tokens), ("output", output_tokens)]
    cost = 0.0
    for kind, tokens in needed:
        if not tokens:
            continue
        price = prices.get(kind)
        if price is None:
            return None
        cost += tokens / 1_000_000 * price
    return cost


def describe_cost(model: str, input_tokens: int, output_tokens: int = 0) -> str:
    cost = estimate_cost(model, input_tokens, output_tokens)
    if cost is None:
        return f"비용: 단가 미입력 (config.PRICES_USD_PER_MTOK['{model}']에 최신 단가를 넣으면 계산됩니다)"
    return f"비용: 약 ${cost:.4f}"
