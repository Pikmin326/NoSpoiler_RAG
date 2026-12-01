"""진행도 경계를 지키는 검색기 (CLAUDE.md §5.3).

모든 메서드는 `cutoff`를 필수 인자로 받고, 점수를 계산하기 전에 `seq ≤ cutoff`로 후보를 자른다.
최종 근거는 답변 단계(`answer.py`)에서 firewall을 한 번 더 통과한다.

채널:
- `dense`: 신경망 임베딩 코사인 유사도 (Chroma `where` 필터). 임베딩을 못 쓰면 빠지고 사유를 trace에 남긴다.
- `bm25`: 키워드 BM25 (허용 범위 문단만으로 통계 계산).
- `dict`: 인물 사전의 등장 문단(`paragraphs_of`·`co_paragraphs`)을 후보 집합으로 받아 질문 임베딩과의 코사인으로
  순위를 매긴다(`DenseIndex.vectors`). 임베딩을 못 쓰면 BM25 점수 → seq 순으로 대신한다.
dense와 bm25는 RRF(`1/(60+rank)`)로 합친다(`hybrid`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .characters import CharacterDict
from .index import BM25Index, DenseIndex
from .models import CHANNEL_LABELS, Chunk

RRF_K = 60
CHANNEL_DEPTH = 20  # 채널마다 RRF에 넣는 순위 목록 길이 (문단 수)

__all__ = ["CHANNEL_LABELS", "RetrievalTrace", "SpoilerSafeRetriever", "RRF_K"]


@dataclass
class RetrievalTrace:
    """질문 하나의 검색 기록: 실제로 쓴 채널, 빠진 채널의 사유, 순위 방식을 바꾼 사유."""

    channels: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def use(self, channel: str) -> None:
        if channel not in self.channels:
            self.channels.append(channel)

    def note(self) -> str:
        parts = [f"{CHANNEL_LABELS.get(ch, ch)} 제외: {why}" for ch, why in self.skipped.items()]
        return "; ".join(parts + list(dict.fromkeys(self.notes)))


class SpoilerSafeRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        characters: CharacterDict,
        dense: DenseIndex | None = None,
        dense_note: str = "",
    ):
        self.chunks = sorted(chunks, key=lambda c: c.sequence_end)
        self._by_id = {c.chunk_id: c for c in self.chunks}
        # 문단 근거(sequence_start == sequence_end)를 seq로 찾는다. 인물 사전은 문단 seq를 돌려준다.
        self._by_seq = {c.sequence_end: c for c in self.chunks if c.sequence_start == c.sequence_end}
        self.characters = characters
        self.dense = dense
        # dense를 못 만든 사유 (키·캐시 없음 등). 질문마다 trace에 남긴다.
        self.dense_note = "" if dense else (dense_note or "신경망 임베딩이 설정되지 않았습니다.")
        self.bm25 = BM25Index(chunks)

    @property
    def available_channels(self) -> list[str]:
        return (["dense"] if self.dense else []) + ["bm25"]

    def _in_range(self, cutoff: int) -> list[Chunk]:
        return [c for c in self.chunks if c.has_position_metadata and c.sequence_end <= cutoff]

    def _query_vector(self, query: str, trace: RetrievalTrace) -> np.ndarray | None:
        """질문 임베딩(캐시). 못 쓰면 None과 사유. 한 질문에서 dense·dict 채널이 같은 벡터를 쓴다."""
        if self.dense is None:
            trace.skipped.setdefault("dense", self.dense_note)
            return None
        try:
            return self.dense.embed_query(query)
        except Exception as exc:  # 네트워크·인증 오류: 이 질문만 임베딩 없이 답한다.
            trace.skipped["dense"] = f"질문 임베딩 실패({exc.__class__.__name__}): {exc}"
            return None

    def channel_results(
        self, query: str, cutoff: int, depth: int = CHANNEL_DEPTH, trace: RetrievalTrace | None = None
    ) -> dict[str, list[Chunk]]:
        """채널별 순위 목록. 모든 채널이 점수 계산 전에 cutoff로 후보를 자른다."""
        trace = trace if trace is not None else RetrievalTrace()
        results: dict[str, list[Chunk]] = {}

        vector = self._query_vector(query, trace)
        if vector is not None:
            hits = self.dense.search(vector, cutoff, depth)
            # Chroma의 where 필터가 이미 잘랐지만, 인덱스와 원문이 어긋난 경우까지 막도록 다시 확인한다.
            ranked = [self._by_id.get(pid) for pid, _ in hits]
            results["dense"] = [c for c in ranked if c is not None and c.sequence_end <= cutoff]

        results["bm25"] = [c for c, _ in self.bm25.search(query, cutoff, depth)]

        for name in results:
            trace.use(name)
        return results

    def hybrid(
        self,
        query: str,
        cutoff: int,
        top_k: int = 6,
        boost_characters: list[str] | None = None,
        trace: RetrievalTrace | None = None,
    ) -> list[Chunk]:
        """채널별 순위를 Reciprocal Rank Fusion(`1/(60+rank)`)으로 합친다. 결과마다 찾은 채널을 `channels`에 적는다.

        `boost_characters`가 있으면 그 인물이 (cutoff 시점 사전 기준으로) 나오는 문단에 가산점을 준다.
        """
        if top_k <= 0:
            return []
        scores: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        found_in: dict[str, list[str]] = {}
        for channel, ranked in self.channel_results(query, cutoff, trace=trace).items():
            for rank, chunk in enumerate(ranked):
                by_id[chunk.chunk_id] = chunk
                found_in.setdefault(chunk.chunk_id, []).append(channel)
                scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        if boost_characters:
            # 인물마다(정체가 공개된 인물은 묶어서) cutoff 이하 등장 문단을 사전에서 조회한다.
            appears = [set(self.characters.paragraphs_of([cid], cutoff)) for cid in boost_characters]
            for cid, chunk in by_id.items():
                hits = sum(chunk.sequence_end in seqs for seqs in appears)
                scores[cid] += hits * 0.5 / RRF_K

        ranked_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
        # 복사본에 이 문단을 찾은 채널(dense/bm25)을 적는다. 검색기가 들고 있는 원본은 바꾸지 않는다.
        return [replace(by_id[cid], channels=tuple(found_in[cid])) for cid in ranked_ids]

    # ------------------------------------------------------------ dict 채널

    def _paragraphs(self, seqs: list[int], cutoff: int) -> list[Chunk]:
        # 사전은 cutoff 이하만 돌려주지만, 사전과 원문이 어긋난 경우까지 막도록 다시 확인한다.
        return [c for s in seqs if s <= cutoff and (c := self._by_seq.get(s)) is not None]

    def dict_candidates(self, character_ids: list[str], cutoff: int, together: bool = False) -> list[Chunk]:
        """사전 후보 문단(서술 순서): 인물(들) 중 누구라도 나오는 문단, `together`면 함께 나오는 문단(±1)."""
        if together:
            seqs = self.characters.co_paragraphs(character_ids, cutoff)
        else:
            seqs = self.characters.paragraphs_of(character_ids, cutoff)
        return self._paragraphs(seqs, cutoff)

    def rank_by_question(
        self, candidates: list[Chunk], query: str, cutoff: int, trace: RetrievalTrace | None = None
    ) -> list[Chunk]:
        """사전 후보를 질문과 가까운 순으로. 임베딩: 저장된 문단 벡터와 질문 벡터의 코사인.
        임베딩을 못 쓰면 BM25 점수(허용 범위 통계) → 같은 점수는 seq 순."""
        trace = trace if trace is not None else RetrievalTrace()
        candidates = [c for c in candidates if c.sequence_end <= cutoff]
        if not candidates:
            return []
        vector = self._query_vector(query, trace)
        if vector is not None:
            try:
                stored = self.dense.vectors([c.chunk_id for c in candidates])
            except Exception as exc:
                stored = {}
                trace.notes.append(f"인물 사전 후보 벡터 조회 실패({exc.__class__.__name__})")
            if stored:
                q = np.asarray(vector, dtype=np.float32)
                q = q / (np.linalg.norm(q) or 1.0)

                def sim(c: Chunk) -> float:
                    v = stored.get(c.chunk_id)
                    return float(v @ q / (np.linalg.norm(v) or 1.0)) if v is not None else -1.0

                return sorted(candidates, key=lambda c: (-sim(c), c.sequence_end))
        trace.notes.append("인물 사전 후보는 BM25 점수 순으로 골랐습니다(신경망 임베딩 없음)")
        scores = {c.chunk_id: s for c, s in self.bm25.search(query, cutoff, top_k=len(self.chunks))}
        return sorted(candidates, key=lambda c: (-scores.get(c.chunk_id, 0.0), c.sequence_end))

    def by_dict(
        self,
        character_ids: list[str],
        query: str,
        cutoff: int,
        limit: int,
        together: bool = False,
        trace: RetrievalTrace | None = None,
    ) -> list[Chunk]:
        """dict 채널: 사전 후보 문단 중 질문과 가까운 상위 `limit`개 (관련도 순)."""
        trace = trace if trace is not None else RetrievalTrace()
        if limit <= 0 or not character_ids:
            return []
        candidates = self.dict_candidates(character_ids, cutoff, together)
        if not candidates:
            return []
        trace.use("dict")
        return self.rank_by_question(candidates, query, cutoff, trace)[:limit]

    def by_characters(
        self, character_ids: list[str], cutoff: int, together: bool = False, limit: int = 12
    ) -> list[Chunk]:
        """인물이 나오는 문단을 서술 순서대로 (질문 없이 고르게 `limit`개). 인물 행적 탭·테스트용."""
        out = self.dict_candidates(character_ids, cutoff, together)
        return _spread(out, limit) if len(out) > limit else out

    def first_appearance(self, character_ids: list[str], cutoff: int) -> Chunk | None:
        """첫 등장(한 명) 또는 첫 공동 등장(두 명 이상) 문단: 사전 등장 문단의 최소 seq."""
        seq = self.characters.first_seq(character_ids, cutoff)
        found = self._paragraphs([seq], cutoff) if seq is not None else []
        return found[0] if found else None

    # ------------------------------------------------------------ 주변·범위

    def neighbors(self, chunk: Chunk, cutoff: int, window: int = 1) -> list[Chunk]:
        """원문 문단의 같은 장 앞뒤 `window`문단 (cutoff 이하). 문단이 아닌 근거면 빈 목록."""
        if chunk.sequence_start != chunk.sequence_end or chunk.sequence_end not in self._by_seq:
            return []
        seq = chunk.sequence_end
        out = []
        for s in range(seq - window, seq + window + 1):
            c = self._by_seq.get(s)
            if s == seq or c is None or s > cutoff:
                continue
            if (c.book_number, c.chapter_number) == (chunk.book_number, chunk.chapter_number):
                out.append(c)
        return out

    def recent(self, cutoff: int, n: int = 2) -> list[Chunk]:
        """허용 범위의 마지막 n개 문단. 요약에는 아직 반영되지 않은 가장 최근 장면을 보충한다."""
        return self._in_range(cutoff)[-n:] if n > 0 else []

    def timeline(self, cutoff: int, limit: int = 16) -> list[Chunk]:
        """요약이 없을 때 줄거리용: 허용 범위 전체를 서술 순서로, 장마다 최소 하나씩 고르게 뽑는다."""
        allowed = self._in_range(cutoff)
        if len(allowed) <= limit:
            return allowed
        per_chapter: dict[tuple[int, int], Chunk] = {}
        for c in allowed:
            per_chapter.setdefault((c.book_number, c.chapter_number), c)
        picked = {c.chunk_id for c in per_chapter.values()}
        for c in _spread(allowed, limit):
            if len(picked) >= limit:
                break
            picked.add(c.chunk_id)
        return [c for c in allowed if c.chunk_id in picked]


def _spread(items: list[Chunk], limit: int) -> list[Chunk]:
    if limit <= 0:
        return []
    if len(items) <= limit:
        return items
    step = (len(items) - 1) / max(limit - 1, 1)
    return [items[round(i * step)] for i in range(limit)]
