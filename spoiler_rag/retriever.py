"""진행도 경계를 지키는 검색기 모음.

모든 메서드는 `cutoff`를 필수 인자로 받는다. 검색 경로별로 경계를 적용하고,
최종 결과는 파이프라인에서 firewall을 한 번 더 통과한다.

`hybrid`는 채널 방식이다. 채널마다 pre-filter가 걸린 순위 목록을 만들고 RRF로 합친다.
- `dense`: 신경망 임베딩 코사인 유사도 (임베딩을 못 쓰면 빠지고 사유를 trace에 남긴다)
- `bm25`: 키워드 BM25
- `dict`: 인물 사전의 등장 문단 (단계 5에서 추가)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .characters import CharacterDict
from .index import BM25Index, DenseIndex
from .models import Chunk

RRF_K = 60
CHANNEL_DEPTH = 20  # 채널마다 RRF에 넣는 순위 목록 길이 (문단 수)
CHANNEL_LABELS = {"dense": "신경망 임베딩", "bm25": "BM25", "dict": "인물 사전"}


@dataclass
class RetrievalTrace:
    """질문 하나의 검색 기록: 실제로 쓴 채널과, 빠진 채널의 사유."""

    channels: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)

    def note(self) -> str:
        return "; ".join(f"{CHANNEL_LABELS.get(ch, ch)} 제외: {why}" for ch, why in self.skipped.items())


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

    def channel_results(
        self, query: str, cutoff: int, depth: int = CHANNEL_DEPTH, trace: RetrievalTrace | None = None
    ) -> dict[str, list[Chunk]]:
        """채널별 순위 목록. 모든 채널이 점수 계산 전에 cutoff로 후보를 자른다."""
        trace = trace if trace is not None else RetrievalTrace()
        results: dict[str, list[Chunk]] = {}

        if self.dense is None:
            trace.skipped["dense"] = self.dense_note
        else:
            try:
                vector = self.dense.embed_query(query)
            except Exception as exc:  # 네트워크·인증 오류: 이 질문만 dense 없이 답한다.
                trace.skipped["dense"] = f"질문 임베딩 실패({exc.__class__.__name__}): {exc}"
            else:
                hits = self.dense.search(vector, cutoff, depth)
                # Chroma의 where 필터가 이미 잘랐지만, 인덱스와 원문이 어긋난 경우까지 막도록 다시 확인한다.
                ranked = [self._by_id.get(pid) for pid, _ in hits]
                results["dense"] = [c for c in ranked if c is not None and c.sequence_end <= cutoff]

        results["bm25"] = [c for c, _ in self.bm25.search(query, cutoff, depth)]

        for name in results:
            if name not in trace.channels:
                trace.channels.append(name)
        return results

    def hybrid(
        self,
        query: str,
        cutoff: int,
        top_k: int = 6,
        boost_characters: list[str] | None = None,
        trace: RetrievalTrace | None = None,
    ) -> list[Chunk]:
        """채널별 순위를 Reciprocal Rank Fusion(`1/(60+rank)`)으로 합친다.

        `boost_characters`가 있으면 그 인물이 (cutoff 시점 사전 기준으로) 나오는 문단에 가산점을 준다.
        """
        scores: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for ranked in self.channel_results(query, cutoff, trace=trace).values():
            for rank, chunk in enumerate(ranked):
                by_id[chunk.chunk_id] = chunk
                scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        if boost_characters:
            # 인물마다(정체가 공개된 인물은 묶어서) cutoff 이하 등장 문단을 사전에서 조회한다.
            appears = [set(self.characters.paragraphs_of([cid], cutoff)) for cid in boost_characters]
            for cid, chunk in by_id.items():
                hits = sum(chunk.sequence_end in seqs for seqs in appears)
                scores[cid] += hits * 0.5 / RRF_K

        ranked_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
        return [by_id[cid] for cid in ranked_ids]

    def _paragraphs(self, seqs: list[int], cutoff: int) -> list[Chunk]:
        # 사전은 cutoff 이하만 돌려주지만, 사전과 원문이 어긋난 경우까지 막도록 다시 확인한다.
        return [c for s in seqs if s <= cutoff and (c := self._by_seq.get(s)) is not None]

    def by_characters(
        self, character_ids: list[str], cutoff: int, together: bool = False, limit: int = 12
    ) -> list[Chunk]:
        """인물이 나오는 문단을 서술 순서대로 반환한다 (인물 사전 조회).

        `together=True`면 모두가 함께 나오는 문단(같은 문단 또는 ±1문단)만. 많으면 고르게 `limit`개를 뽑는다.
        (단계 5에서 질문 임베딩 유사도 순 선별로 바뀐다.)
        """
        if together:
            seqs = self.characters.co_paragraphs(character_ids, cutoff)
        else:
            seqs = self.characters.paragraphs_of(character_ids, cutoff)
        out = self._paragraphs(seqs, cutoff)
        return _spread(out, limit) if len(out) > limit else out

    def first_appearance(self, character_ids: list[str], cutoff: int) -> Chunk | None:
        """첫 등장(한 명) 또는 첫 공동 등장(두 명 이상) 문단."""
        seq = self.characters.first_seq(character_ids, cutoff)
        found = self._paragraphs([seq], cutoff) if seq is not None else []
        return found[0] if found else None

    def recent(self, cutoff: int, n: int = 2) -> list[Chunk]:
        """허용 범위의 마지막 n개 chunk. 요약에는 아직 반영되지 않은 가장 최근 장면을 보충한다."""
        return self._in_range(cutoff)[-n:]

    def timeline(self, cutoff: int, limit: int = 16) -> list[Chunk]:
        """줄거리 요약용: 허용 범위 전체를 서술 순서로, 장마다 최소 하나씩 고르게 뽑는다."""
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
