"""문단 임베딩(Chroma) 채널: pre-filter, 바뀐 문단만 갱신, OpenAI 임베더 재시도, 키 없을 때 BM25 단독 대체.

실제 API는 부르지 않는다. 임베딩은 `FakeEmbedder`, OpenAI 클라이언트는 가짜 객체, Chroma는 임시 디렉터리를 쓴다.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from spoiler_rag import SpoilerSafeRAG, config, prepare, usage
from spoiler_rag.config import SAMPLE_CHARACTERS_PATH as CHARACTERS_PATH
from spoiler_rag.config import SAMPLE_NOVEL_PATH as NOVEL_PATH
from spoiler_rag.config import NovelPaths
from spoiler_rag.corpus import load_novel, paragraph_chunks
from spoiler_rag.embeddings import FakeEmbedder, OpenAIEmbedder, try_create_openai_embedder
from spoiler_rag.characters import CharacterDict
from spoiler_rag.index import DenseIndex, DenseSource
from spoiler_rag.models import Chunk
from spoiler_rag.retriever import RetrievalTrace, SpoilerSafeRetriever


def make_paragraphs(texts: list[str]) -> list[Chunk]:
    return [Chunk(f"P{i + 1:04d}", t, "s", 1, 1, i + 1, i + 1) for i, t in enumerate(texts)]


def built_index(paragraphs: list[Chunk], embedder: FakeEmbedder | None = None, path=None) -> DenseIndex:
    index, reason = DenseSource(embedder or FakeEmbedder(), path, embed_missing=True).build(paragraphs)
    assert index is not None, reason
    return index


@pytest.fixture(scope="module")
def sample_paragraphs() -> list[Chunk]:
    return paragraph_chunks(load_novel(NOVEL_PATH, "s"))


# ------------------------------------------------------------ fake embedder


def test_fake_embedder_is_deterministic_and_normalized():
    a = FakeEmbedder().embed_texts(["리안은 등대에 올랐다", "세라는 항구로 갔다"])
    b = FakeEmbedder().embed_texts(["리안은 등대에 올랐다", "세라는 항구로 갔다"])
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)


def test_fake_embedder_scores_overlapping_text_higher():
    q, near, far = FakeEmbedder().embed_texts(["등대의 불빛", "등대의 불빛이 꺼졌다", "시장에서 생선을 샀다"])
    assert q @ near > q @ far


# ---------------------------------------------------------------- paragraphs


def test_paragraph_chunks_are_one_paragraph_each_with_p_ids(sample_paragraphs):
    corpus = load_novel(NOVEL_PATH, "s")
    assert len(sample_paragraphs) == len(corpus.paragraphs)
    for c, p in zip(sample_paragraphs, corpus.paragraphs):
        assert c.chunk_id == f"P{p.sequence:04d}"
        assert c.sequence_start == c.sequence_end == p.sequence
        assert c.text == p.text


# ---------------------------------------------------------------- pre-filter


def test_dense_results_never_exceed_cutoff(sample_paragraphs, tmp_path):
    index = built_index(sample_paragraphs, path=tmp_path / "chroma")
    corpus = load_novel(NOVEL_PATH, "s")
    q = index.embed_query("회색 기사의 정체는?")
    for cutoff in range(0, corpus.max_sequence + 1):
        for pid, _ in index.search(q, cutoff, k=100):
            assert int(pid[1:]) <= cutoff


def test_prefilter_fills_k_from_allowed_paragraphs_even_if_best_match_is_future():
    # 질문과 똑같은 문단이 미래(seq 5)에 있어도, cutoff=3이면 허용 범위 3개로 결과를 채운다.
    index = built_index(make_paragraphs(["바다", "항구", "시장", "등대", "회색 기사의 정체"]))
    q = index.embed_query("회색 기사의 정체")
    hits = index.search(q, cutoff=3, k=3)
    assert [pid for pid, _ in hits] and all(int(pid[1:]) <= 3 for pid, _ in hits)
    assert len(hits) == 3
    assert index.search(q, cutoff=5, k=1)[0][0] == "P0005"
    assert index.search(q, cutoff=5, k=1)[0][1] == pytest.approx(1.0, abs=1e-4)


def test_fewer_allowed_paragraphs_than_k_returns_only_those():
    index = built_index(make_paragraphs(["가", "나", "다", "라"]))
    q = index.embed_query("가")
    assert len(index.search(q, cutoff=2, k=10)) == 2
    assert index.search(q, cutoff=0, k=10) == []


def test_query_embedding_is_cached_in_memory():
    emb = FakeEmbedder()
    index = built_index(make_paragraphs(["가", "나", "다"]), emb)
    before = len(emb.calls)
    for cutoff in (1, 2, 3):
        index.search(index.embed_query("같은 질문"), cutoff)
    assert len(emb.calls) == before + 1


def test_vectors_returns_stored_embeddings_by_id():
    emb = FakeEmbedder()
    paras = make_paragraphs(["등대", "항구"])
    index = built_index(paras, emb)
    got = index.vectors(["P0002", "P0001"])
    assert set(got) == {"P0001", "P0002"}
    assert np.allclose(got["P0001"], FakeEmbedder().embed_texts(["등대"])[0], atol=1e-5)


# ----------------------------------------------------------------- 갱신·영속


def test_only_changed_paragraphs_are_reembedded(tmp_path):
    path = tmp_path / "chroma"
    first = FakeEmbedder()
    built_index(make_paragraphs(["첫 문단", "둘째 문단", "셋째 문단"]), first, path)
    assert first.calls == [3]

    second = FakeEmbedder()
    index = DenseIndex(path, second.model)
    edited = make_paragraphs(["첫 문단", "둘째 문단이 바뀜", "셋째 문단"])
    assert [p.chunk_id for p in index.missing(edited)] == ["P0002"]
    report = index.sync(edited, second)
    assert (report.embedded, report.removed) == (1, 0)
    assert second.calls == [1]


def test_removed_paragraphs_are_deleted(tmp_path):
    path = tmp_path / "chroma"
    index = built_index(make_paragraphs(["가", "나", "다"]), path=path)
    report = index.sync(make_paragraphs(["가", "나"]), FakeEmbedder())
    assert report.removed == 1 and index.count() == 2


def test_index_for_another_model_is_not_reused(tmp_path):
    path = tmp_path / "chroma"
    built_index(make_paragraphs(["가", "나"]), FakeEmbedder(model="model-a"), path)
    other = DenseIndex(path, "model-b")
    assert other.count() == 0
    with pytest.raises(ValueError):
        other.sync(make_paragraphs(["가"]), FakeEmbedder(model="model-a"))


def test_app_mode_does_not_embed_missing_paragraphs(tmp_path):
    emb = FakeEmbedder()
    index, reason = DenseSource(emb, tmp_path / "chroma").build(make_paragraphs(["가", "나"]))
    assert index is None and "--embed" in reason
    assert emb.calls == []  # 인덱스가 없다고 해서 전체 임베딩을 몰래 하지 않는다.
    assert not (tmp_path / "chroma").exists()  # 빈 디렉터리도 만들지 않는다.


def test_existing_index_is_used_without_embedding_paragraphs(tmp_path):
    path = tmp_path / "chroma"
    paras = make_paragraphs(["가", "나", "다"])
    built_index(paras, path=path)
    emb = FakeEmbedder()
    index, _ = DenseSource(emb, path).build(paras)
    assert index is not None and emb.calls == []


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows 전용 chromadb 문제")
def test_non_ascii_index_path_is_rejected_instead_of_silently_breaking(tmp_path):
    from spoiler_rag.index import UnsafeIndexPathError

    with pytest.raises(UnsafeIndexPathError):
        DenseIndex(tmp_path / "무정" / "chroma", "m")
    assert not (tmp_path / "무정").exists()


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows 전용 chromadb 문제")
def test_index_that_cannot_be_opened_falls_back_to_bm25(tmp_path):
    source = DenseSource(FakeEmbedder(), tmp_path / "무정" / "chroma", embed_missing=True)
    index, reason = source.build(make_paragraphs(["가"]))
    assert index is None and "열 수 없습니다" in reason


def test_dense_source_without_embedder_reports_reason():
    index, reason = DenseSource(None, reason="OPENAI_API_KEY가 설정되어 있지 않습니다.").build(make_paragraphs(["가"]))
    assert index is None and "OPENAI_API_KEY" in reason


# ------------------------------------------------------------ OpenAIEmbedder


class FakeOpenAIClient:
    """embeddings.create를 흉내 낸다. 응답 순서를 뒤집어 index로 다시 정렬하는지 확인한다."""

    def __init__(self, failures: list[Exception] | None = None, dim: int = 8):
        self.failures = list(failures or [])
        self.batches: list[list[str]] = []
        self.dim = dim
        self.embeddings = self

    def create(self, *, model, input):
        if self.failures:
            raise self.failures.pop(0)
        self.batches.append(list(input))
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t))] + [float(i + 1)] * (self.dim - 1))
            for i, t in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)), usage=SimpleNamespace(prompt_tokens=len(input) * 3))


class StatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def test_openai_embedder_batches_orders_and_normalizes(tmp_path):
    client = FakeOpenAIClient()
    log = usage.UsageLogger(tmp_path / "usage.jsonl")
    emb = OpenAIEmbedder("text-embedding-3-small", client=client, usage=log, task="embedding:corpus")
    texts = [f"문단{i}" for i in range(250)] + [""]
    vectors = emb.embed_texts(texts)

    assert [len(b) for b in client.batches] == [100, 100, 51]
    assert " " in client.batches[-1]  # 빈 문자열은 공백으로 바꿔 보낸다.
    assert vectors.shape == (251, 8)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    # 응답이 뒤집혀 와도 입력 순서대로 놓인다: 두 번째 성분이 배치 안 위치(i+1)에 비례한다.
    assert vectors[1, 1] > vectors[0, 1]
    assert emb.total_tokens == 251 * 3
    records = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 3
    assert records[0]["task"] == "embedding:corpus" and records[0]["model"] == "text-embedding-3-small"
    assert sum(r["input_tokens"] for r in records) == 251 * 3


def test_openai_embedder_retries_with_exponential_backoff():
    sleeps: list[float] = []
    client = FakeOpenAIClient(failures=[StatusError(429), StatusError(500), StatusError(503)])
    OpenAIEmbedder(client=client, sleep=sleeps.append, base_delay=1.0).embed_texts(["가"])
    assert sleeps == [1.0, 2.0, 4.0]


def test_openai_embedder_does_not_retry_auth_errors():
    sleeps: list[float] = []
    emb = OpenAIEmbedder(client=FakeOpenAIClient(failures=[StatusError(401)]), sleep=sleeps.append)
    with pytest.raises(StatusError):
        emb.embed_texts(["가"])
    assert sleeps == []


def test_openai_embedder_does_not_retry_when_credits_run_out():
    # 크레딧 부족도 429로 오지만 기다려도 풀리지 않는다.
    out_of_credits = StatusError(429)
    out_of_credits.code = "insufficient_quota"
    sleeps: list[float] = []
    emb = OpenAIEmbedder(client=FakeOpenAIClient(failures=[out_of_credits]), sleep=sleeps.append)
    with pytest.raises(StatusError):
        emb.embed_texts(["가"])
    assert sleeps == []


def test_openai_embedder_gives_up_after_max_retries():
    emb = OpenAIEmbedder(client=FakeOpenAIClient(failures=[StatusError(429)] * 3), sleep=lambda _: None, max_retries=2)
    with pytest.raises(StatusError):
        emb.embed_texts(["가"])


def test_missing_key_means_no_embedder(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("spoiler_rag.embeddings.load_env", lambda: None)  # .env에 키가 있어도 무시
    embedder, reason = try_create_openai_embedder()
    assert embedder is None and "OPENAI_API_KEY" in reason


# ------------------------------------------------------- BM25 단독 대체 (fallback)


def test_bm25_is_paragraph_level_and_prefiltered(sample_paragraphs):
    from spoiler_rag.index import BM25Index

    bm25 = BM25Index(sample_paragraphs)
    for cutoff in (0, 5, 17, 30):
        for c, _ in bm25.search("회색 기사", cutoff, top_k=50):
            assert c.sequence_start == c.sequence_end <= cutoff


def test_without_dense_the_pipeline_answers_with_bm25_and_records_why(tmp_path):
    log = tmp_path / "queries.jsonl"
    rag = SpoilerSafeRAG.build(
        NOVEL_PATH, CHARACTERS_PATH, log_path=log, dense=DenseSource(None, reason="OPENAI_API_KEY가 설정되어 있지 않습니다.")
    )
    assert rag.retriever.available_channels == ["bm25"]
    answer = rag.ask("등대의 불은 왜 중요해?", rag.progress_for(1, 4), use_llm=False)
    assert answer.evidence
    assert all(c.chunk_id.startswith("P") for c in answer.evidence if c.content_type == "raw_chunk")
    assert answer.channels == ["bm25"]
    assert "OPENAI_API_KEY" in answer.retrieval_note
    record = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert record["channels"] == ["bm25"]
    assert "OPENAI_API_KEY" in record["skipped_channels"]["dense"]


def test_default_build_has_no_dense_channel():
    rag = SpoilerSafeRAG.build(NOVEL_PATH, CHARACTERS_PATH)
    assert rag.retriever.dense is None
    assert rag.retriever.available_channels == ["bm25"]


def test_dense_channel_is_used_when_available():
    rag = SpoilerSafeRAG.build(NOVEL_PATH, CHARACTERS_PATH, dense=DenseSource(FakeEmbedder(), embed_missing=True))
    answer = rag.ask("등대의 불은 왜 중요해?", rag.progress_for(1, 4), use_llm=False)
    assert answer.channels == ["dense", "bm25"]
    assert answer.retrieval_note == ""


class FailingQueryEmbedder(FakeEmbedder):
    """색인(여러 텍스트)은 되지만 질문(텍스트 1개) 임베딩은 네트워크 오류를 낸다."""

    def embed_texts(self, texts):
        if len(texts) == 1:
            raise ConnectionError("network down")
        return super().embed_texts(texts)


def test_query_embedding_failure_falls_back_to_bm25_for_that_question(sample_paragraphs):
    index, _ = DenseSource(FailingQueryEmbedder(), embed_missing=True).build(sample_paragraphs)
    retriever = SpoilerSafeRetriever(sample_paragraphs, CharacterDict.empty(), index)
    trace = RetrievalTrace()
    assert retriever.hybrid("등대", sample_paragraphs[-1].sequence_end, trace=trace)
    assert trace.channels == ["bm25"]
    assert "질문 임베딩 실패" in trace.skipped["dense"]


# -------------------------------------------------------- prepare 임베딩 단계


@pytest.fixture
def tmp_paths(tmp_path) -> NovelPaths:
    return NovelPaths(NOVEL_PATH, tmp_path, tmp_path / "characters.json", tmp_path / "summaries.json", None)


def test_prepare_dry_run_and_default_never_call_the_api(tmp_paths, monkeypatch, capsys):
    def explode(*_, **__):
        raise AssertionError("dry-run 또는 --embed 없이 API 클라이언트를 만들었다")

    monkeypatch.setattr(prepare, "try_create_openai_embedder", explode)
    corpus = load_novel(NOVEL_PATH, "s")
    model = config.DEFAULT_EMBEDDING_MODEL
    assert prepare.embed_corpus(corpus, tmp_paths, model, run=False, dry_run=True, rebuild=False) is False
    assert prepare.embed_corpus(corpus, tmp_paths, model, run=True, dry_run=True, rebuild=False) is False
    assert prepare.embed_corpus(corpus, tmp_paths, model, run=False, dry_run=False, rebuild=False) is False
    out = capsys.readouterr().out
    assert f"문단 {len(corpus.paragraphs)}개" in out
    assert "토큰" in out and "--dry-run" in out and "--embed" in out
    assert not tmp_paths.chroma_dir.exists()


def test_prepare_embed_writes_index_and_then_reuses_it(tmp_paths, monkeypatch, capsys):
    model = "fake-dense"
    created: list[FakeEmbedder] = []

    def fake_create(model, usage=None, task=""):
        created.append(FakeEmbedder(model=model))
        return created[-1], ""

    monkeypatch.setattr(prepare, "try_create_openai_embedder", fake_create)
    corpus = load_novel(NOVEL_PATH, "s")
    assert prepare.embed_corpus(corpus, tmp_paths, model, run=True, dry_run=False, rebuild=False)
    assert tmp_paths.chroma_dir.exists()
    assert sum(created[0].calls) == len(corpus.paragraphs)
    assert DenseIndex(tmp_paths.chroma_dir, model).count() == len(corpus.paragraphs)

    assert prepare.embed_corpus(corpus, tmp_paths, model, run=True, dry_run=False, rebuild=False)
    assert len(created) == 1  # 인덱스가 최신이면 클라이언트를 만들지도 않는다.
    assert "최신" in capsys.readouterr().out


# --------------------------------------------------------------------- usage


def test_cost_is_unknown_until_the_price_is_filled_in(monkeypatch):
    monkeypatch.setitem(config.PRICES_USD_PER_MTOK, "m", {"input": None})
    assert usage.estimate_cost("m", 1000) is None
    assert "단가 미입력" in usage.describe_cost("m", 1000)
    monkeypatch.setitem(config.PRICES_USD_PER_MTOK, "m", {"input": 2.0})
    assert usage.estimate_cost("m", 500_000) == pytest.approx(1.0)


def test_token_estimate_counts_korean_heavier_than_ascii():
    assert usage.estimate_tokens(["가나다라"]) > usage.estimate_tokens(["abcd"])


def test_env_loader_does_not_override_existing_variables(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('export SPOILER_TEST_A="from file"\nSPOILER_TEST_B=file\nSPOILER_TEST_EMPTY=\n', encoding="utf-8")
    monkeypatch.delenv("SPOILER_TEST_A", raising=False)
    monkeypatch.setenv("SPOILER_TEST_B", "already set")
    monkeypatch.delenv("SPOILER_TEST_EMPTY", raising=False)
    config.load_env(env)
    import os

    assert os.environ["SPOILER_TEST_A"] == "from file"
    assert os.environ["SPOILER_TEST_B"] == "already set"
    assert "SPOILER_TEST_EMPTY" not in os.environ
    monkeypatch.delenv("SPOILER_TEST_A", raising=False)
