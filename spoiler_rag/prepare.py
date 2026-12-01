"""소설 하나를 질의 가능한 상태로 준비한다: 구조 인식 → 신경망 임베딩 → 인물 사전 추출 → 요약 생성.

    python -m spoiler_rag.prepare                                  # .env의 SPOILER_RAG_NOVEL(기본: 샘플 소설)
    python -m spoiler_rag.prepare --dry-run                        # API를 부르지 않고 예상 토큰·비용만 출력
    python -m spoiler_rag.prepare --embed                          # 문단·의도 예시 임베딩(Chroma) 생성 (OpenAI, 비용 발생)
    python -m spoiler_rag.prepare --extract --until 5              # 인물 사전을 앞 5개 장까지 추출 (Claude, 비용 발생)
    python -m spoiler_rag.prepare --summarize                      # 10장 구간 요약을 Claude로 생성 (비용 발생, 없으면 추출식)
    python -m spoiler_rag.prepare --novel data/novels/내소설.txt    # 다른 소설
    python -m spoiler_rag.prepare --novel data/novels/mujeong --no-llm  # 나뉜 파일(PDF·txt)이 든 폴더, 구조만 확인
    python -m spoiler_rag.prepare --rebuild                        # 사전·요약·임베딩을 처음부터 다시

이미 처리한 부분은 건너뛰므로 여러 번 실행해도 된다(run_app.bat이 앱 시작 전에 매번 실행한다).
비용이 드는 단계는 플래그를 붙였을 때만 API를 부른다(불변 규칙 10). 플래그가 없으면 예상치만 보여 준다.
- 임베딩 `--embed`: 캐시가 없으면 앱은 BM25만으로 검색한다.
- 인물 사전 `--extract`(`--until N`): 장 순서 추출(`extraction.py`), 장마다 저장·이어서 하기. 손으로 만든 사전
  (`SPOILER_RAG_CHARACTERS`, 샘플 소설은 `data/sample_characters.json`)을 쓰면 추출하지 않는다.
- 요약: 장 요약은 인물 사전의 추출 결과를 쓴다(없는 장은 추출식). 10장 구간 요약은 `--summarize`면 Claude,
  아니면 추출식. 사전이 바뀌면 구간 요약 캐시가 무효가 되므로, 앱을 켤 때마다 Claude 요약이 다시 돌지 않도록
  기본값을 추출식으로 둔다. `--dry-run`은 Claude 구간 요약의 예상 비용도 보여 준다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .build_summaries import build_summaries
from .config import (
    DEFAULT_EMBEDDING_MODEL,
    INTENT_EXAMPLES_PATH,
    MANUAL_CHARACTERS,
    PATHS,
    USAGE_LOG_PATH,
    NovelPaths,
    paths_for,
)
from .corpus import Corpus, load_novel, paragraph_chunks
from .embeddings import try_create_openai_embedder
from .extraction import extract_characters
from .index import DenseIndex, UnsafeIndexPathError, check_index_path
from .intents import INTENTS, IntentIndex, load_examples
from .llm import DEFAULT_MODEL
from .sources import load_source
from .answer import load_sources
from .prompts import SUMMARY_SYSTEM_PROMPT, build_summary_prompt, format_evidence
from .summaries import DerivedBuilder, ExtractiveSummarizer, Summarizer, SummaryStore, try_create_summarizer
from .usage import UsageLogger, describe_cost, estimate_tokens

STRUCTURE_LABELS = {
    "markup": "# 권 / ## 장 표기",
    "detected_headings": "장 제목 줄 자동 인식",
    "auto_split": "장 제목을 찾지 못해 문단 수로 자동 분할",
    "pdf_dividers": "PDF의 장 구분 기호로 나눔",
    "mixed": "파일마다 다름 (아래 파일별 결과 참고)",
}
LAYOUT_LABELS = {
    "single_file": "파일 1개",
    "markup_concat": "파일마다 적힌 # 권 표기대로 이어 붙임",
    "file_per_book": "파일마다 장 번호가 1부터 다시 시작 → 파일 1개 = 1권",
    "continuous": "한 작품을 나눈 파일 → 한 권으로 합치고 장 번호를 이어 매김",
}


def print_source_report(corpus, paths: NovelPaths) -> None:
    """PDF·폴더 입력의 파일별 처리 결과를 보여 주고, 합친 본문을 미리보기 파일로 저장한다."""
    report = corpus.source
    if report is None:
        return
    print(f"파일 {len(report.files)}개: {LAYOUT_LABELS[report.layout]}")
    for f in report.files:
        where = f"{f.book}권 " if report.layout == "file_per_book" else ""
        span = f"{where}{f.first_chapter}~{f.last_chapter}장" if f.chapters else "장 없음"
        print(f"  - {f.name}: {span} ({f.chapters}장, 문단 {f.paragraphs}개, {STRUCTURE_LABELS[f.structure]})")
        if f.dropped:
            shown = " / ".join(f.dropped[:3]) + (f" 외 {len(f.dropped) - 3}줄" if len(f.dropped) > 3 else "")
            print(f"      본문에서 뺀 줄: {shown}")
    for w in report.warnings:
        print(f"  [확인 필요] {w}")
    text, _ = load_source(paths.novel)
    preview = paths.derived_dir / "source_preview.txt"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text(text, encoding="utf-8")
    print(f"합친 본문 미리보기: {preview}  (장·문단이 제대로 나뉘었는지 확인하세요)")


def embed_corpus(corpus: Corpus, paths: NovelPaths, model: str, run: bool, dry_run: bool, rebuild: bool) -> bool:
    """문단 임베딩을 Chroma(`chroma/` 컬렉션 `paragraphs`)에 넣는다. 바뀐 문단만 계산한다. 최신이면 True."""
    paragraphs = paragraph_chunks(corpus)
    path = paths.chroma_dir
    try:
        check_index_path(path)  # 한글 경로는 dry-run에서도 미리 알린다.
    except UnsafeIndexPathError as exc:
        print(f"[임베딩] 건너뜀: {exc}")
        print("        소설 폴더·파일 이름을 영문으로 바꾸세요(예: data/novels/mujeong). 그동안 검색은 BM25만 씁니다.")
        return False
    # 읽기만 할 때(dry-run, --embed 없음)는 인덱스가 없어도 디렉터리를 만들지 않는다.
    index = DenseIndex(path, model) if path.exists() or (run and not dry_run) else None
    if index is not None and rebuild and run and not dry_run:
        index.reset()
    todo = paragraphs if index is None or rebuild else index.missing(paragraphs)
    print(
        f"[임베딩] {model} · 문단 {len(paragraphs)}개 · 인덱스 재사용 {len(paragraphs) - len(todo)}개 · "
        f"새로 계산 {len(todo)}개"
    )
    if not todo:
        print("  임베딩 인덱스가 최신입니다.")
        return True

    chars = sum(len(p.text) for p in todo)
    tokens = estimate_tokens(p.text for p in todo)
    print(f"  예상: {chars:,}자 → 약 {tokens:,} 토큰 (글자 수 기반 어림값) · {describe_cost(model, tokens)}")
    if dry_run:
        print("  --dry-run: API를 호출하지 않았습니다.")
        return False
    if not run:
        print("  비용이 드는 단계라 자동으로 실행하지 않습니다. 예상치를 확인한 뒤 `--embed`를 붙여 실행하세요.")
        print("  임베딩 인덱스가 없는 동안 질문 모드는 BM25만으로 검색합니다.")
        return False

    usage = UsageLogger(USAGE_LOG_PATH)
    embedder, reason = try_create_openai_embedder(model, usage=usage, task="embedding:corpus")
    if embedder is None:
        print(f"[건너뜀] 임베딩을 만들 수 없습니다: {reason}")
        return False

    def on_progress(done: int, total: int) -> None:
        print(f"  {done}/{total} 완료 · 누적 {embedder.total_tokens:,} 토큰")

    try:
        report = index.sync(paragraphs, embedder, on_progress=on_progress)
    except Exception as exc:
        print(f"[중단] 임베딩 API 오류({exc.__class__.__name__}): {exc}")
        print("       다시 실행하면 남은 문단만 이어서 계산합니다.")
        return False
    print(
        f"임베딩 완료: 문단 {report.embedded}개 계산 · {report.removed}개 삭제 · 실제 {embedder.total_tokens:,} 토큰 "
        f"(어림값 {tokens:,}) · {describe_cost(model, embedder.total_tokens)} · 저장 {path}"
    )
    return True


def embed_intents(paths: NovelPaths, model: str, run: bool, dry_run: bool, examples_path=INTENT_EXAMPLES_PATH) -> bool:
    """의도 예시 질문을 같은 Chroma 디렉터리의 컬렉션 `intents`에 넣는다(§5.2). 바뀐 예시만 계산한다. 최신이면 True."""
    if not Path(examples_path).exists():
        print(f"[의도 예시] 파일이 없어 건너뜁니다: {examples_path} (의도 분류는 키워드 규칙)")
        return False
    examples = load_examples(examples_path)
    path = paths.chroma_dir
    try:
        check_index_path(path)
    except UnsafeIndexPathError as exc:
        print(f"[의도 예시] 건너뜀: {exc}")
        return False
    index = IntentIndex(path, model) if path.exists() or (run and not dry_run) else None
    if index is not None and not dry_run:
        fixed = index.update_metadata(examples)  # 인물 수 메타데이터만 채운다(벡터 그대로, API 호출 없음)
        if fixed:
            print(f"[의도 예시] 메타데이터 갱신 {fixed}개 (인물 수, 재임베딩 없음)")
    todo = examples if index is None else index.missing(examples)
    stale = [] if index is None else index.stale(examples)
    counts = " · ".join(f"{i} {sum(e.intent == i for e in examples)}" for i in INTENTS)
    print(f"[의도 예시] {model} · 예시 {len(examples)}개({counts}) · 새로 계산 {len(todo)}개 · 지울 것 {len(stale)}개")
    if not todo and not stale:
        print("  의도 예시 임베딩이 최신입니다.")
        return True
    tokens = estimate_tokens(e.text for e in todo)
    print(f"  예상: {sum(len(e.text) for e in todo):,}자 → 약 {tokens:,} 토큰 · {describe_cost(model, tokens)}")
    if dry_run:
        print("  --dry-run: API를 호출하지 않았습니다.")
        return False
    if not run:
        print("  `--embed`를 붙이면 만듭니다. 그동안 의도 분류는 키워드 규칙을 씁니다.")
        return False
    embedder, reason = try_create_openai_embedder(model, usage=UsageLogger(USAGE_LOG_PATH), task="embedding:intents")
    if embedder is None:
        print(f"[건너뜀] 의도 예시를 임베딩할 수 없습니다: {reason}")
        return False
    try:
        done = index.sync(examples, embedder)
    except Exception as exc:
        print(f"[중단] 임베딩 API 오류({exc.__class__.__name__}): {exc}")
        return False
    print(
        f"의도 예시 임베딩 완료: {done}개 계산 · {len(stale)}개 삭제 · 실제 {embedder.total_tokens:,} 토큰 · "
        f"{describe_cost(model, embedder.total_tokens)}"
    )
    return True


def estimate_summaries(paths: NovelPaths, characters: Path | None, model: str, rebuild: bool) -> None:
    """Claude 구간 요약의 예상 토큰·비용 (API 호출 없음). 입력 = 그 구간 장 요약 + 앞 구간 요약 + 지시문."""
    corpus, chunks, chars = load_sources(paths.novel, characters)
    store = SummaryStore() if rebuild else SummaryStore.load(paths.summaries)
    builder = DerivedBuilder(corpus, chunks, chars, _ClaudeLike(), store)
    todo = builder.pending()
    from_dict = len(chars.chapter_summary_list)
    print(
        f"[구간 요약] 장 {len(corpus.chapters)}개(사전의 장 요약 {from_dict}개) · 구간 {len(builder.segments)}개 · "
        f"Claude로 새로 만들 구간 {len(todo)}개"
    )
    if not todo:
        return
    prompts = [
        SUMMARY_SYSTEM_PROMPT + build_summary_prompt(seg.label, format_evidence(ev), ["x" * 600], None)
        for seg, ev in todo
    ]
    tokens_in = estimate_tokens(prompts)
    tokens_out = estimate_tokens(["가" * 700] * len(todo))  # 5~8문장 + 인용, 넉넉히
    print(
        f"  예상: 입력 약 {tokens_in:,} 토큰 · 출력 약 {tokens_out:,} 토큰 (검증 실패 시 재생성 1회 별도) · "
        f"{describe_cost(model, tokens_in, tokens_out)}"
    )
    print("  Claude 구간 요약은 `--summarize`를 붙였을 때만 만듭니다. 없으면 추출식(장 요약 첫 문장 모음)을 씁니다.")


class _ClaudeLike:
    """예상치 계산용: 추출식 레코드도 다시 만들 대상으로 세게 하는 이름뿐인 요약기."""

    model = "claude"

    def summarize(self, task, feedback=None):  # pragma: no cover - 호출되지 않는다
        raise RuntimeError("dry-run")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="소설 준비: 구조 인식 + 문단 임베딩 + 요약 생성")
    p.add_argument("--novel", help="소설 파일(.txt/.pdf) 또는 나뉜 파일이 든 폴더 (기본: .env의 SPOILER_RAG_NOVEL 또는 샘플)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    p.add_argument("--embed", action="store_true", help="문단 임베딩 인덱스(Chroma)를 만든다 (OpenAI API, 비용 발생)")
    p.add_argument("--dry-run", action="store_true", help="API를 부르지 않고 예상 토큰·비용만 출력")
    p.add_argument("--extract", action="store_true", help="인물 사전을 장 순서로 추출한다 (Claude API, 비용 발생)")
    p.add_argument("--until", type=int, help="사전 추출을 앞에서 N번째 장까지만")
    p.add_argument("--summarize", action="store_true", help="10장 구간 요약을 Claude로 생성한다 (비용 발생, 없으면 추출식)")
    p.add_argument("--no-llm", action="store_true", help="Claude를 쓰지 않음 (--extract·--summarize 무시)")
    p.add_argument("--rebuild", action="store_true", help="요약·임베딩(과 --extract면 사전)을 처음부터 다시 생성")
    args = p.parse_args()

    paths = paths_for(args.novel, MANUAL_CHARACTERS) if args.novel else PATHS
    if not paths.novel.exists():
        sys.exit(f"소설 파일이나 폴더가 없습니다: {paths.novel}")

    corpus = load_novel(paths.novel, paths.novel.stem)
    print(f"소설: {paths.novel.name} · {len(corpus.books())}권 {len(corpus.chapters)}장 · 문단 {len(corpus.paragraphs)}개")
    print(f"구조: {STRUCTURE_LABELS[corpus.structure]}")
    print_source_report(corpus, paths)
    print(f"파생 데이터 위치: {paths.derived_dir}\n")

    # 1) 문단 임베딩 (Chroma)
    embed_corpus(corpus, paths, args.embedding_model, args.embed, args.dry_run, args.rebuild)
    embed_intents(paths, args.embedding_model, args.embed, args.dry_run)
    print()

    # 2) 인물 사전: 손으로 만든 사전을 지정했으면 그것, 아니면 장 순서 자동 추출
    if paths.manual_characters:
        print(f"[사전] 손으로 만든 인물 사전을 사용합니다: {paths.manual_characters}")
    else:
        extract_characters(
            corpus,
            paths.auto_characters,
            args.model,
            run=args.extract and not args.no_llm,
            dry_run=args.dry_run,
            until=args.until,
            rebuild=args.rebuild and args.extract,
        )
    print()
    characters = paths.characters if paths.characters.exists() else None
    if args.dry_run or (args.summarize and not args.no_llm):
        estimate_summaries(paths, characters, args.model, args.rebuild)
    if args.dry_run:
        print("  --dry-run: Claude를 호출하지 않았고 요약 캐시도 저장하지 않았습니다.")
        return

    # 3) 구간 요약 (장 요약·사전이 바뀌었으면 입력 해시가 달라져 자동으로 다시 만든다)
    summarizer: Summarizer = ExtractiveSummarizer()
    if args.summarize and not args.no_llm:
        created, reason = try_create_summarizer(args.model, usage=UsageLogger(USAGE_LOG_PATH))
        if created is None:
            print(f"[알림] 요약은 추출식으로 만듭니다: {reason}")
        else:
            summarizer = created
    build_summaries(paths.novel, characters, paths.summaries, summarizer, args.rebuild)
    print("\n준비 완료. 앱 실행: run_app.bat 또는 .\\.conda\\python.exe -m streamlit run app.py")
    if paths.novel != PATHS.novel:
        print(f"[참고] 앱에서 이 소설을 쓰려면 .env에 SPOILER_RAG_NOVEL={paths.novel} 를 적으세요.")


if __name__ == "__main__":
    main()
