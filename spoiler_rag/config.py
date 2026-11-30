"""경로 설정.

`.env` 또는 환경 변수로 바꿀 수 있다.

    SPOILER_RAG_NOVEL=data/novels/내소설.txt   # 사용할 소설 (기본: 샘플 소설). .pdf 파일이나 나뉜 파일이 든 폴더도 된다.
    SPOILER_RAG_ENTITIES=data/내사전.json      # (선택) 손으로 만든 인물·별칭 사전. 없으면 자동 추출 사전을 쓴다.

파생 데이터(자동 추출 사전, 요약 캐시, 임베딩 인덱스)는 작품마다 `data/derived/<소설 파일·폴더 이름>/`에 저장된다.
신경망 임베딩(Chroma `data/derived/<작품>/chroma/`)에는 `.env`의 `OPENAI_API_KEY`가 필요하다. 없으면 검색은 BM25만으로 동작한다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ENV_PATH = ROOT / ".env"


def load_env(path: Path = ENV_PATH) -> None:
    """프로젝트 루트의 .env를 읽어 환경 변수로 넣는다(python-dotenv). 이미 설정된 환경 변수는 덮어쓰지 않고,
    값이 빈 항목은 넣지 않는다."""
    if not path.is_file():
        return
    from dotenv import dotenv_values

    for key, value in dotenv_values(path, encoding="utf-8-sig").items():
        if key and value:
            os.environ.setdefault(key, value)


# 경로를 계산하기 전에 .env를 읽어야 SPOILER_RAG_NOVEL 등이 반영된다.
load_env()

SAMPLE_NOVEL_PATH = DATA_DIR / "sample_novel.txt"
SAMPLE_ENTITIES_PATH = DATA_DIR / "sample_entities.json"  # 손으로 만든 정답 사전 (테스트·자동 추출 비교용)
PROGRESS_PATH = DATA_DIR / "progress.json"
LOG_PATH = DATA_DIR / "logs" / "queries.jsonl"
USAGE_LOG_PATH = DATA_DIR / "logs" / "usage.jsonl"  # 모든 LLM·임베딩 호출의 토큰 기록

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

# 100만 토큰당 달러 단가. 최신 가격표를 보고 직접 채운다(값을 지어내지 않는다).
# None이면 --dry-run이 토큰 수만 보여 주고 비용은 "단가 미입력"으로 표시한다.
PRICES_USD_PER_MTOK: dict[str, dict[str, float | None]] = {
    "text-embedding-3-small": {"input": 0.02},  # 2026-11-30 사용자 확인
    "claude-haiku-5-5": {"input": 0.1, "output": 0.125},  # 2026-11-30 사용자 확인
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},  # 2026-11-30 사용자 확인
}


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class NovelPaths:
    novel: Path
    derived_dir: Path
    auto_entities: Path  # 자동 추출 사전
    summaries: Path  # 요약·스냅샷 캐시
    manual_entities: Path | None  # 손으로 만든 사전 (지정한 경우)

    @property
    def entities(self) -> Path:
        """실제로 쓸 사전: 손으로 만든 사전을 지정했으면 그것, 아니면 자동 추출 사전."""
        return self.manual_entities or self.auto_entities

    @property
    def chroma_dir(self) -> Path:
        """문단 임베딩을 담는 Chroma 영속 디렉터리 (컬렉션 `paragraphs`)."""
        return self.derived_dir / "chroma"


def paths_for(novel: str | Path, manual_entities: str | Path | None = None) -> NovelPaths:
    novel = _resolve(novel)
    derived = DATA_DIR / "derived" / novel.stem
    return NovelPaths(
        novel=novel,
        derived_dir=derived,
        auto_entities=derived / "entities.json",
        summaries=derived / "summaries.json",
        manual_entities=_resolve(manual_entities) if manual_entities else None,
    )


PATHS = paths_for(
    os.environ.get("SPOILER_RAG_NOVEL", SAMPLE_NOVEL_PATH),
    os.environ.get("SPOILER_RAG_ENTITIES") or None,
)
NOVEL_PATH = PATHS.novel
ENTITIES_PATH = PATHS.entities
SUMMARIES_PATH = PATHS.summaries
