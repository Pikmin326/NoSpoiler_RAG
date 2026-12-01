"""경로 설정.

`.env` 또는 환경 변수로 바꿀 수 있다.

    SPOILER_RAG_NOVEL=data/novels/내소설.txt   # 사용할 소설 (기본: 샘플 소설). .pdf 파일이나 나뉜 파일이 든 폴더도 된다.
    SPOILER_RAG_CHARACTERS=data/내사전.json    # (선택) 손으로 만든 인물 사전(characters.json 형식). 없으면 자동 추출 사전을 쓴다.
    SPOILER_RAG_MENTION_TYPES=name,pronoun     # (선택, 평가용) 인물 등장 문단으로 셀 mention type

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
SAMPLE_CHARACTERS_PATH = DATA_DIR / "sample_characters.json"  # 샘플 소설의 손으로 만든 정답 인물 사전
PROGRESS_PATH = DATA_DIR / "progress.json"
LOG_PATH = DATA_DIR / "logs" / "queries.jsonl"
USAGE_LOG_PATH = DATA_DIR / "logs" / "usage.jsonl"  # 모든 LLM·임베딩 호출의 토큰 기록

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

# 인물 사전 mention type (CLAUDE.md §5.1). omitted(생략 주어)는 저장하되 기본 검색에서는 뺀다(§8.3 평가 후 결정).
ALL_MENTION_TYPES = ("name", "pronoun", "description", "omitted")
DEFAULT_MENTION_TYPES = ("name", "pronoun", "description")


def parse_mention_types(value: str | None) -> tuple[str, ...]:
    """`SPOILER_RAG_MENTION_TYPES` 값("name,pronoun")을 읽는다. 비어 있으면 기본값."""
    if not value or not value.strip():
        return DEFAULT_MENTION_TYPES
    types = tuple(dict.fromkeys(t.strip() for t in value.split(",") if t.strip()))
    unknown = [t for t in types if t not in ALL_MENTION_TYPES]
    if unknown or not types:
        raise ValueError(f"SPOILER_RAG_MENTION_TYPES에 알 수 없는 type: {unknown} (가능: {', '.join(ALL_MENTION_TYPES)})")
    return types


MENTION_TYPES = parse_mention_types(os.environ.get("SPOILER_RAG_MENTION_TYPES"))

# 일반 호칭: 특정 인물의 이름이 아니라 여러 인물에게 쓰이는 말. 사전 추출에서 이 표기를 type=name으로 보고하면
# description으로 내리고, 이 말만으로 된 새 인물은 이름 없는 인물로 등록한다. 성·이름이 붙은 호칭("김장로",
# "배학감", "하벨 영감")은 이름으로 둔다(정확히 이 말일 때만 내린다). 『무정』 1차 추출에서 "노파"가 이름 표기로
# 한 인물(형식의 하숙 노파)에게만 붙고 영채를 기른 노파는 따로 쪼개진 문제(2026-12-01 검수) 때문에 만들었다.
# 질문의 이름 인식에서도 뺀다(`characters.GENERIC_FORMS`).
GENERIC_TITLES = frozenset(
    {
        # 나이·성별·신분으로 부르는 말
        "노파", "할멈", "할머니", "할아버지", "노인", "늙은이", "영감", "노인장", "부인", "마님", "아씨", "아가씨",
        "여학생", "학생", "남학생", "처녀", "총각", "소년", "소녀", "청년", "아이", "아기", "아가", "계집아이", "계집애",
        "사내", "사내아이", "어멈", "아범", "하인", "하녀", "종", "기생", "주인", "주인집", "손님", "색시", "신부", "신랑",
        # 직업·직함만으로 부르는 말
        "목사", "선생", "선생님", "교사", "학감", "교장", "장로", "순사", "의사", "차장", "기자", "사장", "서방", "서방님",
        "도련님", "나리", "대감",
        # 가족·친족 호칭
        "어머니", "어머님", "아버지", "아버님", "형", "형님", "노형", "언니", "오빠", "누나", "누님", "누이", "동생", "아우",
        "아저씨", "아주머니", "숙모", "숙부", "조모", "조부", "모친", "부친", "자친", "딸", "아들", "며느리", "오라비",
    }
)
# 성이나 이름 뒤에 붙어 이름 표기의 변형으로 보는 호칭("이 선생", "김 군", "선형 씨"). `extraction.is_name_variant`.
NAME_HONORIFICS = GENERIC_TITLES | frozenset({"씨", "군", "양", "님", "댁", "진사", "주사", "참판", "박사", "학사"})

# 질문 의도 분류 (CLAUDE.md §5.2): 예시 질문 임베딩의 상위 k개 유사도 가중 투표.
INTENT_EXAMPLES_PATH = DATA_DIR / "intent_examples.json"
EXAMPLE_QUESTIONS_PATH = DATA_DIR / "example_questions.json"  # 작품별 화면 예시 질문 (읽은 위치에 맞춰 거름)
INTENT_K = 5
# 가장 가까운 예시의 코사인 유사도가 이보다 낮으면 general. 2026-12-01 예시 125개 leave-one-out에서
# 최고 유사도 5% 분위수 0.475, 0.40이면 general로 떨어지는 예시 1개 → 0.40 유지(사용자 결정).
INTENT_MIN_SIM = 0.4
# 투표 가중치 = 유사도 ** INTENT_VOTE_POWER. 아주 가까운 예시 하나(0.9)가 어중간한 예시 여럿(0.6대)에
# 지지 않게 한다(2026-12-01 leave-one-out: 선형 102/125 → 8제곱 105/125, 사용자 결정).
INTENT_VOTE_POWER = 8

# 유형별 근거 상한 (CLAUDE.md §5.3 초깃값). 원문 문단은 근거로 줄 때 같은 장 안 앞뒤 CONTEXT_WINDOW문단을 붙인다.
CONTEXT_WINDOW = 1
EVIDENCE_LIMITS = {
    "fact_rrf": 6,  # FACT: dense+bm25 RRF 상위
    "detail_dict": 8,  # CHAR_DETAIL: 사전 후보(질문 유사도 순) 상위 N
    "detail_rrf": 4,  # CHAR_DETAIL: ∪ RRF 상위 M
    "activity_dict": 6,  # CHAR_ACTIVITY: 노트 전부 + 사전 후보 상위 N
    # CHAR_ACTIVITY: + RRF 상위. 성격·나이 같은 속성 질문이 activity로 잘못 분류돼도 답할 수 있게(2026-12-01 사용자 결정).
    "activity_rrf": 3,
    "relation_dict": 12,  # RELATION: 공동 등장 문단 상위 N
    "relation_rrf": 3,  # RELATION: + RRF 상위 (공동 등장 문단이 없거나 적을 때의 보충)
    "first_rrf": 2,  # FIRST: 첫 등장 문단 ±1 + RRF 상위
    "summary_recent": 2,  # SUMMARY: 요약 + 최근 원문
}
# 줄거리 요약: 장 요약이 이보다 많으면 끝난 10장 구간은 구간 요약(G)으로 바꾼다.
SEGMENT_CHAPTERS = 10
SUMMARY_MAX_CHAPTERS = 24

# 100만 토큰당 달러 단가. 최신 가격표를 보고 직접 채운다(값을 지어내지 않는다).
# None이면 --dry-run이 토큰 수만 보여 주고 비용은 "단가 미입력"으로 표시한다.
PRICES_USD_PER_MTOK: dict[str, dict[str, float | None]] = {
    "text-embedding-3-small": {"input": 0.02},  # 2026-11-30 사용자 확인
    "claude-haiku-5-5": {"input": 0.1, "output": 0.5},  # 2026-11-30 사용자 확인
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},  # 2026-11-30 사용자 확인
}


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class NovelPaths:
    novel: Path
    derived_dir: Path
    auto_characters: Path  # 자동 추출 인물 사전 (characters.json)
    summaries: Path  # 요약 캐시
    manual_characters: Path | None  # 손으로 만든 사전 (지정한 경우)

    @property
    def characters(self) -> Path:
        """실제로 쓸 인물 사전: 손으로 만든 사전을 지정했으면 그것, 아니면 자동 추출 사전."""
        return self.manual_characters or self.auto_characters

    @property
    def chroma_dir(self) -> Path:
        """문단 임베딩을 담는 Chroma 영속 디렉터리 (컬렉션 `paragraphs`)."""
        return self.derived_dir / "chroma"


def paths_for(novel: str | Path, manual_characters: str | Path | None = None) -> NovelPaths:
    novel = _resolve(novel)
    derived = DATA_DIR / "derived" / novel.stem
    if manual_characters is None and novel == SAMPLE_NOVEL_PATH:
        # 샘플 소설은 손으로 만든 정답 사전을 기본으로 쓴다.
        manual_characters = SAMPLE_CHARACTERS_PATH
    return NovelPaths(
        novel=novel,
        derived_dir=derived,
        auto_characters=derived / "characters.json",
        summaries=derived / "summaries.json",
        manual_characters=_resolve(manual_characters) if manual_characters else None,
    )


# 사용자가 .env로 지정한 사전. 샘플 소설의 기본 정답 사전(paths_for가 붙임)과 구분해야
# `prepare --novel 다른소설`에 샘플 사전이 따라가지 않는다.
MANUAL_CHARACTERS = os.environ.get("SPOILER_RAG_CHARACTERS") or None
PATHS = paths_for(os.environ.get("SPOILER_RAG_NOVEL") or SAMPLE_NOVEL_PATH, MANUAL_CHARACTERS)
NOVEL_PATH = PATHS.novel
CHARACTERS_PATH = PATHS.characters
SUMMARIES_PATH = PATHS.summaries
