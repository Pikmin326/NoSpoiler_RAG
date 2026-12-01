"""답변 출력 검증 (3차 방어선).

- 인용한 근거 ID가 실제로 제공된(=허용 범위 안의) 근거인지 (근거 본문 속 인용 포함)
- 독자가 아직 접하지 않은 이름이 답변에 등장하는지 (질문에 사용자가 직접 쓴 이름은 예외)
- 미래의 존재를 암시하는 메타 표현이 있는지
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .characters import CharacterDict
from .models import Chunk

# 근거 ID: P0123 원문 문단, N0012 인물 노트, S0003 장 요약, G001 구간 요약 (CLAUDE.md §5.3).
# 영문 대문자 + 숫자 3~4자리를 모두 인용으로 보고 검사한다. 예전 형식(C0001, B0001)을 지어내도 걸린다.
CITATION = re.compile(r"\[([A-Z]\d{3,4})\]")
ID_PREFIXES = ("P", "N", "S", "G")

META_SPOILER_PHRASES = (
    "나중에 밝혀",
    "이후에 밝혀",
    "앞으로 밝혀",
    "나중에 드러",
    "이후 드러나",
    "다음 권",
    "후반부",
    "결말",
    "스포일러",
    "아직 읽지 않은",
    "중요한 역할을 하게",
)


@dataclass
class Verification:
    passed: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def verify(
    answer: str,
    evidence: list[Chunk],
    cutoff: int,
    question: str,
    characters: CharacterDict,
) -> Verification:
    issues: list[str] = []
    warnings: list[str] = []

    # 제공된 근거의 ID와, 그 근거 본문이 인용한 ID(요약 속 [S0003]·[P0012]). 요약은 정보 상한이 cutoff 이하라
    # 그 안의 인용도 cutoff 이하 근거다. 모델이 본 적 없는 ID만 지어낸 인용으로 본다.
    allowed_ids = {c.chunk_id for c in evidence}
    for c in evidence:
        allowed_ids.update(CITATION.findall(c.text))
    cited = set(CITATION.findall(answer))
    unknown = sorted(cited - allowed_ids)
    if unknown:
        issues.append(f"제공되지 않은 근거 ID 인용: {', '.join(unknown)}")

    for term in sorted(characters.future_terms(cutoff)):
        if term in answer and term not in question:
            issues.append(f"독자가 아직 접하지 않은 이름 언급: {term}")

    for phrase in META_SPOILER_PHRASES:
        if phrase in answer:
            issues.append(f"미래를 암시할 수 있는 표현: '{phrase}'")

    if evidence and not cited and len(answer) > 80:
        warnings.append("근거 인용 없이 작성된 답변")

    return Verification(passed=not issues, issues=issues, warnings=warnings)
