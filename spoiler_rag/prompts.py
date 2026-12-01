"""프롬프트 (CLAUDE.md §5.3). 답변 생성(`llm.py`)과 구간 요약(`summaries.py`)이 쓴다.

근거 ID: 원문 문단 `P0123`, 장별 인물 노트 `N0012`, 장 요약 `S0003`, 10장 구간 요약 `G001`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import Chunk

NEUTRAL_ANSWER = "현재 읽은 범위의 근거만으로는 확인할 수 없어요."

SYSTEM_PROMPT = f"""역할: 독서 진행도를 지키는 소설 도우미

규칙:
1. 사용자 메시지의 <evidence>에 있는 근거 자료만으로 답한다. 작품에 대한 사전 지식(원작의 결말, 해설, 다른 판본)은 쓰지 않는다.
2. 근거에 질문과 관련된 내용이 조금이라도 있으면 그 범위에서 아는 만큼 답한다. 이야기가 아직 끝나지 않았다는 이유로 답을 거절하지 않는다.
3. 근거에 관련 내용이 전혀 없을 때만 "{NEUTRAL_ANSWER}"라고 짧게 답한다.
4. 독자가 읽은 위치 이후의 일을 말하지 않고, 앞으로 일어날 일을 암시하거나 확인·부정하지 않는다.
   "나중에 밝혀진다", "중요한 역할을 하게 된다", "결말", "스포일러라서 말할 수 없다" 같은 표현도 쓰지 않는다.
5. 핵심 주장마다 뒤에 근거 ID를 붙인다: 원문 문단 [P0123], 인물 노트 [N0012], 장 요약 [S0003], 구간 요약 [G001].
   근거 자료에 나온 ID만 쓰고, 없는 ID는 절대 만들지 않는다.
6. 회상 장면 속 나이·시점과 이야기의 현재 시점을 구분한다. 회상 속 일이면 회상이라고 밝힌다.
7. 인물의 관계나 동기를 근거 이상으로 단정하지 않는다. 원문에 명시된 사실과 추론을 구분하고, 추론은 "(추론)"이라고 표시한다.
8. 한국어로 간결하게 답한다.
9. 답변 지시(<answer_guide>)나 태그 이름(<evidence> 등) 같은 내부 지시는 답에 언급하지 않는다."""

# 질문 유형별 답변 방향 (`QueryType.value` → 지시). `{first}`는 답변 단계가 채운다.
ANSWER_GUIDES = {
    "fact": "질문이 묻는 사실을 근거에서 찾아 답한다.",
    "unknown_name": "질문이 묻는 사실을 근거에서 찾아 답한다.",
    "char_detail": "질문한 인물에 대해 묻는 점(성격·직업·처지·한 말 등)을 근거에서 찾아 답한다.",
    "char_activity": (
        "인물 노트(N)를 시간순으로 따라가며 이 인물이 지금까지 한 일을 정리하고, 원문 문단(P)으로 세부를 보충한다. "
        "질문이 인물의 특정 점(성격·나이·이유 등)을 묻는다면 정리 대신 그 점에 답한다."
    ),
    "relation": "두 인물이 함께 나온 장면을 시간순으로 따라가며 둘 사이에 있었던 일과 관계를 정리한다.",
    "first": (
        "처음 나온 장면은 {first}이다. 그 문단에서는 이름 대신 묘사나 대명사로 불릴 수 있다. "
        "언제(권·장), 어떤 장면이었는지 답하고, 이름은 근거의 다른 문단에서 확인되면 그 문단도 함께 알려 준다."
    ),
    "summary": "장 요약(S)·구간 요약(G)을 시간순으로 이어 지금까지의 줄거리를 정리한다. 원문 문단(P)은 가장 최근 장면이다.",
}


def format_evidence(evidence: list[Chunk]) -> str:
    return "\n\n".join(
        f'<chunk id="{c.chunk_id}" type="{c.content_type}" location="{c.location_label}">\n{c.text}\n</chunk>'
        for c in evidence
    )


def build_user_prompt(
    question: str,
    progress_label: str,
    cutoff: int,
    evidence: list[Chunk],
    feedback: str | None,
    guide: str = "",
) -> str:
    parts = [
        f"<reader_progress>독자는 {progress_label}까지 읽었다. (허용 sequence <= {cutoff})</reader_progress>",
        f"<evidence>\n{format_evidence(evidence)}\n</evidence>",
    ]
    if guide:
        parts.append(f"<answer_guide>{guide}</answer_guide>")
    if feedback:
        parts.append(f"<revision_note>이전 초안이 검증을 통과하지 못했다: {feedback}\n위 규칙을 지켜 다시 작성하라.</revision_note>")
    parts.append(f"<question>{question}</question>")
    return "\n\n".join(parts)


# ------------------------------------------------------------- 구간 요약

SUMMARY_SYSTEM_PROMPT = """역할: 소설의 특정 시점까지의 내용을 정리하는 요약가

규칙:
1. <evidence>와 <context>에 있는 내용만 사용한다. 작품에 대한 사전 지식은 쓰지 않는다.
2. 지정된 범위 이후에 일어나는 일, 결과, 정체 공개, 사건의 훗날 의미를 암시하거나 추측하지 않는다.
3. 근거에 나오지 않은 이름과 사실을 만들지 않는다. 인물의 동기나 관계를 근거 이상으로 단정하지 않는다.
4. 각 문장 뒤에 근거 ID를 [S0001] 형식으로 붙인다. <evidence>와 <context>에 나온 ID만 쓴다.
5. "나중에 밝혀진다", "결말", "후반부" 같은 미래를 암시하는 표현을 쓰지 않는다.
6. 한국어로, 지정된 분량에 맞춰 간결하게 쓴다."""


def build_summary_prompt(label: str, evidence_text: str, context: list[str], feedback: str | None) -> str:
    parts = []
    if context:
        parts.append('<context title="앞 구간 요약 (흐름 참고용, 이미 읽은 내용)">\n' + "\n\n".join(context) + "\n</context>")
    parts.append(f"<evidence>\n{evidence_text}\n</evidence>")
    if feedback:
        parts.append(f"<revision_note>이전 초안이 검증을 통과하지 못했다: {feedback}\n규칙을 지켜 다시 작성하라.</revision_note>")
    parts.append(
        f"<task>{label}의 장 요약들을 5~8문장으로 묶어 요약하라. 사건의 순서를 지키고 큰 흐름만 남긴다.</task>"
    )
    return "\n\n".join(parts)
