"""근거 기반 답변 생성 (Claude API)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from . import firewall
from .config import load_env
from .models import Chunk, Turn
from .prompts import SYSTEM_PROMPT, build_user_prompt, format_evidence

if TYPE_CHECKING:
    from .usage import UsageLogger

__all__ = ["ClaudeGenerator", "DEFAULT_MODEL", "GenerationRefused", "Generator", "format_evidence", "try_create_claude"]

DEFAULT_MODEL = "claude-haiku-5-5"


class Generator(Protocol):
    model: str

    def generate(
        self,
        *,
        question: str,
        progress_label: str,
        cutoff: int,
        evidence: list[Chunk],
        history: list[Turn],
        feedback: str | None = None,
        guide: str = "",
    ) -> str: ...


class GenerationRefused(RuntimeError):
    pass


class ClaudeGenerator:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", client=None, usage: UsageLogger | None = None):
        import anthropic

        self.model = model
        self.effort = effort
        self.client = client or anthropic.Anthropic()
        self.usage = usage  # 호출마다 토큰 기록 (CLAUDE.md §9)

    def generate(
        self,
        *,
        question: str,
        progress_label: str,
        cutoff: int,
        evidence: list[Chunk],
        history: list[Turn],
        feedback: str | None = None,
        guide: str = "",
    ) -> str:
        # 모델 호출 직전 마지막 방어선: 허용 범위 밖 근거가 있으면 요청 자체를 보내지 않는다.
        firewall.assert_safe(evidence, cutoff)

        messages: list[dict] = []
        for turn in history:
            if turn.question.strip() and turn.answer.strip():
                messages.append({"role": "user", "content": turn.question})
                messages.append({"role": "assistant", "content": turn.answer})
        messages.append(
            {
                "role": "user",
                "content": build_user_prompt(question, progress_label, cutoff, evidence, feedback, guide),
            }
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            messages=messages,
        )
        if self.usage is not None and getattr(response, "usage", None) is not None:
            self.usage.record("answer", self.model, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            raise GenerationRefused("모델이 요청을 거절했습니다.")
        return "".join(b.text for b in response.content if b.type == "text").strip()


def try_create_claude(
    model: str = DEFAULT_MODEL, effort: str = "medium", usage: UsageLogger | None = None
) -> tuple[Generator | None, str]:
    """Claude 클라이언트를 만들 수 있으면 반환하고, 아니면 (None, 사유)를 반환한다."""
    load_env()  # .env의 ANTHROPIC_API_KEY 등을 환경 변수로 반영
    try:
        generator = ClaudeGenerator(model=model, effort=effort, usage=usage)
    except ImportError:
        return None, "anthropic 패키지가 설치되어 있지 않습니다."
    except Exception as exc:
        return None, f"Claude 클라이언트를 초기화하지 못했습니다: {exc}"

    client = generator.client
    # API 키, 토큰, 또는 `ant auth login` 프로필(토큰 캐시) 중 하나가 있어야 요청할 수 있다.
    if not (client.api_key or client.auth_token or getattr(client, "_token_cache", None)):
        return None, "Claude 인증 정보(ANTHROPIC_API_KEY 등)가 설정되어 있지 않습니다."
    return generator, ""
