"""NeMo Guardrails 래퍼: 입력 레일 / 출력 레일을 따로 돌린다 (`LLMRails.check_async`)."""

from __future__ import annotations

from dataclasses import dataclass

import mlflow
from mlflow.entities import SpanType
from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType

from guarded_agent.config import RAILS_DIR, Settings
from guarded_agent.llm import register_nemo_provider


@dataclass(frozen=True)
class RailCheck:
    status: str  # passed | modified | blocked
    content: str
    rail: str | None = None

    @property
    def blocked(self) -> bool:
        return self.status == RailStatus.BLOCKED.value


class Guardrails:
    def __init__(self, settings: Settings) -> None:
        register_nemo_provider(settings)
        config = RailsConfig.from_path(str(RAILS_DIR))
        for m in config.models:
            m.model = settings.guardrail_model
        self._rails = LLMRails(config)

    @mlflow.trace(name="nemo.input_rails", span_type=SpanType.GUARDRAIL)
    async def check_input(self, user_message: str) -> RailCheck:
        result = await self._rails.check_async(
            [{"role": "user", "content": user_message}], rail_types=[RailType.INPUT]
        )
        return self._record(result)

    @mlflow.trace(name="nemo.output_rails", span_type=SpanType.GUARDRAIL)
    async def check_output(self, user_message: str, bot_message: str) -> RailCheck:
        result = await self._rails.check_async(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": bot_message},
            ],
            rail_types=[RailType.OUTPUT],
        )
        return self._record(result)

    @staticmethod
    def _record(result) -> RailCheck:
        check = RailCheck(status=result.status.value, content=result.content, rail=result.rail)
        span = mlflow.get_current_active_span()
        if span is not None:
            span.set_attributes({"rail.status": check.status, "rail.name": check.rail or ""})
        return check
