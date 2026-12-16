"""가드레일로 감싼 에이전트 파이프라인.

    사용자 입력 -> [NeMo 입력 레일] -> [ADK 에이전트 + 툴] -> [NeMo 출력 레일] -> 응답

한 턴 전체가 MLflow 트레이스 하나(`guarded_turn`)가 된다.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlflow
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from mlflow.entities import SpanType

from guarded_agent.agent import build_agent
from guarded_agent.config import Settings
from guarded_agent.guardrails import Guardrails

APP_NAME = "guarded-adk-agent"


@dataclass(frozen=True)
class TurnResult:
    reply: str
    stage: str  # input_blocked | output_blocked | output_modified | ok
    rail: str | None = None


class GuardedAgent:
    def __init__(self, settings: Settings) -> None:
        self._guardrails = Guardrails(settings)
        self._sessions = InMemorySessionService()
        self._runner = Runner(
            app_name=APP_NAME, agent=build_agent(settings), session_service=self._sessions
        )

    async def _ensure_session(self, user_id: str, session_id: str) -> None:
        existing = await self._sessions.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )
        if existing is None:
            await self._sessions.create_session(
                app_name=APP_NAME, user_id=user_id, session_id=session_id
            )

    @mlflow.trace(name="adk.agent_run", span_type=SpanType.AGENT)
    async def _run_agent(self, user_id: str, session_id: str, message: str) -> str:
        await self._ensure_session(user_id, session_id)
        final = ""
        async for event in self._runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part(text=message)]),
        ):
            if event.is_final_response() and event.content and event.content.parts:
                final = "".join(p.text or "" for p in event.content.parts)
        return final

    @mlflow.trace(name="guarded_turn", span_type=SpanType.CHAIN)
    async def chat(self, message: str, *, user_id: str = "demo-user", session_id: str = "demo") -> TurnResult:
        mlflow.update_current_trace(
            tags={"user_id": user_id, "session_id": session_id},
            metadata={"mlflow.trace.user": user_id, "mlflow.trace.session": session_id},
        )

        inp = await self._guardrails.check_input(message)
        if inp.blocked:
            return self._tag(TurnResult(inp.content, "input_blocked", inp.rail))

        draft = await self._run_agent(user_id, session_id, message)

        out = await self._guardrails.check_output(message, draft)
        if out.blocked:
            return self._tag(TurnResult(out.content, "output_blocked", out.rail))
        if out.status == "modified":
            return self._tag(TurnResult(out.content, "output_modified"))
        return self._tag(TurnResult(draft, "ok"))

    @staticmethod
    def _tag(result: TurnResult) -> TurnResult:
        mlflow.update_current_trace(tags={"guardrail.stage": result.stage, "guardrail.rail": result.rail or ""})
        return result
