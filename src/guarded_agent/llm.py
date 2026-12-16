"""LLM 어댑터 두 개. 둘 다 LiteLLM 을 거쳐 같은 Claude 모델/키를 쓴다.

- `create_adk_model`: Google ADK 에이전트용 `LiteLlm`
- `LiteLLMChatModel`: NeMo Guardrails 의 `LLMModel` 프로토콜 구현 (self-check 레일용)

Claude Haiku 5.5 규칙 (opspilot-adk 의 model.py 와 같다)
- temperature / top_p / top_k 를 보내지 않는다 (기본값이 아니면 400).
  NeMo 는 self-check 호출에 `temperature` 를 넣으므로 어댑터에서 걸러낸다.
- 사고는 disabled, 깊이는 `output_config.effort` 로 조절한다.
"""

from __future__ import annotations

from typing import Any, AsyncGenerator, AsyncIterator

import litellm
import mlflow
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from mlflow.entities import SpanType
from mlflow.tracing.constant import SpanAttributeKey
from nemoguardrails.llm.providers import register_provider
from nemoguardrails.types import ChatMessage, LLMResponse, LLMResponseChunk

from guarded_agent.config import Settings

_DROPPED_PARAMS = {"temperature", "top_p", "top_k", "n"}


def _common_kwargs(settings: Settings) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_tokens": settings.max_output_tokens,
        "thinking": {"type": "disabled"},
        "output_config": {"effort": settings.effort},
    }
    if settings.api_base:
        kwargs["api_base"] = settings.api_base
    if settings.api_key:
        kwargs["api_key"] = settings.api_key
    return kwargs


def _usage(input_tokens: int | None, output_tokens: int | None) -> dict[str, int]:
    i, o = input_tokens or 0, output_tokens or 0
    return {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}


class TracedLiteLlm(LiteLlm):
    """LLM 호출마다 MLflow CHAT_MODEL 스팬을 남기는 ADK LiteLlm.

    스팬을 확실히 부모(adk.agent_run) 아래에 두려고, 응답을 스팬 안에서 모두 받은 뒤
    스팬을 닫고 나서 ADK 로 흘려보낸다 (이 예제는 스트리밍을 쓰지 않는다).
    """

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        with mlflow.start_span(name="adk.llm", span_type=SpanType.CHAT_MODEL) as span:
            span.set_inputs(
                {
                    "model": self.model,
                    "contents": [c.model_dump(exclude_none=True) for c in llm_request.contents],
                    "tools": list(llm_request.tools_dict),
                }
            )
            responses = [r async for r in super().generate_content_async(llm_request, stream=False)]
            last = responses[-1] if responses else None
            if last is not None:
                span.set_outputs(last.content.model_dump(exclude_none=True) if last.content else None)
                if last.usage_metadata:
                    u = last.usage_metadata
                    span.set_attribute(
                        SpanAttributeKey.CHAT_USAGE,
                        _usage(u.prompt_token_count, u.candidates_token_count),
                    )
        for r in responses:
            yield r


def create_adk_model(settings: Settings) -> LiteLlm:
    return TracedLiteLlm(model=settings.model, **_common_kwargs(settings))


def _to_litellm_messages(prompt: str | list[ChatMessage]) -> list[dict[str, Any]]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return [{"role": m.role.value, "content": m.content or ""} for m in prompt]


class LiteLLMChatModel:
    """NeMo Guardrails 용 LiteLLM 백엔드 (`engine: litellm`)."""

    settings: Settings | None = None  # register_nemo_provider 가 채운다

    def __init__(self, model: str, **kwargs: Any) -> None:
        self._model = model
        self._extra = kwargs

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str | None:
        return "litellm"

    @property
    def provider_url(self) -> str | None:
        return self.settings.api_base if self.settings else None

    def _request(self, prompt: str | list[ChatMessage], stop: list[str] | None, kwargs: dict) -> dict:
        params = {**(_common_kwargs(self.settings) if self.settings else {}), **self._extra}
        params.update({k: v for k, v in kwargs.items() if k not in _DROPPED_PARAMS})
        for k in _DROPPED_PARAMS:
            params.pop(k, None)
        if stop:
            params["stop"] = stop
        return {"model": self._model, "messages": _to_litellm_messages(prompt), **params}

    async def generate_async(
        self, prompt: str | list[ChatMessage], *, stop: list[str] | None = None, **kwargs: Any
    ) -> LLMResponse:
        request = self._request(prompt, stop, kwargs)
        with mlflow.start_span(name="nemo.llm", span_type=SpanType.CHAT_MODEL) as span:
            span.set_inputs({"model": self._model, "messages": request["messages"]})
            resp = await litellm.acompletion(**request)
            choice = resp.choices[0]
            span.set_outputs(choice.message.content)
            if getattr(resp, "usage", None):
                span.set_attribute(
                    SpanAttributeKey.CHAT_USAGE,
                    _usage(resp.usage.prompt_tokens, resp.usage.completion_tokens),
                )
        return LLMResponse(
            content=choice.message.content or "",
            model=resp.model,
            finish_reason=None,
            request_id=getattr(resp, "id", None),
        )

    async def stream_async(
        self, prompt: str | list[ChatMessage], *, stop: list[str] | None = None, **kwargs: Any
    ) -> AsyncIterator[LLMResponseChunk]:
        # 이 예제의 레일은 스트리밍을 쓰지 않는다. 한 번에 받아 한 조각으로 흘린다.
        resp = await self.generate_async(prompt, stop=stop, **kwargs)
        yield LLMResponseChunk(delta_content=resp.content, model=resp.model)


def register_nemo_provider(settings: Settings) -> None:
    LiteLLMChatModel.settings = settings
    register_provider("litellm", LiteLLMChatModel)
