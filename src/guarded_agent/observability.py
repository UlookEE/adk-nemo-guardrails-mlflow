"""MLflow Tracing 설정.

- 파이프라인 단계(입력 레일 -> 에이전트 -> 출력 레일)와 툴은 `@mlflow.trace` 로 감싼다.
- LLM 호출은 llm.py 의 두 어댑터(ADK `TracedLiteLlm`, NeMo `LiteLLMChatModel`)가
  직접 CHAT_MODEL 스팬(입력·출력·토큰 사용량)을 남긴다.
  `mlflow.litellm.autolog()` 는 LiteLLM 의 비동기 콜백에서 스팬을 여는데, 콜백이 부모 스팬이
  닫힌 뒤에 돌면 스팬을 놓치는 경우가 있어 쓰지 않는다.
결과: 한 번의 대화 턴이 하나의 트레이스(트리)로 MLflow UI 에 남는다.
"""

from __future__ import annotations

import mlflow

from guarded_agent.config import Settings


def setup_mlflow(settings: Settings) -> None:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
