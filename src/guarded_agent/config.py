"""환경 변수(.env) 기반 설정.

LLM 키 규칙은 기존 opspilot-adk 프로젝트와 같다:
`ANTHROPIC_API_KEY` (또는 `LLM_API_KEY`) + LiteLLM 모델 이름 `anthropic/claude-haiku-5-5`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAILS_DIR = Path(__file__).resolve().parent / "rails"


@dataclass(frozen=True)
class Settings:
    model: str
    guardrail_model: str
    api_key: str | None
    api_base: str | None
    max_output_tokens: int
    effort: str
    mlflow_tracking_uri: str
    mlflow_experiment: str

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env")
        model = os.getenv("LLM_MODEL", "anthropic/claude-haiku-5-5")
        return cls(
            model=model,
            guardrail_model=os.getenv("GUARDRAIL_MODEL") or model,
            api_key=os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or None,
            api_base=os.getenv("LLM_API_BASE") or None,
            max_output_tokens=int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4000")),
            effort=os.getenv("LLM_EFFORT", "medium"),
            mlflow_tracking_uri=os.getenv(
                "MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
            ),
            mlflow_experiment=os.getenv("MLFLOW_EXPERIMENT_NAME", "guarded-adk-agent"),
        )
