"""API 키 없이 도는 테스트: 규칙 기반 레일, 설정 로딩, LLM 어댑터의 파라미터 정리."""

from __future__ import annotations

import importlib.util

from nemoguardrails import RailsConfig
from nemoguardrails.types import ChatMessage

from guarded_agent.config import RAILS_DIR, Settings
from guarded_agent.llm import LiteLLMChatModel

_spec = importlib.util.spec_from_file_location("rail_actions", RAILS_DIR / "actions.py")
actions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(actions)


async def test_detects_resident_and_card_numbers():
    assert await actions.detect_sensitive_data("주민번호는 900101-1234567이에요")
    assert await actions.detect_sensitive_data("카드 1234-5678-9012-3456")
    assert not await actions.detect_sensitive_data("A-1001 주문 언제 와요?")


async def test_masks_contacts_but_keeps_official_support():
    out = await actions.mask_contact_info("수령인 010-9876-5432입니다, kim@gmail.com으로 / 문의는 help@mockmall.example로")
    assert "010-9876-5432" not in out and "kim@gmail.com" not in out
    assert "help@mockmall.example" in out


def test_rails_config_loads():
    config = RailsConfig.from_path(str(RAILS_DIR))
    assert config.models[0].engine == "litellm"
    assert "self check input" in config.rails.input.flows
    assert "mask sensitive output" in config.rails.output.flows


def test_adapter_drops_sampling_params(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    LiteLLMChatModel.settings = Settings.load()
    req = LiteLLMChatModel("anthropic/claude-haiku-5-5")._request(
        [ChatMessage.from_user("hi")], None, {"temperature": 0.001, "max_tokens": 3}
    )
    assert "temperature" not in req
    assert req["max_tokens"] == 3
    assert req["messages"] == [{"role": "user", "content": "hi"}]
