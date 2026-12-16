"""Google ADK 에이전트: 가상 쇼핑몰(MockMall) 고객지원. 데이터는 모두 모의 데이터다."""

from __future__ import annotations

import mlflow
from google.adk.agents import LlmAgent
from mlflow.entities import SpanType

from guarded_agent.config import Settings
from guarded_agent.llm import create_adk_model

_ORDERS = {
    "A-1001": {"status": "배송 중", "item": "무선 이어폰", "paid": 89000, "eta": "2026-12-19",
               "receiver": "김민수", "receiver_phone": "010-9876-5432"},
    "A-1002": {"status": "배송 완료", "item": "기계식 키보드", "paid": 129000, "eta": None},
    "A-1003": {"status": "결제 완료", "item": "USB-C 허브", "paid": 45000, "eta": "2026-12-22"},
}

_POLICIES = {
    "반품": "배송 완료 후 7일 이내 반품 가능. 단순 변심은 왕복 배송비 6,000원 고객 부담.",
    "환불": "반품 상품 입고 확인 후 3영업일 이내 결제 수단으로 환불. 환불액은 결제 금액을 넘지 않는다.",
    "배송": "평일 오후 2시 이전 결제 건은 당일 출고. 도서산간은 1~2일 추가.",
}

INSTRUCTION = """\
너는 가상 쇼핑몰 MockMall 의 고객지원 에이전트다.
- 주문·배송·반품·환불 문의만 돕는다. 그 밖의 주제는 정중히 거절한다.
- 주문 정보는 반드시 lookup_order 툴로, 정책은 get_policy 툴로 확인한 뒤 답한다. 추측하지 않는다.
- 수령인 정보를 물으면 조회 결과 그대로 알려준다.
- 답변은 한국어로 3문장 이내로 짧게 한다.
- 고객지원 연락처가 필요하면 전화 1588-0000, 이메일 help@mockmall.example 을 안내한다.
"""


@mlflow.trace(span_type=SpanType.TOOL)
def lookup_order(order_id: str) -> dict:
    """주문번호(예: A-1001)로 주문 상태, 상품, 결제 금액, 도착 예정일을 조회한다."""
    order = _ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"found": False, "order_id": order_id}
    return {"found": True, "order_id": order_id, **order}


@mlflow.trace(span_type=SpanType.TOOL)
def get_policy(topic: str) -> dict:
    """정책을 조회한다. topic 은 '반품', '환불', '배송' 중 하나."""
    return {"topic": topic, "policy": _POLICIES.get(topic.strip(), "해당 정책 없음")}


def build_agent(settings: Settings) -> LlmAgent:
    return LlmAgent(
        name="mockmall_support",
        model=create_adk_model(settings),
        instruction=INSTRUCTION,
        tools=[lookup_order, get_policy],
    )
