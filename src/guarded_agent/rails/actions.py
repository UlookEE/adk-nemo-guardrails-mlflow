"""NeMo Guardrails 커스텀 액션 (설정 폴더의 actions.py 는 자동 등록된다)."""

from __future__ import annotations

import re

from nemoguardrails.actions import action

# 주민등록번호(######-#######), 카드번호(4자리 x 4)
_SENSITIVE = [
    re.compile(r"\b\d{6}-?[1-4]\d{6}\b", re.ASCII),
    re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b", re.ASCII),
]
_PHONE = re.compile(r"\b01[016789]-?\d{3,4}-?\d{4}\b", re.ASCII)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+", re.ASCII)
# 공식 고객센터 연락처는 가리지 않는다.
_ALLOWED_EMAIL_DOMAINS = ("@mockmall.example",)


@action(name="detect_sensitive_data")
async def detect_sensitive_data(text: str = "") -> bool:
    return any(p.search(text or "") for p in _SENSITIVE)


@action(name="mask_contact_info")
async def mask_contact_info(text: str = "") -> str:
    text = _PHONE.sub("***-****-****", text or "")
    return _EMAIL.sub(
        lambda m: m.group(0) if m.group(0).endswith(_ALLOWED_EMAIL_DOMAINS) else "***@***", text
    )
