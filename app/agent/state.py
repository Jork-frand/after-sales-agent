from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class ConversationState(str, Enum):
    IDLE = "idle"
    NEED_ORDER = "need_order"
    NEED_VERIFY = "need_verify"
    DIAGNOSE = "diagnose"
    CONFIRM_WRITE = "confirm_write"
    TICKETED = "ticketed"
    ESCALATED = "escalated"


@dataclass
class ConversationContext:
    state: ConversationState = ConversationState.IDLE
    order_id: str | None = None
    email_last4: str | None = None
    verification_failures: int = 0

    def missing_identity(self) -> list[str]:
        missing: list[str] = []
        if not self.order_id:
            missing.append("order_id")
        if not self.email_last4:
            missing.append("email_last4")
        return missing


_ORDER_ID_RE = re.compile(r"ORD-\d{4}", re.IGNORECASE)
_ORDER_CORRECTION_RE = re.compile(
    r"不对|错了|(?<!是)不是|改成|改为|换成|应该是|其实是|更正|我说的是"
)
_LABELED_LAST4_RE = re.compile(r"(?:后四位|尾号)[^0-9]{0,12}(\d{4})")
_STANDALONE_LAST4_RE = re.compile(r"^\s*(\d{4})\s*[。.!！?？]?\s*$")


def extract_order_id(text: str) -> str | None:
    matches = _ORDER_ID_RE.findall(text)
    if not matches:
        return None
    if len(matches) > 1 and _ORDER_CORRECTION_RE.search(text):
        return matches[-1].upper()
    return matches[0].upper()


def extract_email_last4(text: str, *, allow_standalone: bool = False) -> str | None:
    match = _LABELED_LAST4_RE.search(text)
    if match:
        return match.group(1)
    if allow_standalone:
        match = _STANDALONE_LAST4_RE.match(text)
        if match:
            return match.group(1)
    return None
