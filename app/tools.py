from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.db import Database

QUALITY_KEYWORDS = (
    "质量",
    "坏",
    "破损",
    "故障",
    "发错",
    "漏发",
    "少发",
    "缺陷",
    "损坏",
    "不能用",
    "不工作",
    "不充电",
    "开线",
    "漏水",
    "失效",
    "瑕疵",
)


def _ok(data: Any, message: str = "") -> dict:
    return {"ok": True, "data": data, "error": None, "message": message}


def _error(error: str, message: str, data: Any = None) -> dict:
    return {"ok": False, "data": data, "error": error, "message": message}


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderArgs(StrictArgs):
    order_id: str = Field(
        pattern=r"^ORD-\d{4}$",
        description="订单号，例如 ORD-1001。必须由用户提供，不能猜测。",
    )
    email_last4: str = Field(
        pattern=r"^\d{4}$",
        description="下单邮箱后四位数字，用于身份验证；用户未提供时先追问。",
    )


class GetOrderArgs(OrderArgs):
    pass


class GetShipmentArgs(OrderArgs):
    pass


class CheckReturnEligibilityArgs(OrderArgs):
    reason: str = Field(
        min_length=1,
        max_length=200,
        description="用户描述的退货/换货原因，例如“质量问题”“尺码不合适”“不喜欢”。",
        examples=["质量问题", "不喜欢"],
    )


class CreateTicketArgs(OrderArgs):
    issue_type: Literal[
        "return_request",
        "refund_request",
        "product_quality",
        "shipping_issue",
        "other",
    ] = Field(description="工单问题类型。")
    summary: str = Field(
        min_length=2,
        max_length=500,
        description="给人工客服看的问题摘要，简洁描述用户诉求和关键信息。",
    )
    priority: Literal["low", "normal", "high"] = Field(
        default="normal", description="工单优先级。"
    )
    needs_human: bool = Field(
        default=False, description="是否需要人工客服接管；政策例外或用户明确要求时设为 true。"
    )


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], dict]
    is_write: bool = False


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self._order = [tool.name for tool in tools]

    def names(self) -> list[str]:
        return list(self._order)

    def is_write(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool and tool.is_write)

    def schemas(self) -> list[dict]:
        result = []
        for name in self._order:
            tool = self._tools[name]
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.args_model.model_json_schema(),
                    },
                }
            )
        return result

    def validate(self, name: str, arguments: dict) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return _error("unknown_tool", f"未知工具：{name}")
        if not isinstance(arguments, dict):
            return _error("invalid_arguments", "工具参数必须是 JSON 对象。")
        try:
            args = tool.args_model.model_validate(arguments)
        except ValidationError as exc:
            return _error("invalid_arguments", f"工具参数校验失败：{exc.errors()}")
        return {"ok": True, "data": {"arguments": args.model_dump()}, "error": None, "message": ""}

    def execute(self, name: str, arguments: dict) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return _error("unknown_tool", f"未知工具：{name}")
        if not isinstance(arguments, dict):
            return _error("invalid_arguments", "工具参数必须是 JSON 对象。")
        try:
            args = tool.args_model.model_validate(arguments)
        except ValidationError as exc:
            return _error("invalid_arguments", f"工具参数校验失败：{exc.errors()}")
        try:
            return tool.handler(args)
        except Exception as exc:  # noqa: BLE001 - tool failures are returned to the agent
            return _error("tool_execution_error", f"工具执行失败：{type(exc).__name__}: {exc}")


def _verified_order(db: Database, args: OrderArgs) -> tuple[dict | None, dict | None]:
    order = db.get_order(args.order_id)
    if order is None:
        return None, _error("order_not_found", "未找到该订单，请确认订单号是否正确。")
    if str(order.get("email_last4")) != args.email_last4:
        return None, _error(
            "identity_mismatch",
            "订单号与邮箱后四位不匹配。为保护隐私，请核对后重试；不能提供其他信息。",
        )
    return order, None


def _get_order(db: Database):
    def handler(args: GetOrderArgs) -> dict:
        order, error = _verified_order(db, args)
        if error:
            return error
        assert order is not None
        data = {
            "order_id": order["order_id"],
            "item_name": order["item_name"],
            "category": order["category"],
            "quantity": order["quantity"],
            "amount": order["amount"],
            "status": order["status"],
            "order_date": order["order_date"],
            "delivered_at": order["delivered_at"],
            "is_final_sale": bool(order["is_final_sale"]),
            "is_custom": bool(order["is_custom"]),
            "is_hygiene": bool(order["is_hygiene"]),
            "hygiene_opened": bool(order["hygiene_opened"]),
            "verified": True,
        }
        return _ok(data, "订单查询成功（已通过邮箱后四位验证）。")

    return handler


def _get_shipment(db: Database):
    def handler(args: GetShipmentArgs) -> dict:
        _, error = _verified_order(db, args)
        if error:
            return error
        shipment = db.get_shipment(args.order_id)
        if shipment is None:
            return _error(
                "shipment_not_found",
                "该订单目前没有物流记录，可能还没有发货或已经取消。",
            )
        data = {
            "order_id": shipment["order_id"],
            "carrier": shipment["carrier"],
            "tracking_number": shipment["tracking_number"],
            "status": shipment["status"],
            "shipped_at": shipment["shipped_at"],
            "eta": shipment["eta"],
            "delivered_at": shipment["delivered_at"],
            "last_event": shipment["last_event"],
            "last_event_at": shipment["last_event_at"],
        }
        return _ok(data, "物流查询成功。")

    return handler


def _eligibility(order: dict, reason: str, today: date) -> tuple[dict, str]:
    status = order["status"]
    if status == "cancelled":
        return (
            {
                "order_id": order["order_id"],
                "eligible": False,
                "reason_code": "cancelled",
                "days_since_delivery": None,
                "window_days": 0,
                "policy_refs": ["order-cancellation#发货前取消"],
            },
            "订单已取消，无需申请退货；如已扣款请联系客服核实退款。",
        )

    if status != "delivered" or not order.get("delivered_at"):
        return (
            {
                "order_id": order["order_id"],
                "eligible": False,
                "reason_code": "not_delivered",
                "days_since_delivery": None,
                "window_days": 0,
                "policy_refs": ["return-policy#退货期限"],
            },
            f"订单当前状态为 {status}，尚未签收，不适用签收后的退货期限；可先查询物流。",
        )

    delivered_date = date.fromisoformat(order["delivered_at"])
    days = max(0, (today - delivered_date).days)
    quality_reason = any(keyword in reason for keyword in QUALITY_KEYWORDS)

    if quality_reason:
        if days <= 15:
            prefix = ""
            if order["is_final_sale"]:
                prefix = "特卖/最终销售商品存在质量问题的，仍按 15 天政策处理。"
            elif order["is_custom"]:
                prefix = "定制商品存在质量问题的，仍按 15 天政策处理。"
            elif order["is_hygiene"]:
                prefix = "卫生用品存在质量问题的，仍按 15 天政策处理。"
            message = (
                f"{prefix}订单已签收 {days} 天，属于质量问题，可在签收后 15 个自然日内"
                "申请退货或换货；退货运费由卖家承担。"
            )
            return (
                {
                    "order_id": order["order_id"],
                    "eligible": True,
                    "reason_code": "eligible_quality",
                    "days_since_delivery": days,
                    "window_days": 15,
                    "policy_refs": [
                        "return-policy#退货期限",
                        "return-shipping-cost#质量问题或卖家责任",
                    ],
                },
                message,
            )
        return (
            {
                "order_id": order["order_id"],
                "eligible": False,
                "reason_code": "outside_quality_window",
                "days_since_delivery": days,
                "window_days": 15,
                "policy_refs": ["warranty-policy#保修期限", "return-policy#退货期限"],
            },
            f"订单已签收 {days} 天，超过质量问题 15 个自然日退货期限；可以咨询保修政策或转人工。",
        )

    if order["is_final_sale"]:
        return (
            {
                "order_id": order["order_id"],
                "eligible": False,
                "reason_code": "final_sale_no_reason",
                "days_since_delivery": days,
                "window_days": 0,
                "policy_refs": ["outlet-final-sale#退换规则"],
            },
            "该商品为特卖/最终销售商品，不支持 7 天无理由退货；质量问题仍可在签收后 15 天内申请。",
        )
    if order["is_custom"]:
        return (
            {
                "order_id": order["order_id"],
                "eligible": False,
                "reason_code": "custom_no_reason",
                "days_since_delivery": days,
                "window_days": 0,
                "policy_refs": ["custom-orders#取消与退货"],
            },
            "定制商品不支持无理由退货；质量问题仍可在签收后 15 天内申请。",
        )
    if order["is_hygiene"] and order["hygiene_opened"]:
        return (
            {
                "order_id": order["order_id"],
                "eligible": False,
                "reason_code": "hygiene_opened_no_reason",
                "days_since_delivery": days,
                "window_days": 0,
                "policy_refs": ["hygiene-items#已拆封"],
            },
            "该卫生用品已拆封，不支持无理由退换；质量问题仍可在签收后 15 天内申请。",
        )

    if days <= 7:
        message = (
            f"订单已签收 {days} 天，普通商品在签收后 7 个自然日内可申请无理由退货；"
            "商品需保持未使用、吊牌、包装和配件齐全；非质量原因退货运费由客户承担。"
        )
        if order["is_hygiene"]:
            message = (
                f"卫生用品未拆封，订单已签收 {days} 天，在签收后 7 个自然日内可申请无理由退货；"
                "需保留原包装和吊牌。"
            )
        return (
            {
                "order_id": order["order_id"],
                "eligible": True,
                "reason_code": "eligible_standard",
                "days_since_delivery": days,
                "window_days": 7,
                "policy_refs": [
                    "return-policy#退货期限",
                    "return-policy#退货条件",
                    "return-shipping-cost#非质量原因",
                ],
            },
            message,
        )

    return (
        {
            "order_id": order["order_id"],
            "eligible": False,
            "reason_code": "outside_return_window",
            "days_since_delivery": days,
            "window_days": 7,
            "policy_refs": ["return-policy#退货期限"],
        },
        f"订单已签收 {days} 天，超过普通商品 7 个自然日无理由退货期限；"
        "如属于质量问题，可在 15 个自然日内按质量问题申请。",
    )


def _check_return_eligibility(db: Database, today: date):
    def handler(args: CheckReturnEligibilityArgs) -> dict:
        order, error = _verified_order(db, args)
        if error:
            return error
        assert order is not None
        data, message = _eligibility(order, args.reason, today)
        return _ok({**data, "message": message}, message)

    return handler


def _create_ticket(db: Database):
    def handler(args: CreateTicketArgs) -> dict:
        _, error = _verified_order(db, args)
        if error:
            return error
        normalized_summary = " ".join(args.summary.split())
        raw_key = json.dumps(
            {
                "order_id": args.order_id,
                "issue_type": args.issue_type,
                "summary": normalized_summary.lower(),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        idempotency_key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        ticket, reused = db.create_ticket(
            order_id=args.order_id,
            issue_type=args.issue_type,
            summary=normalized_summary,
            priority=args.priority,
            needs_human=args.needs_human,
            idempotency_key=idempotency_key,
        )
        ticket_id = f"TKT-{int(ticket['ticket_id']):06d}"
        data = {
            "ticket_id": ticket_id,
            "order_id": ticket["order_id"],
            "issue_type": ticket["issue_type"],
            "summary": ticket["summary"],
            "priority": ticket["priority"],
            "needs_human": bool(ticket["needs_human"]),
            "status": ticket["status"],
            "created_at": ticket["created_at"],
            "reused": reused,
        }
        message = (
            f"已存在相同工单，返回原工单 {ticket_id}。"
            if reused
            else f"工单已创建：{ticket_id}。"
        )
        return _ok(data, message)

    return handler


def build_tool_registry(db: Database, today: date) -> ToolRegistry:
    tools = [
        Tool(
            name="get_order",
            description=(
                "查询订单详情并验证身份。需要用户提供订单号和邮箱后四位；缺少时先追问，不能猜测。"
                "返回商品、状态、签收日期等摘要，不返回邮箱或完整个人信息。"
            ),
            args_model=GetOrderArgs,
            handler=_get_order(db),
        ),
        Tool(
            name="get_shipment",
            description=(
                "查询订单物流。必须提供订单号和邮箱后四位进行身份验证。"
                "如果订单没有物流记录，会返回错误，不要编造物流信息。"
            ),
            args_model=GetShipmentArgs,
            handler=_get_shipment(db),
        ),
        Tool(
            name="check_return_eligibility",
            description=(
                "用代码规则判断订单是否符合退货条件。必须提供订单号、邮箱后四位和退货原因。"
                "返回 eligible、原因码、签收天数、退货期限窗口和政策引用。"
                "不要自行判断退货期限，必须调用此工具。"
            ),
            args_model=CheckReturnEligibilityArgs,
            handler=_check_return_eligibility(db, today),
        ),
        Tool(
            name="create_ticket",
            description=(
                "创建售后工单（写操作）。需要订单号、邮箱后四位、问题类型、摘要和优先级。"
                "普通对话中不会立即执行，会生成待确认操作；不要声称已经创建工单。"
            ),
            args_model=CreateTicketArgs,
            handler=_create_ticket(db),
            is_write=True,
        ),
    ]
    return ToolRegistry(tools)
