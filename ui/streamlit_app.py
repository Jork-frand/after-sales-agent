from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from ui.api_client import AfterSalesAPIClient, ApiError  # noqa: E402

DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

TOOL_STATUS_LABELS = {
    "ok": "成功",
    "error": "失败",
    "pending_confirmation": "待确认",
    "cancelled": "已取消",
}


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex[:12]
    if "api_base_url" not in st.session_state:
        st.session_state["api_base_url"] = DEFAULT_API_BASE_URL


def get_api_client() -> AfterSalesAPIClient:
    client = st.session_state.get("_api_client")
    if client is None:
        client = AfterSalesAPIClient(st.session_state["api_base_url"])
        st.session_state["_api_client"] = client
    return client


def append_assistant_message(messages: list[dict], response: dict, client) -> dict:
    message = {"role": "assistant", **response}
    trace_id = response.get("trace_id")
    if trace_id:
        try:
            message["trace"] = client.get_trace(trace_id)
        except ApiError:
            message["trace"] = None
    else:
        message["trace"] = None
    messages.append(message)
    return message


def render_citations(citations: list[dict]) -> None:
    with st.expander(f"引用来源（{len(citations)}）"):
        for index, citation in enumerate(citations):
            title = citation.get("title") or citation.get("doc_id") or "政策文档"
            doc_id = citation.get("doc_id") or ""
            section = citation.get("section") or ""
            snippet = citation.get("snippet") or ""
            st.markdown(f"**{title}** · `{doc_id}#{section}`")
            if snippet:
                st.caption(snippet)
            if index < len(citations) - 1:
                st.divider()


def render_tool_calls(tool_calls: list[dict]) -> None:
    with st.expander(f"工具调用（{len(tool_calls)}）"):
        for index, call in enumerate(tool_calls):
            name = call.get("name") or "unknown"
            status = call.get("status") or "unknown"
            status_label = TOOL_STATUS_LABELS.get(status, status)
            st.markdown(f"**{name}** · `{status}` {status_label}")
            if call.get("message"):
                st.caption(call["message"])
            arguments = call.get("arguments")
            if arguments:
                st.caption("参数")
                st.json(arguments)
            result = call.get("result")
            if result is not None:
                st.caption("结果")
                st.json(result)
            if call.get("error"):
                st.error(f"{call['error']}")
            if index < len(tool_calls) - 1:
                st.divider()


def handle_confirmation(
    client,
    session_id: str,
    messages: list[dict],
    message: dict,
    approve: bool,
) -> None:
    pending = message.get("pending_action") or {}
    action_id = pending.get("action_id")
    if not action_id:
        st.error("没有找到待确认的操作。")
        return
    try:
        with st.spinner("正在确认…" if approve else "正在取消…"):
            response = client.confirm(session_id, action_id, approve)
    except ApiError as exc:
        st.error(f"操作失败：{exc}")
        return
    message["pending_action"] = None
    message["resolved_action"] = "confirmed" if approve else "cancelled"
    append_assistant_message(messages, response, client)
    st.rerun()


def render_assistant_message(message: dict, client, session_id: str, messages: list[dict]) -> None:
    with st.chat_message("assistant", avatar="🏔️"):
        st.markdown(message.get("answer", ""))
        if message.get("needs_human"):
            st.caption("⚠️ 已标记需要人工客服")
        elif message.get("insufficient_evidence"):
            st.caption("ℹ️ 资料不足，已转人工")

        citations = message.get("citations") or []
        if citations:
            render_citations(citations)

        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            render_tool_calls(tool_calls)

        pending = message.get("pending_action")
        if pending:
            with st.container(border=True):
                st.markdown("**待确认操作**")
                st.write(pending.get("summary") or pending.get("tool_name"))
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button(
                    "确认创建",
                    key=f"confirm-{pending.get('action_id')}",
                    type="primary",
                ):
                    handle_confirmation(client, session_id, messages, message, True)
                if cancel_col.button(
                    "取消",
                    key=f"cancel-{pending.get('action_id')}",
                ):
                    handle_confirmation(client, session_id, messages, message, False)

        trace = message.get("trace")
        if trace:
            with st.expander("完整 Trace（JSON）"):
                st.json(trace)
        if message.get("trace_id"):
            st.caption(f"trace_id: {message['trace_id']}")


def handle_chat(client, prompt: str) -> None:
    messages = st.session_state["messages"]
    session_id = st.session_state["session_id"]
    messages.append({"role": "user", "content": prompt})
    try:
        with st.spinner("正在检索政策、调用工具并生成回答…"):
            response = client.chat(session_id, prompt)
    except ApiError as exc:
        st.error(f"请求失败：{exc}")
        return

    # A successful new chat response means any earlier pending action has been
    # handled, confirmed, or cleared by the backend. Do not leave stale buttons.
    for old_message in messages:
        if old_message.get("pending_action"):
            old_message["pending_action"] = None
    append_assistant_message(messages, response, client)
    st.rerun()


def render_sidebar() -> AfterSalesAPIClient:
    st.sidebar.header("山野装备 · 售后助手")
    st.sidebar.caption("政策 RAG · 订单工具 · 人工确认")

    api_base_url = st.sidebar.text_input("后端 API 地址", key="api_base_url")
    previous_url = st.session_state.get("_active_api_url")
    if previous_url is not None and previous_url != api_base_url:
        st.session_state.pop("_api_client", None)
    st.session_state["_active_api_url"] = api_base_url
    client = get_api_client()

    try:
        health = client.health()
    except ApiError as exc:
        st.sidebar.error(f"后端未连接：{exc}")
    else:
        orders = health.get("orders", 0)
        tools = health.get("tools", [])
        st.sidebar.success(f"后端正常 · {orders} 订单 · {len(tools)} 个工具")
        st.sidebar.caption(
            f"LLM: {health.get('llm_provider', '-')} · "
            f"dense: {health.get('dense_enabled', '-')}"
        )

    st.sidebar.divider()
    st.sidebar.caption("当前会话 ID")
    st.sidebar.code(st.session_state["session_id"], language=None)
    if st.sidebar.button("新对话"):
        st.session_state["messages"] = []
        st.session_state["session_id"] = uuid.uuid4().hex[:12]
        st.rerun()

    st.sidebar.divider()
    st.sidebar.caption("演示数据：品牌、订单、政策和工单均为模拟，仅用于学习。")
    return client


def render_welcome() -> None:
    st.markdown("### 今天想咨询什么？")
    st.write(
        "直接输入问题即可。涉及具体订单时，请同时提供订单号和邮箱后四位。"
    )
    st.markdown(
        "- 普通商品签收后多久可以无理由退货？\n"
        "- 帮我查一下订单 ORD-1008 的物流，邮箱后四位 8901。\n"
        "- 订单 ORD-1002 的背包有质量问题，签收 10 天了还能退吗？邮箱后四位 2345。\n"
        "- 请帮我给订单 ORD-1006 创建一个售后工单，邮箱后四位 6789，水袋漏水。"
    )
    with st.expander("演示订单和示例问题"):
        st.markdown(
            "常用测试订单：\n\n"
            "- `ORD-1001` / 后四位 `1234`：普通订单，可查询\n"
            "- `ORD-1002` / 后四位 `2345`：签收 10 天，无理由超期，质量问题可退\n"
            "- `ORD-1008` / 后四位 `8901`：运输中，可查物流\n"
            "- `ORD-1004` / 后四位 `4567`：特卖最终销售\n"
            "- `ORD-1006` / 后四位 `6789`：卫生用品已拆封\n\n"
            "更多说明见项目里的 `data/demo_orders.md`。"
        )


def main() -> None:
    st.set_page_config(
        page_title="山野装备 · 跨境售后助手",
        page_icon="🏔️",
        layout="centered",
    )
    st.markdown(
        """
        <style>
          .block-container { padding-top: 2.2rem; max-width: 980px; }
          [data-testid="stChatMessage"] { border-radius: 14px; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    init_state()
    client = render_sidebar()

    st.title("🏔️ 山野装备 · 跨境售后助手")
    st.caption("政策 RAG · 订单工具 · Function Calling · 人工确认")
    st.info("演示数据：品牌、订单、政策和工单均为模拟，仅用于学习与作品集展示。", icon="ℹ️")

    prompt = st.chat_input("输入问题，例如：订单 ORD-1002 有质量问题还能退吗？")
    if prompt:
        handle_chat(client, prompt)

    messages = st.session_state["messages"]
    if not messages:
        render_welcome()
    else:
        for message in messages:
            role = message.get("role")
            if role == "user":
                with st.chat_message("user", avatar="🧑"):
                    st.markdown(message.get("content", ""))
            else:
                render_assistant_message(
                    message,
                    client,
                    st.session_state["session_id"],
                    messages,
                )


if __name__ == "__main__":
    main()
