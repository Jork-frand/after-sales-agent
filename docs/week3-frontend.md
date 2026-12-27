# Week 3 前端总结：Streamlit 聊天页

- 日期：2026-12-27
- 范围：Streamlit 聊天页面 + 后端 API 客户端 + 确认/取消按钮
- 后端：继续使用 Week 2 的 FastAPI（端口 8000）；前端默认调用 `http://127.0.0.1:8000`
- 测试：**59 passed**（原 48 + API client 6 + UI AppTest 5）

## 新增文件

- `ui/__init__.py`
- `ui/api_client.py`
  - `AfterSalesAPIClient`：`health()`、`chat()`、`confirm()`、`get_trace()`。
  - 使用 `httpx`，支持注入 `transport`，所以可以用 `MockTransport` 做离线测试。
  - 把连接失败、超时、HTTP 4xx/5xx 转成可读的 `ApiError`。
- `ui/streamlit_app.py`
  - 聊天输入、用户/助手消息气泡。
  - 引用来源展开：标题、`doc_id#section`、snippet。
  - 工具调用展开：名称、状态（成功/失败/待确认/已取消）、参数、结果、message。
  - 完整 Trace JSON 展开（通过 `/traces/{trace_id}` 懒取并存入消息）。
  - `pending_action` 卡片：**确认创建** / **取消** 按钮。
  - 侧边栏：API 地址、后端健康状态、当前订单/工具数量、会话 ID、“新对话”。
- `tests/test_ui_api_client.py`：6 个测试
- `tests/test_ui_app.py`：5 个 AppTest

## 实现要点

### 1. API 客户端独立出来

页面不直接写 `httpx.post`，而是通过 `AfterSalesAPIClient`：

```python
client = AfterSalesAPIClient("http://127.0.0.1:8000")
health = client.health()
answer = client.chat(session_id, "退货多久到账？")
trace = client.get_trace(answer["trace_id"])
```

这样 API 错误处理和 UI 渲染可以分开测试，也方便以后换成正式前端时复用。

### 2. 确认按钮只走 `/agent/confirm`

当聊天响应包含 `pending_action` 时，消息下方出现：

- 确认创建 → `client.confirm(session_id, action_id, True)`
- 取消 → `client.confirm(session_id, action_id, False)`

前端从不直接调用 `create_ticket` 工具。成功确认后，旧消息的 `pending_action` 被清空，新响应作为下一条助手消息追加；取消同理。

当用户继续发新消息且后端返回成功后，旧的 pending 卡片会被清除，因为后端此时已经确认、取消或清掉了旧的 pending。请求失败时不会清除，保留给用户重试。

### 3. AppTest 注入 fake client

`streamlit_app.py` 会优先使用 `st.session_state["_api_client"]`。测试时注入一个 FakeClient，不启动真实后端、不调用 Ollama：

```python
at = AppTest.from_file("ui/streamlit_app.py")
at.session_state["api_base_url"] = "http://fake"
at.session_state["_api_client"] = FakeClient()
at.session_state["messages"] = []
at.session_state["session_id"] = "test-session"
at.run()
```

测试覆盖：

1. 页面标题、聊天输入、侧边栏健康状态；
2. 聊天后渲染回答、引用 expander、工具 expander、Trace JSON；
3. 点击“确认创建”调用 `/agent/confirm`，出现 `TKT-...`；
4. 点击“取消”传 `approve=False`，出现取消提示；
5. “新对话”清空消息并换新 session id。

## 真实联调结果

### 基础健康检查

- `GET http://127.0.0.1:8000/health`：`status=ok`、`orders=200`、`tools=[get_order, get_shipment, check_return_eligibility, create_ticket]`、`dense_enabled=true`。
- `GET http://127.0.0.1:8501/_stcore/health`：`ok`。
- `GET http://127.0.0.1:8501`：200。

### Streamlit AppTest + 真实后端

- 初始页面：无 exception，有 1 个聊天输入，侧边栏显示“后端正常 · 200 订单 · 4 个工具”。
- 输入“普通商品签收后多久可以无理由退货？”：
  - 后端返回“7 个自然日内可申请无理由退货”；
  - 出现 `引用来源（1）` 和 `完整 Trace（JSON）`；
  - 没有 exception。
- 输入“帮我查一下订单 ORD-1001，邮箱后四位是 1234。”：
  - 调用了 `get_order`；
  - 页面出现 `工具调用（1）`。
- 输入建工单提示（`ORD-1006` / 后四位 `6789`）：
  - 返回 `pending_action`；
  - 页面出现“确认创建”和“取消”按钮；
  - 点击“取消”后，真实后端返回“已取消该操作，没有执行任何修改。”；
  - 按钮消失，SQLite 工单数仍为 **0**。

> 本次没有用真实浏览器截图验证视觉排版；页面元素、状态和按钮路径用 Streamlit AppTest 验证。实际浏览器打开可能受本机自动化环境限制。
>
> 真实 Ollama 的文案偶有额外免责声明（例如查订单后又问退货原因），属于 Week 2 的模型/prompt 质量问题；前端能正确展示后端返回，不影响本次 UI 交付。

## 运行方式

```powershell
# 终端 1：后端
cd D:\AI\deepseek\AI应用开发工程师项目\after-sales-agent
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --port 8000

# 终端 2：前端
cd D:\AI\deepseek\AI应用开发工程师项目\after-sales-agent
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.port 8501
```

打开 `http://127.0.0.1:8501`。侧边栏可修改后端 API 地址，默认 `http://127.0.0.1:8000`。

## 当前限制

1. 聊天记录只存在 Streamlit `session_state`；刷新页面或重启 Streamlit 会清空界面聊天记录（后端 trace 还在 `data/traces.jsonl`）。
2. 仍没有流式输出：等待模型/工具时显示 spinner，返回后整段显示。
3. 没有登录、多用户隔离和多浏览器会话测试。
4. 没有做正式的浏览器视觉回归测试；AppTest 覆盖页面元素和交互逻辑，不覆盖像素级排版。
5. 后端侧 pending action 仍在进程内内存中；服务重启会丢失，已确认工单在 SQLite。

## 下一步

1. rerank 与 top-1 对比。
2. 完整状态机（缺订单信息、身份验证失败、确认/取消/转人工）。
3. 120 条评测集 + holdout。
4. 项目二 Agent EvalOps。
