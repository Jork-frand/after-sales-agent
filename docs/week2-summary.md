# Week 2 总结：订单工具与 Function Calling

- 日期：2026-12-26
- 范围：SQLite 订单/物流/工单数据、4 个工具、原生 tool calling、工具循环、写操作确认、API `/agent/confirm`
- 运行模型：本机 Ollama `qwen2.5:7b-instruct-q4_K_M`；embedding `bge-m3`
- 测试：**48 passed**（不使用 Ollama / 外部 API）
- 数据：200 订单、173 物流记录、工单表；模拟日期 `2026-12-26`

## 本次交付

1. **SQLite 数据层**（`app/seed.py`、`app/db.py`、`scripts/seed_db.py`）
   - 20 个特殊订单覆盖 7/15 天边界、最终销售、定制、已拆封/未拆封卫生用品、未签收、已取消和已超期。
   - 其余订单由固定随机种子补齐到 200 条，可重复生成。
   - 数据库在应用启动时自动初始化；`data/app.db` 已加入 gitignore。

2. **四个工具**（`app/tools.py`）
   - `get_order`、`get_shipment`、`check_return_eligibility`、`create_ticket`。
   - Pydantic 参数校验；统一返回 `{ok, data, error, message}`。
   - 订单工具都要求 `order_id` + 邮箱后四位，防止只凭订单号查询他人信息。
   - 退货资格由代码规则计算，不交给 LLM 自由判断。
   - `create_ticket` 用订单号、问题类型和摘要生成幂等键，重复调用返回同一工单。
   - 工具失败返回结构化 error，不抛异常给 API。

3. **原生 tool calling**（`app/llm.py`）
   - `LLMResult.tool_calls` 新增 `ToolCall(id, name, arguments)`。
   - Ollama 与 OpenAI 兼容客户端都支持 `tools` 参数。
   - 统一消息格式，分别转换成 Ollama 的 `tool_name` / `function.arguments` 和 OpenAI 的 `tool_call_id` / JSON 参数字符串。
   - 支持解析工具调用和工具结果回传；已有 mock HTTP 单测。

4. **工具 Agent**（`app/agent/after_sales.py`）
   - `AfterSalesAgent` 继承 Week 1 的 `BaselineAgent`。
   - 通用政策问题走 Week 1 政策 RAG 路径；含订单号或明确订单意图的问题走工具循环。
   - 工具循环最多 4 步，记录每一步的 LLM 调用、工具参数、结果、错误和延迟。
   - `create_ticket` 在普通 chat 中只生成 `pending_action`，不写库。
   - 用户回复“确认”或在 API 调用 `/agent/confirm` 后才执行；支持取消。
   - `PendingAction` 是目前进程内的内存状态，重启会丢失；已创建的工单在 SQLite 中持久化。

5. **API**
   - 新增 `POST /agent/confirm`。
   - `/health` 新增 `orders`、`tools`、`max_tool_steps`。
   - `ChatResponse.tool_calls` 保存每一步的工具执行摘要；`pending_action` 包含 `action_id` 等确认信息。

## 真实 Ollama smoke 结果

| 场景 | 实际行为 |
|---|---|
| `ORD-1001`，后四位 `1234`：查订单 | 调用 `get_order`，返回防风冲锋衣、已签收、899 元 |
| `ORD-1002`，后四位 `2345`，质量问题，签收 10 天 | 调用 `check_return_eligibility`，`eligible_quality`，15 天，回答正确 |
| `ORD-1008`，后四位 `8901`：查物流 | 调用 `get_shipment`，返回运输中、承运商和预计送达时间 |
| `ORD-1006`，后四位 `6789`：创建工单 | 首次提示未触发 `create_ticket`；增加路由提示后生成 `pending_action`，确认后写入 `TKT-000001` |
| HTTP API | `/health`、`/agent/chat`、`/agent/confirm` 端到端通过 |

## 评测结果（30 条政策开发集）

| 配置 | hit@5 | top-1 | 政策点全覆盖 | 拒答率 | 平均延迟 |
|---|---|---|---|---|---|
| 政策-only（`--no-tools`） | 1.00 | 0.72 | 0.92 | 0.80 | 2642.82 ms |
| 工具开启 | 1.00 | 0.72 | 0.92 | 0.80 | 2641.27 ms |

- 政策-only 报告：`data/eval_reports/20261226-003834.json`
- 工具开启报告：`data/eval_reports/20261226-003709.json`
- 政策-only 的 prompt tokens 19,519 / completion 2,515；工具开启为 20,671 / 2,561。
- 工具开启后政策指标没有下降；通用政策问题不会误触发订单工具。
- 政策点 0.92 的两个失败仍是 `ret-006`（漏“中国境内”）和 `ret-014`（漏默认 DDP）。
- 拒答率 0.80（4/5）是修正后的口径：`ref-002` 是带引用的部分回答，不是硬拒答；旧口径按关键字把它算成拒答，虚高为 1.00。

## 本周踩的真实坑

### 1. 工具齐全后，Qwen 在通用政策问题上过度调用工具

第一次工具开启评测时，政策点覆盖从 0.92 掉到 **0.36**：模型对“签收后多久能退”这类通用问题也回复“请提供订单号和邮箱后四位”。

修复：在 `AfterSalesAgent` 前加入规则路由：只有出现订单号或明确订单意图关键词（查订单、订单号、物流单号、工单、投诉等）才走工具路径；通用政策问题回到经过验证的政策 RAG 提示词。修复后政策点恢复到 0.92。

这个经历说明：**工具不是越多越好；需要先路由意图，再决定给模型看什么工具和资料。**

### 2. 工单意图有时不触发 create_ticket

“请给 ORD-1006 建工单，水袋漏水”首次只回复“需要调用 check_return_eligibility”，没有真正调用工具。修复：当用户消息同时包含订单号、邮箱后四位和工单/投诉/转人工关键词时，在用户消息末尾追加路由提示，明确要求第一步调用 `create_ticket`。修复后真实 Ollama 调用成功并进入确认流程。

### 3. 模型引用格式带 `doc_id:` 前缀

模型会写 `[doc_id：return-policy#退货期限]`。`_citations` 现在会先归一化这种前缀，再匹配真实 chunk；同时新增单测防止回归。

### 4. 工具回答里的“无法确认”不一定是拒答

`get_order` 成功后模型曾补充一句“根据现有资料无法确认是否需要调用其他工具”。旧逻辑因出现“无法确认”把整条回答标成 insufficient。修复：只要有工具调用记录，就不按关键字把整条回答判成政策拒答；是否转人工由回答内容和工具状态共同决定。

### 5. 拒答指标口径修正

见 [Week 1 评测与失败分析](week1-eval-summary.md) 的“拒答口径修正”。评测代码的口径也必须和 Agent 的 `insufficient_evidence` 行为一致。

## 尚未完成 / 下一步

1. **rerank**：top-1 仍为 0.72；下一步可做 cross-encoder 重排并对 top-1、延迟、成本做 A/B。
2. **完整状态机**：当前主要靠路由 + prompt + 工具校验；Week 3 应明确 `need_order`、`need_verify`、`confirm_write`、`escalated` 等状态。
3. **Streamlit 界面**：展示引用、tool trace 和确认按钮。
4. **正式 120 条评测集 + holdout**：补充多轮、工具调用、工具失败、提示注入场景。
5. **项目二 EvalOps**：把 120 条评测、基线对比和 CI 门禁做成独立项目。

## 相关文件

- 代码：`app/db.py`、`app/seed.py`、`app/tools.py`、`app/agent/after_sales.py`、`app/llm.py`、`app/api/main.py`
- 新测试：`tests/test_db.py`、`tests/test_tools.py`、`tests/test_llm_tools.py`、`tests/test_tool_agent.py`
- 演示订单：[data/demo_orders.md](../data/demo_orders.md)
