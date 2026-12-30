# 状态机与多轮对话（2026-12-30）

- 范围：为 `AfterSalesAgent` 增加显式的会话状态、缺信息追问、身份验证失败处理、写操作确认/取消和转人工状态
- 实现方式：Python 状态枚举 + 每会话上下文 + 现有 LLM 工具循环（没有引入 LangGraph）
- 测试：**86 passed**；新增 `tests/test_state_machine.py` 19 个测试，并扩展了 API 确认状态断言
- 数据与工具：评测集和 gold 未改；4 个工具的参数契约和 SQLite 表结构未改；Streamlit 页面代码未改

## 解决的问题

Week 2–3 的版本已经能查询订单、物流、退货资格和创建工单，但多轮控制主要依赖：

- 历史消息里是否出现 `ORD-xxxx`；
- 关键词路由；
- LLM 自己决定是否调用工具；
- 进程内的 `_pending` 字典。

这带来几个具体缺口：

1. 用户只说“我要查订单”时，没有确定性的追问；如果模型不调用工具，就可能被当成政策问题。
2. 只给订单号、没给邮箱后四位时，同样依赖模型或工具校验，缺少明确状态。
3. 工具返回 `identity_mismatch` 后，没有记录“等待重新验证”的状态，用户下一次只回复 `1234` 时未必能继续原任务。
4. 模型若把订单号/邮箱参数换成别的订单，缺少会话级守卫；只靠模型传入参数。
5. 历史里只要出现过订单号，后续无关的政策问题也可能被路由到工具路径。
6. `确认一下退货政策` 这类文本不能被误当成独立“确认”指令，更不能执行待确认写操作。
7. 用户明确说“转人工”时，需要一个明确的 `escalated` 状态。

## 状态定义

代码位于 `app/agent/state.py`：

| 状态 | 含义 | 主要出口 |
|---|---|---|
| `idle` | 当前没有等待用户补充或确认的内容 | 新订单请求 → `need_order`/`need_verify`/`diagnose`；明确转人工 → `escalated` |
| `need_order` | 需要订单号才能继续 | 用户补充订单号 → `need_verify` 或 `diagnose`；改问政策 → `idle` |
| `need_verify` | 需要邮箱后四位验证身份 | 用户提供后四位 → `diagnose`；身份不匹配 → 留在 `need_verify` |
| `diagnose` | 本轮正在调用只读工具/生成回答的过渡态 | 成功 → `idle`；写操作 → `confirm_write`；失败/拒答 → `escalated` |
| `confirm_write` | 有待确认写操作 | 独立“确认” → `ticketed`；独立“取消” → `idle`；其他消息 → 清掉 pending 后重新路由 |
| `ticketed` | 写操作已确认成功 | 新消息继续处理；重复确认不会再次写库 |
| `escalated` | 需要人工/已转人工 | 新消息可以重新进入处理流程 |

`ConversationContext` 保存：

```text
order_id
email_last4
verification_failures
state
```

上下文和 `_pending` 仍然是**进程内内存状态**；服务重启会丢失，已在 SQLite 落库的工单不会丢失。

## 关键流程

### 1. 缺信息时确定性追问

```text
“我要查我的订单”
  → 没有订单号 → state=need_order
  → 不调用 LLM，不调用工具
  → 回答“请提供订单号（例如 ORD-1001）”

“ORD-1001”
  → 有订单号、没有邮箱后四位 → state=need_verify
  → 不调用 LLM
  → 回答“请提供订单 ORD-1001 的邮箱后四位”

“1234”
  → 上下文完整 → state=diagnose
  → 进入工具循环，调用 get_order
  → 成功后 state=idle
```

订单号和邮箱后四位用确定性正则提取：

- 订单号 `ORD-\d{4}`，大小写不敏感，同一句有多个时取最后一个。
- 显式“后四位/尾号 + 4 位数字”可以在任意工具路径中提取。
- 只有单独的四位数字，而且当前状态是 `need_verify` 时才接受；避免把 `ORD-1001` 或普通数字误当验证码。
- 如果用户换了订单号，会清空旧的 `email_last4` 和失败计数，要求重新验证新订单。

### 2. 不再用历史里的订单号劫持所有后续问题

旧实现会在最近历史中搜索 `ORD-xxxx`，因此用户查过订单后，接着问一个通用政策问题也可能进入工具路径。

现在的路由：

- 当前消息有订单号或明确的订单/工具意图 → 工具路径。
- 当前没有新身份信息，也不像针对已查订单的续问 → 政策 RAG。
- 两者都有订单上下文时，支持“那物流呢”“这个订单能退吗”这类短续问；带“政策/流程/怎么/多久”等政策词的句子优先走政策 RAG。

这仍然是关键词和短语启发式，不是训练出来的意图分类器。

### 3. 工具参数与会话绑定

`_guard_tool_arguments` 在工具执行前检查 `get_order`、`get_shipment`、`check_return_eligibility` 和 `create_ticket`：

- 模型漏传 `order_id` 或 `email_last4` 时，自动从当前会话上下文补全；
- 模型显式传了一个与上下文不同的订单号/邮箱后四位时，返回 `context_mismatch`，**不执行工具**，把这个错误回传给模型；
- 工具自身的 Pydantic 校验仍然保留，守卫不替代参数合法性校验。

这样即使模型被提示注入或产生幻觉，也不能在当前会话里查询另一个订单。

### 4. 身份验证失败与重试

只读工具返回 `identity_mismatch` 时：

- 清空 `email_last4`，保留订单号和用户原诉求；
- `verification_failures += 1`；
- `state` 回到 `need_verify`；
- 默认最多 3 次失败；达到上限后 `state=escalated`、`needs_human=true`；
- `order_not_found` 会清空订单号和邮箱，回到 `need_order`；
- 任一工具成功执行后，失败计数清零。

真实联调第一次跑这里时发现了一个单元测试没有覆盖的问题：

- 第一次给错 `9999`，模型正确调用 `get_order`，工具返回 `identity_mismatch`；
- 用户只回复 `1234` 后，Qwen 却没有调用工具，而是回复“请提供订单号和邮箱后四位”。

原因是历史上下文和系统提示词仍让模型认为信息不完整。修复方式不是把工具执行交给模型碰运气，而是在该状态下追加明确的【状态机提示】：

```text
用户刚刚补充了邮箱后四位，订单号和邮箱后四位现已完整。
请立即根据用户之前的诉求调用相应的只读工具
（get_order、get_shipment 或 check_return_eligibility），
不要再向用户索要订单号或邮箱后四位，也不要直接回答无法确认。
```

同时系统提示词增加了“【会话上下文】已经给出订单号和邮箱后四位时必须直接调用工具”的规则。修复后，真实 Ollama 的第二轮成功调用 `get_order`，状态回到 `idle`。

这个回归场景由 `test_identity_retry_prompt_forces_model_to_continue_tool_task` 覆盖：fake 模型只有在看到状态机提示时才调用工具，因此它能真正暴露“提示词缺失时又退化为文字追问”的问题。

### 5. 确认只接受独立控制词

只有在 `confirm_write` 且有 pending action 时，才把规范化后的**完整消息**匹配确认/取消词：

```text
确认 / 确认创建 / 好的 / 是的 → 执行
取消 / 取消创建 / 不用了 → 取消
```

`确认一下退货政策` 不匹配任何完整控制词：

- 不会执行 pending 写操作；
- pending action 会被清掉；
- 按新问题重新路由；
- 因此不会出现“用户以为在问政策，系统却创建了工单”。

### 6. 明确转人工

规范化后为“转人工”“人工客服”“找人工”“我要人工客服”等明确短语时，状态直接变为 `escalated`，返回 `needs_human=true`，不调用 LLM/工具。更复杂的“先帮我处理……再转人工”仍会走正常工具路径。

## trace 和 API

`ChatResponse` 新增带默认值的字段：

```json
{"state": "need_order"}
```

它由 `/agent/chat` 和 `/agent/confirm` 返回，旧调用方不依赖该字段也能继续工作；当前 Streamlit 页面不渲染它，但完整 Trace JSON 可以看到状态转换。

- `state_prompt` trace：`dialogue_state.previous/current/missing`
- `tool_chat` trace：`dialogue_state.previous/current/verification_failures`
- `confirmation` trace：`dialogue_state.previous/current/verification_failures`
- `handoff` trace：明确转人工，`dialogue_state.previous/current`
- 政策 RAG 仍由原有 `BaselineAgent` 执行；它的 trace 没有新增 `dialogue_state`，API 响应的 `state` 仍会由外层更新。

## 测试与覆盖

新增 `tests/test_state_machine.py`（19 个）覆盖：

- 订单号/邮箱后四位提取、最后一个订单号、独立四位数字限制；
- 缺订单号/缺邮箱时不调用 LLM；
- 多轮补全后调用 `get_order`；
- 等待身份信息时切到政策问题仍走政策 RAG；
- 已验证上下文支持“那物流呢”续问；
- 工具参数补全、`context_mismatch` 阻止跨订单调用；
- `identity_mismatch` 后回到 `need_verify`，下一次四位数字重试成功；
- 连续失败达到上限后 `escalated`；
- 待确认取消、确认后 `ticketed`、重复确认不重复写库；
- 非独立“确认…”文本不执行写操作；
- 明确转人工直接 `escalated`；
- `order_not_found` 清空身份并回到 `need_order`；
- 换订单后重新要求邮箱验证；
- 身份重试时状态机提示的回归测试。

此外，`tests/test_api.py` 验证 `/agent/chat` 返回 `confirm_write`，`/agent/confirm` 返回 `ticketed`。

## 真实 Ollama 联调

本轮 smoke 使用临时 SQLite 和临时 trace 文件，真实 Qwen 2.5 7B；为缩短时间关闭了 dense 和 rerank，状态机、工具和确认链路保持真实。`tickets` 数字来自临时库。

| 场景 | 结果 |
|---|---|
| 多轮补全 | `我要查一下我的订单` → `need_order`；`ORD-1001` → `need_verify`；`1234` → 调用 `get_order`，`idle`；`那物流呢` → 调用 `get_shipment`，`idle` |
| 错误身份重试 | `9999` → `identity_mismatch`，`need_verify`；修复提示后回复 `1234` → 调用 `get_order` 成功，`idle` |
| 取消待确认工单 | 创建工单请求 → `confirm_write`，工单数 0；回复 `取消` → `idle`，工单数仍为 0 |
| 确认创建工单 | 创建工单请求 → `confirm_write`，工单数 0；回复 `确认` → `ticketed`，返回 `TKT-000001`，工单数 1 |
| 明确转人工 | 回复 `转人工` → `escalated`、`needs_human=true`，没有 LLM/工具调用 |
| 非独立确认文本 | 有待确认工单时回复 `确认一下退货政策`：pending 被清掉，没有新建工单；真实 Qwen 的回答包含“建议转人工客服”，因此 `needs_human=true`、`state=escalated`，而不是 `idle` |

真实联调还暴露了与状态机无关的既有回答质量问题：例如身份重试成功后，Qwen 仍给出“签收后 30 天内可以申请退货”这类与政策资料不一致的表述。状态机和工具调用可以正确，但最终回答质量仍需后续评测和 prompt 改进，不能把“工单创建成功”或“工具调用成功”当成答案正确。

## 30 条政策回归

运行：

```powershell
.\.venv\Scripts\python.exe scripts/quick_eval.py --limit 30 --output data/eval_reports/state-tools-30.json
```

2026-12-30 工具开启的一次运行：

- 检索 hit@5：1.00
- 检索 top-1：0.72
- 政策点全覆盖：0.92
- 拒答率：0.80
- 错误 case：0
- 本次 30 条中没有触发任何工具调用，也没有 pending action
- 平均延迟：3494.20 ms（单次运行，未做延迟 A/B，不据此和旧运行比较）

功能指标与之前的工具开启基线一致。状态机主要覆盖工具/确认链路；30 条政策集的工具分支覆盖为零，说明还需要专门的多轮、工具和边界评测集。

## 当前限制

1. 状态、订单上下文、pending action 都在内存里；服务重启会丢失，已经确认写入的工单在 SQLite。
2. 意图路由仍是关键词/短语规则，像“人工客服几点上班”这类包含弱工具关键词但实际是政策咨询的句子仍可能误判。
3. 续问识别只支持有限的短语（如“那物流呢”“这个订单能退吗”）；更自然的指代需要专门的 intent/query rewrite。
4. 明确的短句转人工已经确定性处理；复杂转人工仍依赖路由和工具流程。
5. Qwen 的回答质量仍有波动，状态机只保证流程和约束，不保证政策表述准确。
6. 政策 RAG 的 trace 还没有统一的 `dialogue_state` 字段；只有工具/确认/追问/转人工路径写了该字段。
7. 还没有多轮、工具调用和身份验证的正式评测集；当前 30 条政策集不能衡量这次状态机的效果。

## 下一步

- 扩展评测：缺订单号、缺邮箱后四位、错误身份重试、确认/取消、多轮指代、提示注入和跨订单参数。
- 把会话状态与 pending action 持久化，支持服务重启。
- 继续做 rerank 的 holdout/cross-encoder 验证，完成状态机的可观测性统一。

## 面试时可讲的点

> 我没有用 LangGraph，而是把售后 Agent 的关键控制流显式写成状态机：缺订单号、缺邮箱后四位、身份验证失败、待确认写操作、已建工单和转人工各有状态。LLM 仍负责工具选择，但工具参数会被会话上下文约束，写操作必须精确的确认词，非独立“确认一下退货政策”不会执行。真实联调还发现身份验证重试时 Qwen 不肯重新调用工具，我为这个状态补了明确的提示并加了能触发问题的回归测试。当前测试 86 个全部通过。
