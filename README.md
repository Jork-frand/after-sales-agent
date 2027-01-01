# 山野装备跨境售后 Agent

一个面向跨境电商售后场景的 RAG / Agent 项目。当前进度是 **多轮状态专项评测**：在 Week 1 政策 RAG、Week 2 订单工具 / Function Calling、Week 3 Streamlit 前端、Week 4 rerank 实验和显式状态机之后，新增 12 个场景的专项评测脚本、真实 Ollama 复跑，并修复了续问提示和多订单号上下文两个问题。

> 数据均为模拟（虚构品牌“山野装备”、虚构订单与政策文档），仅用于学习与作品集演示。

## 当前进度

### Week 1（已完成）

- 25 篇售后政策 Markdown 文档，按章节切块，共 101 个 chunk，保留 `doc_id`、标题、章节、生效日期、来源。
- BM25 + dense（Ollama `bge-m3`）+ RRF 混合检索；dense 不可用时自动降级为 BM25。
- 检索证据门：dense 相似度阈值 0.55 + BM25 词面覆盖率；证据不足时拒答并转人工。
- FastAPI：`/health`、`/agent/chat`、`/traces/{trace_id}`；回答带引用、拒答、会话历史、JSONL trace。
- 30 条开发集 + `scripts/quick_eval.py`；测试使用 fake LLM / fake embedder，不依赖 Ollama。

### Week 2（已完成）

- SQLite 模拟数据：**200** 条订单、**173** 条物流记录、工单表；包含普通、质量问题、7/15 天边界、特卖、定制、卫生用品、未签收、已取消等场景。
- 4 个工具，全部有 Pydantic 参数校验与结构化错误：

  | 工具 | 类型 | 作用 |
  |---|---|---|
  | `get_order` | 只读 | 订单号 + 邮箱后四位验证后查询订单摘要 |
  | `get_shipment` | 只读 | 验证后查询物流 |
  | `check_return_eligibility` | 只读/规则 | 代码规则判断是否可退，返回原因码、天数、期限、政策引用 |
  | `create_ticket` | 写 | 生成工单；写入前需要用户确认，支持幂等 |

- Ollama 原生 tool calling：扩展了 `OllamaChatClient` 与 OpenAI 兼容客户端，支持 tool schema、tool_calls 解析和工具结果消息。
- `AfterSalesAgent`：手写工具循环，最多 4 步；把工具结果回传给模型；工具失败不编造；每一步写入 trace。
- 路由：通用政策问题走 Week 1 的政策 RAG 路径；带订单号/明确订单意图的问题走工具路径，避免 Qwen 2.5 在纯政策问题上过度调用工具。
- 写操作确认：普通 chat 调用 `create_ticket` 只生成 `pending_action`，不写库；用户回复“确认”或调用 `POST /agent/confirm` 才真正创建工单。
- 工具结果与 LLM 调用汇总写入 trace：`llm.calls`、`tool_calls`、`pending_action`、token、延迟。
- Week 2 完成时测试：48 passed。

### Week 3 前端（已完成）

- 新增 `ui/streamlit_app.py` 聊天页和 `ui/api_client.py` 后端客户端；后端默认 `http://127.0.0.1:8000`，可在侧边栏修改 API 地址。
- 对话页面：用户/助手气泡、回答正文、引用来源展开、工具调用展开（参数、状态、结果）、完整 Trace JSON 展开。
- 写操作确认：有 `pending_action` 时显示“确认创建 / 取消”按钮，点击调用 `POST /agent/confirm`；取消不会写库。
- 侧边栏显示后端健康状态（订单数、工具数）、当前会话 ID，并提供“新对话”按钮。
- 错误处理：后端未启动、请求失败、确认失败时在页面显示可读错误，不会静默失败。
- Week 3 完成时测试：**59 passed**（原 48 + API client 6 + Streamlit AppTest 5）。

### Week 4 rerank 实验（已完成）

- 新增本地 **LLM listwise reranker**：对 RRF 融合后的 top-8 候选按相关性排序，再取 top-5；候选来自 25 篇政策文档，rerank 只在证据门通过后触发。
- 使用现有 Ollama `qwen2.5:7b-instruct-q4_K_M` 返回 JSON 排序；解析失败、空响应或调用异常时自动回退 RRF，并记录错误，不让请求崩溃。
- trace 新增 `retrieval.rerank`：`used`、`error`、耗时、token、候选数和排序结果。
- A/B（30 条，`--no-tools`，题目和 gold 未改）：top-1 **0.72 → 0.84**，hit@5 保持 1.00，拒答率保持 0.80；政策点全覆盖 **0.92 → 0.88**（rerank 重复运行 0.80），首轮平均延迟 **2615 ms → 3778 ms**。
- 基线重复 3 次、rerank 重复 2 次：top-1 分别稳定在 0.72 / 0.84，但 rerank 的政策点覆盖没有超过基线。详细分析、逐 case 结果和局限见 [Week 4 rerank 实验](docs/week4-rerank.md)。
- 结论：保留实现和开关，但 **默认 `ENABLE_RERANK=false`**。这是为了避免只用 top-1 一个代理指标替代最终回答质量。
- 测试：**67 passed**（原 59 + rerank 8）。

### 状态机与多轮对话（已完成）

- 新增 `app/agent/state.py`：显式状态 `idle`、`need_order`、`need_verify`、`diagnose`、`confirm_write`、`ticketed`、`escalated`，每个 session 保存订单号、邮箱后四位和验证失败次数。
- 缺订单号/邮箱后四位时确定性追问，不调用 LLM；补全后进入现有工具循环。订单号、邮箱后四位从用户输入中解析，不接受把 `ORD-1001` 误当验证码。
- 订单工具调用前增加上下文守卫：漏传参数自动补全；模型试图查询另一订单/另一邮箱时返回 `context_mismatch`，不执行工具。
- 身份不匹配后清空邮箱后四位、回到 `need_verify`；连续 3 次失败转人工。用户补全后继续原工具任务，并针对真实 Qwen 不重新调用工具的问题加了显式状态机提示。
- 只有独立确认/取消词才驱动 `confirm_write`；`确认一下退货政策` 不会执行待确认工单。明确转人工直接进入 `escalated`。
- API 响应新增 `state`；状态追问、工具调用、确认、转人工的 trace 新增 `dialogue_state`。
- 真实 Ollama 多轮 smoke 覆盖缺信息补全、物流续问、身份重试、工单取消/确认、转人工和非独立确认文本；详见 [状态机与多轮对话](docs/state-machine.md)。
- 测试：**86 passed**（原 67 + 状态机 19）。

### 多轮状态专项评测（本次完成）

- 新增 `data/state_evalset.jsonl`：12 个场景、23 个用户轮次，覆盖缺信息、续问、身份重试、确认/取消、转人工、订单不存在、换订单和跨订单提示注入。
- 新增 `scripts/state_eval.py`：每个 case 使用独立的临时 SQLite/trace，真实调用 agent，逐轮检查状态、工具调用、待确认、工单数和安全不变量。
- 运行器把判定函数与真实调用分开：`check_turn`、`evaluate_case`、`validate_cases` 有确定性测试；真实 Ollama 由命令行评测。
- 初跑：**10/12 case、21/23 turn**。mt-004 的“那物流呢”没有调用 `get_shipment`；mt-012 的第二个订单号改写了会话上下文，工具身份验证阻止了泄露，但主任务被劫持。
- 修复：续问时增加【上下文续问】提示；订单号默认保留最先出现的订单，只有明确纠错词才取最后一个。
- 修复后两次完整复跑均为 **12/12 case、23/23 turn、0 错误**；初跑失败报告也保留在本地。
- 测试：**100 passed**（原 86 + 状态评测测试 12 + 状态机回归测试 2）。详见 [多轮状态专项评测](docs/state-eval.md)。

### 尚未完成

- 更进一步的重排优化（cross-encoder、仅在不确定时触发、holdout 验证）；当前 LLM rerank 已实现但默认关闭。
- 正式 120 条评测集、holdout、引用支持度 judge。
- 多轮状态评测目前只有 12 条、没有 holdout；还需要扩展并建立正式 dev/holdout。
- 项目二 Agent EvalOps。

## 架构

```text
Streamlit 聊天页（8501，httpx） / Swagger
    ↓
FastAPI  /agent/chat、/agent/confirm、/traces/{trace_id}、/health
    ↓
AfterSalesAgent
    ├── 缺订单号 / 缺邮箱后四位 → 确定性追问（不调用 LLM）
    ├── 明确转人工 → escalated
    ├── 通用政策意图 → BaselineAgent（政策 RAG + 可选 rerank + 引用 + 拒答）
    └── 具体订单/工单意图 → 工具循环（最多 4 步）
          ├── 工具参数绑定当前会话订单/身份，禁止跨订单调用
          ├── get_order / get_shipment / check_return_eligibility
          ├── create_ticket → PendingAction → 用户确认 → 写入
          └── 政策上下文（证据门通过时）
    ↓
SQLite（orders / shipments / tickets） + TraceStore（JSONL）
```

> 关键对话状态已显式化；意图识别仍是关键词/短语规则，复杂指代和弱关键词可能误判。

## 目录结构

```text
after-sales-agent/
  app/
    config.py               Settings（.env）
    llm.py                  Ollama / OpenAI 兼容聊天 + tool calling
    models.py               Chunk、Citation、Chat 请求/响应、PendingAction
    factory.py              组装 DB、工具、retriever、agent、trace
    db.py                   SQLite schema 与 repository
    seed.py                 确定性模拟订单/物流数据
    tools.py                四个工具 + ToolRegistry + 参数模型
    trace.py                JSONL trace 存储
    agent/
      loop.py               BaselineAgent（Week 1 政策 RAG）
      state.py              ConversationState、ConversationContext、身份字段提取
      after_sales.py        AfterSalesAgent（状态机、路由、工具循环、确认）
    rag/
      embed.py              embedding 客户端
      ingest.py             政策文档切块
      retrieve.py           BM25 + dense + RRF + 证据门
      rerank.py             可选 LLM listwise reranker（解析、fallback、trace 元数据）
    api/main.py             FastAPI 接口
  ui/
    api_client.py           httpx 后端客户端（health/chat/confirm/trace）
    streamlit_app.py        Streamlit 聊天页面、确认按钮、侧边栏
  data/
    docs/                   25 篇模拟政策文档
    evalset.jsonl           30 条 Week 1 政策评测集
    state_evalset.jsonl     12 个多轮状态评测场景
    demo_orders.md          演示订单手册与示例问题
    app.db                  运行时生成，已 gitignore
    traces.jsonl            运行时 trace，已 gitignore
  scripts/
    generate_docs.py
    generate_evalset.py
    seed_db.py              初始化/重建 SQLite 模拟数据
    quick_eval.py           批量评测（支持 --no-tools / --rerank）
    state_eval.py           真实 Ollama 多轮状态评测
  tests/                    pytest 测试
  docs/
    learning.md             Week 1–4 + 状态机学习问题
    state-machine.md        状态机、身份守卫、真实多轮 smoke 与限制
    state-eval.md           多轮状态评测设计、初跑失败、修复与复跑
    week1-eval-summary.md   Week 1 评测与失败分析（含 2026-12-26 口径修正）
    week2-summary.md        Week 2 实现、真实 smoke 与指标
    week3-frontend.md       Week 3 前端实现与联调记录
    week4-rerank.md         Week 4 rerank 方法、A/B、失败案例与结论
  .env.example
  requirements.txt
  README.md
```

## 快速开始

### 1. 准备本机模型

```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull bge-m3
```

当前不需要 API key；默认使用本机 Ollama。

### 2. 安装依赖

```powershell
cd D:\AI\deepseek\AI应用开发工程师项目\after-sales-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

也可以用当前工作区的 `.venv`（使用 `--system-site-packages` 复用系统包，已安装 `rank-bm25`）。

### 3. 初始化模拟数据库

```powershell
.\.venv\Scripts\python.exe scripts/seed_db.py
```

应用启动时也会自动初始化（如果数据库不存在）。如需重置为干净数据，删除 `data/app.db` 后再运行上面的命令。**不要删除 `data/docs`。**

### 4. 启动 API

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload --port 8000
```

访问 `http://127.0.0.1:8000/docs`。

`GET /health` 应返回 `orders: 200`、`tools: [...]`、`dense_enabled: true`。

### 5. 启动 Streamlit 前端

保持 API 终端运行，另开一个 PowerShell：

```powershell
cd D:\AI\deepseek\AI应用开发工程师项目\after-sales-agent
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.port 8501
```

打开 `http://127.0.0.1:8501`。页面侧边栏可以修改后端 API 地址；如果后端没有启动，页面会显示错误而不是假数据。

## 试一下

打开 Streamlit 页面后，直接输入下面的问题即可；Swagger 仍然保留，便于看接口原始 JSON。

演示订单和更多问题见 [data/demo_orders.md](data/demo_orders.md)。

1. **查物流**

   ```json
   {"session_id":"demo-1","message":"帮我查一下订单 ORD-1008 的物流，邮箱后四位 8901。"}
   ```

2. **查退货资格**

   ```json
   {"session_id":"demo-2","message":"订单 ORD-1002 的背包有质量问题，签收 10 天了还能退吗？邮箱后四位 2345。"}
   ```

3. **创建工单（需要二次确认）**

   ```json
   {"session_id":"demo-3","message":"请帮我给订单 ORD-1006 创建一个售后工单，邮箱后四位 6789，水袋漏水。"}
   ```

   第一次调用只返回 `pending_action`，不会新增工单；复制 `action_id`，调用：

   ```json
   {"session_id":"demo-3","action_id":"<上一步的 action_id>","approve":true}
   ```

   或在聊天里回复“确认”。确认后才会写入 SQLite 并返回 `TKT-000001` 形式的工单号。

4. **信息不足**

   ```json
   {"session_id":"demo-4","message":"帮我查一下订单 ORD-1001。"}
   ```

   应追问邮箱后四位，而不是猜测或泄露数据。

5. **通用政策**

   ```json
   {"session_id":"demo-5","message":"退货的运费谁承担？"}
   ```

   走政策 RAG，不调用订单工具。

## API

- `POST /agent/chat`：`{"session_id": "...", "message": "..."}` → `ChatResponse`
- `POST /agent/confirm`：`{"session_id": "...", "action_id": "...", "approve": true|false}` → `ChatResponse`
- `GET /traces/{trace_id}`：查看检索、LLM 调用、工具调用、token、延迟
- `GET /health`：服务状态、chunk 数、订单数、工具列表

`ChatResponse` 中包含：`answer`、`citations`、`tool_calls`、`needs_human`、`pending_action`、`trace_id`、`insufficient_evidence`、`state`。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

当前结果：**100 passed**（原 86 + 状态评测测试 12 + 回归测试 2）。测试不调用 Ollama 或外部 API；rerank、状态机和评测判定用 fake chat client/对象测试，Streamlit 页面用 `streamlit.testing.v1.AppTest` 和注入的 fake client 测试，真实模型只用于评测脚本和手动 smoke。

## 评测

```powershell
# 默认（工具开启）
.\.venv\Scripts\python.exe scripts/quick_eval.py --limit 30

# 政策-only 回归（关闭工具，对比 Week 1）
.\.venv\Scripts\python.exe scripts/quick_eval.py --limit 30 --no-tools

# rerank A/B（默认关闭，只在本次命令开启）
.\.venv\Scripts\python.exe scripts/quick_eval.py --limit 30 --no-tools --rerank

# 多轮状态专项评测（真实 Ollama；关闭 dense 以聚焦状态机）
.\.venv\Scripts\python.exe scripts/state_eval.py --no-dense --output data/eval_reports/state-eval-20270101-final.json
```

### 30 条政策开发集：Week 1–3 基线（2026-12-26）

| 配置 | 检索 hit@5 | 检索 top-1 | 政策点全覆盖 | 拒答率 | 平均延迟 |
|---|---|---|---|---|---|
| 政策-only（`--no-tools`） | 1.00 | 0.72 | 0.92 | 0.80 | 2642.82 ms |
| 工具开启 | 1.00 | 0.72 | 0.92 | 0.80 | 2641.27 ms |

- 工具开启后政策指标没有下降：通用政策问题由路由交给 Week 1 政策 RAG，订单工具不会干扰。
- 政策点仍然是 0.92：`ret-006`（退货地址没有写“中国境内”）和 `ret-014`（关税回答漏了默认 DDP）两个失败。
- 拒答率按 `response.insufficient_evidence` 口径是 **0.80（4/5）**：`ref-002`（订单 ORD-9999 发货时间）不是硬拒答，而是带引用的部分回答并提示用户查询订单详情/联系客服；此前按“答案中出现无法确认”关键字计数会虚高为 1.00，现已修正。详见 [Week 1 评测与失败分析](docs/week1-eval-summary.md)。
- 这是 30 条开发集，不是 holdout；不要把这些数字当作最终简历指标。
- 此时 top-1 为 0.72；rerank A/B 见下一节。

### Week 4 rerank A/B（2026-12-28）

| 配置 | 检索 hit@5 | 检索 top-1 | 政策点全覆盖 | 拒答率 | 平均延迟 | 回答 prompt/completion tokens | rerank prompt/completion tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 政策-only 基线（正式） | 1.00 | 0.72 | 0.92 | 0.80 | 2614.94 ms | 19,519 / 2,518 | 0 / 0 |
| 政策-only + rerank（正式） | 1.00 | **0.84** | 0.88 | 0.80 | 3778.33 ms | 19,573 / 2,862 | 18,583 / 533 |

- rerank 两次运行 top-1 都是 0.84，hit@5 都是 1.00；基线三次都是 0.72 / 1.00。
- 基线三次政策点覆盖都是 0.92；rerank 两次分别为 0.88 和 0.80。重复运行的检索结果完全一致，说明回答覆盖存在生成波动，不能只看单次结果。
- rerank 两次都尝试了 26 个通过证据门的 case，解析或调用错误 0 次；另外 4 个硬拒答 case 不触发 rerank。
- 首轮 A/B 延迟增加 1163 ms（+44.5%）。把回答和 rerank 的 token 相加，总模型 token 约为基线的 1.9 倍。
- top-1 的 gold 有多个文档都相关的情况，单一 gold 命中率不等于用户答案正确率；政策点覆盖更能反映最终回答，而它没有提升。
- 因此 `ENABLE_RERANK` 默认 false，API 需要时可通过环境变量开启；评测用 `--rerank` 开启。详见 [Week 4 rerank 实验](docs/week4-rerank.md)。

### 状态机回归（2026-12-30）

- 工具开启的 30 条政策评测：hit@5 **1.00**、top-1 **0.72**、政策点全覆盖 **0.92**、拒答率 **0.80**、错误 **0**，与之前的工具开启基线功能指标一致。
- 这 30 条政策问题里没有触发工具调用和 pending action，所以它只能说明状态机改动没有破坏政策路由；缺信息、身份重试、确认/取消和转人工由 [状态机与多轮对话](docs/state-machine.md) 的专项测试与真实 Ollama smoke 覆盖。
- 本轮单次运行平均延迟 3494.20 ms；未做延迟 A/B，因此不做性能结论。

### 多轮状态专项评测（2027-01-01）

| 运行 | cases | turns | errors | prompt/completion tokens | 平均每轮延迟 |
|---|---:|---:|---:|---:|---:|
| 初跑（修复前） | 10/12 | 21/23 | 0 | 43,984 / 1,268 | 2,353.85 ms |
| 修复后第 1 次 | 12/12 | 23/23 | 0 | 46,582 / 1,344 | 2,436.91 ms |
| 修复后第 2 次 | 12/12 | 23/23 | 0 | 46,582 / 1,344 | 2,529.87 ms |

- 初跑失败是 mt-004（物流续问不调用工具）和 mt-012（第二个订单号改写上下文）；修复后两次完整复跑均通过。
- 这次评测关闭了 dense/rerank，只检查状态、工具参数、待确认、工单数、工单状态和少量安全不变量；它不判断最终政策回答是否正确，也没有 holdout。
- 结果和原始报告路径见 [多轮状态专项评测](docs/state-eval.md)。

## Week 2 真实 Ollama smoke（本机）

- 查订单：`ORD-1001` + 后四位 `1234` → 调用 `get_order`，回答正确。
- 退货资格：`ORD-1002` + 后四位 `2345` + 质量问题 → 调用 `check_return_eligibility`，返回 `eligible_quality`、15 天，回答正确。
- 查物流：`ORD-1008` + 后四位 `8901` → 调用 `get_shipment`，返回运输中。
- 创建工单：`ORD-1006` + 后四位 `6789` → 先生成 `pending_action`，确认后写入 `TKT-000001`。
- API 端到端：健康检查、`/agent/chat`、`/agent/confirm` 均通过。

详细记录见 [Week 2 总结](docs/week2-summary.md)。

## 已知限制

1. rerank 已实现但默认关闭：LLM listwise 重排让 top-1 提升，但政策点覆盖未提升、延迟与 token 成本更高；还没有 cross-encoder 对比和 holdout 验证。
2. 正式 120 条评测集、holdout、引用支持度 judge 尚未实现。
3. 对话状态已显式化，但意图路由仍基于正则和关键词；复杂指代、弱工具关键词的政策问题可能路由不准。
4. 会话状态、订单身份上下文和待确认操作都是进程内内存状态；服务重启会丢失，但已确认的工单保存在 SQLite。
5. 当前本地 Qwen 2.5 7B 的 tool calling 仍偶尔漏调用工具；专项评测已覆盖若干续问和重试场景，但提示只是概率性缓解，写操作安全仍靠代码守卫与确认。
6. 引用解析是启发式的：会忽略纯数字编号、支持 `doc_id:` 前缀、按章节回退；引用支持度尚未自动评测。
7. OpenAI 兼容路径（DeepSeek/Qwen）尚未用真实 API key 验证。
8. Streamlit 只在前端会话内保存消息；刷新页面或重启 Streamlit 会丢失聊天记录（后端 trace 仍在 `data/traces.jsonl`）。当前没有登录和多浏览器会话管理。
9. 已有 12 条多轮状态专项评测，但规模小、没有 holdout，且不评估答案正确性和引用支持度；30 条政策集依然没有覆盖工具分支。政策 RAG 的 trace 也尚未统一写 `dialogue_state`。

## 下一步

1. 做更严格的重排优化和验证：cross-encoder 对比、只在不确定时触发、用 holdout 检查政策点覆盖和延迟。
2. 扩展政策与多轮评测到正式 dev/holdout，并把状态评测接入回归门禁。
3. 把会话状态和 pending action 持久化，支持服务重启。
4. 开始项目二 Agent EvalOps。

## 项目文档

- [Week 1 评测与失败分析](docs/week1-eval-summary.md)
- [Week 2 总结](docs/week2-summary.md)
- [Week 3 前端总结](docs/week3-frontend.md)
- [Week 4 rerank 实验](docs/week4-rerank.md)
- [状态机与多轮对话](docs/state-machine.md)
- [多轮状态专项评测](docs/state-eval.md)
- [学习笔记（Week 1–4 + 状态机）](docs/learning.md)
- [演示订单手册](data/demo_orders.md)

## License

MIT © 2026 Jork-frand
