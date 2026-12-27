# 山野装备跨境售后 Agent

一个面向跨境电商售后场景的 RAG / Agent 项目。当前进度是 **Week 3 前端**：在 Week 1 政策 RAG、Week 2 订单工具 / Function Calling 的基础上，接入 Streamlit 聊天页面：引用、工具调用 trace、完整 Trace 和写操作确认按钮。

> 数据均为模拟（虚构品牌“山野装备”、虚构订单与政策文档），仅用于学习与作品集演示。

## 当前进度

### Week 1（已完成）

- 25 篇售后政策 Markdown 文档，按章节切块，共 101 个 chunk，保留 `doc_id`、标题、章节、生效日期、来源。
- BM25 + dense（Ollama `bge-m3`）+ RRF 混合检索；dense 不可用时自动降级为 BM25。
- 检索证据门：dense 相似度阈值 0.55 + BM25 词面覆盖率；证据不足时拒答并转人工。
- FastAPI：`/health`、`/agent/chat`、`/traces/{trace_id}`；回答带引用、拒答、会话历史、JSONL trace。
- 30 条开发集 + `scripts/quick_eval.py`；测试使用 fake LLM / fake embedder，不依赖 Ollama。

### Week 2（本次完成）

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

### Week 3 前端（本次完成）

- 新增 `ui/streamlit_app.py` 聊天页和 `ui/api_client.py` 后端客户端；后端默认 `http://127.0.0.1:8000`，可在侧边栏修改 API 地址。
- 对话页面：用户/助手气泡、回答正文、引用来源展开、工具调用展开（参数、状态、结果）、完整 Trace JSON 展开。
- 写操作确认：有 `pending_action` 时显示“确认创建 / 取消”按钮，点击调用 `POST /agent/confirm`；取消不会写库。
- 侧边栏显示后端健康状态（订单数、工具数）、当前会话 ID，并提供“新对话”按钮。
- 错误处理：后端未启动、请求失败、确认失败时在页面显示可读错误，不会静默失败。
- 测试：**59 passed**（原 48 + API client 6 + Streamlit AppTest 5）。

### 尚未完成

- rerank（top-1 仍为 0.72）。
- 完整状态机（缺订单号/缺邮箱后四位/身份验证失败等状态目前主要依赖 prompt 与工具校验）。
- 正式 120 条评测集、holdout、引用支持度 judge。
- 项目二 Agent EvalOps。

## 架构

```text
Streamlit 聊天页（8501，httpx） / Swagger
    ↓
FastAPI  /agent/chat、/agent/confirm、/traces/{trace_id}、/health
    ↓
AfterSalesAgent
    ├── 通用政策意图 → BaselineAgent（政策 RAG + 引用 + 拒答）
    └── 具体订单/工单意图 → 工具循环（最多 4 步）
          ├── get_order / get_shipment / check_return_eligibility
          ├── create_ticket → PendingAction → 用户确认 → 写入
          └── 政策上下文（证据门通过时）
    ↓
SQLite（orders / shipments / tickets） + TraceStore（JSONL）
```

> 路由目前是按订单号和关键词的规则；它是工程保护，不是完整状态机。下一步继续完善。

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
      after_sales.py        AfterSalesAgent（路由、工具循环、确认）
    rag/
      embed.py              embedding 客户端
      ingest.py             政策文档切块
      retrieve.py           BM25 + dense + RRF + 证据门
    api/main.py             FastAPI 接口
  ui/
    api_client.py           httpx 后端客户端（health/chat/confirm/trace）
    streamlit_app.py        Streamlit 聊天页面、确认按钮、侧边栏
  data/
    docs/                   25 篇模拟政策文档
    evalset.jsonl           30 条 Week 1 政策评测集
    demo_orders.md          演示订单手册与示例问题
    app.db                  运行时生成，已 gitignore
    traces.jsonl            运行时 trace，已 gitignore
  scripts/
    generate_docs.py
    generate_evalset.py
    seed_db.py              初始化/重建 SQLite 模拟数据
    quick_eval.py           批量评测（支持 --no-tools）
  tests/                    pytest 测试
  docs/
    learning.md             Week 1–3 学习问题
    week1-eval-summary.md   Week 1 评测与失败分析（含 2026-12-26 口径修正）
    week2-summary.md        Week 2 实现、真实 smoke 与指标
    week3-frontend.md       Week 3 前端实现与联调记录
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

`ChatResponse` 中包含：`answer`、`citations`、`tool_calls`、`needs_human`、`pending_action`、`trace_id`、`insufficient_evidence`。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

当前结果：**59 passed**。测试不调用 Ollama 或外部 API；Streamlit 页面用 `streamlit.testing.v1.AppTest` 和注入的 fake client 测试，真实后端只用于手动 smoke。

## 评测

```powershell
# 默认（工具开启）
.\.venv\Scripts\python.exe scripts/quick_eval.py --limit 30

# 政策-only 回归（关闭工具，对比 Week 1）
.\.venv\Scripts\python.exe scripts/quick_eval.py --limit 30 --no-tools
```

### 30 条政策开发集（2026-12-26 当前口径）

| 配置 | 检索 hit@5 | 检索 top-1 | 政策点全覆盖 | 拒答率 | 平均延迟 |
|---|---|---|---|---|---|
| 政策-only（`--no-tools`） | 1.00 | 0.72 | 0.92 | 0.80 | 2642.82 ms |
| 工具开启 | 1.00 | 0.72 | 0.92 | 0.80 | 2641.27 ms |

- 工具开启后政策指标没有下降：通用政策问题由路由交给 Week 1 政策 RAG，订单工具不会干扰。
- 政策点仍然是 0.92：`ret-006`（退货地址没有写“中国境内”）和 `ret-014`（关税回答漏了默认 DDP）两个失败。
- 拒答率按 `response.insufficient_evidence` 口径是 **0.80（4/5）**：`ref-002`（订单 ORD-9999 发货时间）不是硬拒答，而是带引用的部分回答并提示用户查询订单详情/联系客服；此前按“答案中出现无法确认”关键字计数会虚高为 1.00，现已修正。详见 [Week 1 评测与失败分析](docs/week1-eval-summary.md)。
- 这是 30 条开发集，不是 holdout；不要把这些数字当作最终简历指标。
- top-1 仍为 0.72，rerank 是下一步最直接的优化。

## Week 2 真实 Ollama smoke（本机）

- 查订单：`ORD-1001` + 后四位 `1234` → 调用 `get_order`，回答正确。
- 退货资格：`ORD-1002` + 后四位 `2345` + 质量问题 → 调用 `check_return_eligibility`，返回 `eligible_quality`、15 天，回答正确。
- 查物流：`ORD-1008` + 后四位 `8901` → 调用 `get_shipment`，返回运输中。
- 创建工单：`ORD-1006` + 后四位 `6789` → 先生成 `pending_action`，确认后写入 `TKT-000001`。
- API 端到端：健康检查、`/agent/chat`、`/agent/confirm` 均通过。

详细记录见 [Week 2 总结](docs/week2-summary.md)。

## 已知限制

1. rerank、正式 120 条评测、holdout 尚未实现。
2. 路由基于正则和关键词；意图表达较绕时可能路由不准。完整状态机仍未实现。
3. 待确认操作是进程内内存状态；服务重启会丢失，但已确认的工单保存在 SQLite。
4. 当前本地 Qwen 2.5 7B 的 tool calling 偶尔会漏调用工具；重要写操作已增加确认与路由提示，但还需要更系统的评测。
5. 引用解析是启发式的：会忽略纯数字编号、支持 `doc_id:` 前缀、按章节回退；引用支持度尚未自动评测。
6. OpenAI 兼容路径（DeepSeek/Qwen）尚未用真实 API key 验证。
7. Streamlit 只在前端会话内保存消息；刷新页面或重启 Streamlit 会丢失聊天记录（后端 trace 仍在 `data/traces.jsonl`）。当前没有登录和多浏览器会话管理。

## 下一步

1. 补 rerank 与 top-1 指标对比。
2. 完整状态机：缺订单号、缺邮箱后四位、身份验证失败、确认、取消、转人工。
3. 把 30 条评测扩展到 120 条并建立 holdout。
4. 开始项目二 Agent EvalOps。

## 项目文档

- [Week 1 评测与失败分析](docs/week1-eval-summary.md)
- [Week 2 总结](docs/week2-summary.md)
- [Week 3 前端总结](docs/week3-frontend.md)
- [学习笔记（Week 1–3）](docs/learning.md)
- [演示订单手册](data/demo_orders.md)

## License

MIT © 2026 Jork-frand
