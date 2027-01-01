# AGENTS.md

## 项目

山野装备跨境电商售后 Agent。当前已完成：Week 1 政策 RAG、Week 2 订单工具 / function calling / 写操作确认、Week 3 Streamlit 聊天页面、Week 4 可选 LLM listwise rerank 实验（默认关闭）、显式会话状态机与多轮身份验证、12 条多轮状态专项评测 v1。后续继续扩展 dev/holdout 评测、持久化状态和项目二评测平台。

## 技术约束

- Python 3.12；FastAPI、Pydantic v2、httpx、rank-bm25、numpy、pytest。
- 暂不使用 LangChain/LangGraph、Qdrant、Redis、PostgreSQL、微服务。
- 中文分词使用 `app/rag/retrieve.py` 内置的 unigram+bigram 实现，不引入 jieba。
- 默认本机 Ollama：`qwen2.5:7b-instruct-q4_K_M`（对话）+ `bge-m3`（embedding）。
- 代码同时支持 OpenAI 兼容的 chat 与 embedding 接口；密钥只放 `.env`，不提交。
- 测试禁止调用 Ollama 或真实 API；使用 fake client / fake embedder。
- rerank 使用现有 chat client，不引入 torch/cross-encoder；默认 `ENABLE_RERANK=false`，仅作为实验开关。
- 会话状态在 `app/agent/state.py` 与 `AfterSalesAgent` 中显式维护；不要用 LangGraph，也不要用“最近历史出现过订单号”代替意图/状态判断。

## 命令

```powershell
# 全部测试（必须在声称完成前运行）
.\.venv\Scripts\python.exe -m pytest -v

# 启动 API
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload --port 8000

# 启动 Streamlit 前端（后端需同时运行）
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.port 8501

# 重建模拟订单/物流/工单数据库
.\.venv\Scripts\python.exe scripts/seed_db.py

# 30 条评测（默认 Ollama）
.\.venv\Scripts\python.exe scripts/quick_eval.py --limit 30

# 政策-only 回归
.\.venv\Scripts\python.exe scripts/quick_eval.py --no-tools --limit 30

# 政策-only + rerank A/B
.\.venv\Scripts\python.exe scripts/quick_eval.py --no-tools --limit 30 --rerank

# 多轮状态专项评测（真实 Ollama，独立临时 DB）
.\.venv\Scripts\python.exe scripts/state_eval.py --no-dense
```

## 开发规则

- 每次只改一个模块，先写接口和测试，再写实现。
- 检索逻辑、工具循环、评测指标必须能逐行解释；UI/样板代码可以更多借助 AI。
- 新功能必须有测试；测试不依赖网络。完成后跑全量 pytest 才能说完成。
- 所有检索/回答请求都要写 trace（检索命中、分数、LLM 错误、token、延迟）。
- rerank 只在证据门通过后触发；rerank 的解析失败、空输出或调用异常必须退回 RRF 顺序并记录 `used=false`/`error`，不能让整个请求失败。
- rerank token 和延迟单独写入 `retrieval.rerank`；不要把它们混入回答模型的 token，避免重复统计。评测结论要看最终政策点覆盖，不能只看 top-1。
- 评测答案覆盖时先去掉 `[doc_id#章节]` 引用标记，避免引用文本中的词误算为已覆盖。
- `create_ticket` 是写操作：普通 chat 中只能生成 `pending_action`，必须由用户确认或 `/agent/confirm` 才能写库。
- 缺订单号或邮箱后四位时，状态机应确定性追问，不调用 LLM/工具；订单/邮箱参数必须与会话上下文绑定，模型传错 `order_id`/`email_last4` 时不得执行工具。
- 待确认状态下只接受独立的确认/取消词；类似“确认一下退货政策”的非独立消息不能执行写操作，必须清除 pending 后重新路由。
- 身份验证失败要回到 `need_verify` 并限制重试次数；真实模型在重试时可能不愿调用工具，相关提示和回归测试不能删。
- 同一句多个订单号时默认保留最先出现的订单，只有明确纠错词才取最后一个；不要把“取最后一个”当作默认规则，否则提示注入可改写当前订单上下文。
- 上下文续问（如“那物流呢”）必须有明确工具调用提示和回归测试；提示只是提高模型遵从概率，不能替代工具参数守卫和身份验证。
- 通用政策问题不要走订单工具；订单/物流/工单意图才走工具循环。不要把 `订单` 这种宽泛词单独当作强工具意图。
- 订单工具必须验证订单号 + 邮箱后四位；不得在 trace/响应中泄露完整邮箱或其他订单信息。
- 工具返回 error 时不能编造结果；写库失败不能回复“已创建”。
- 不执行真实退款/支付，不接入真实用户数据。
- 不在日志、trace、README 中写入 API key 或真实密钥。
- 不盲目增加“大功能”；范围以设计文档和当前周计划为准。
- Git 已可用；提交前检查 staged 文件，确保没有 `.env`、`.venv`、`data/app.db`、`data/traces.jsonl` 或 `data/eval_reports/`。不要声称 push 成功，除非实际 push 成功。
- 测试必须使用 `tmp_path` 中的 SQLite，不要写入真实的 `data/app.db`；不要用真实 Ollama 做 pytest。
- 前端 `ui/` 只通过 `ui/api_client.py` 调后端；不要在页面里直接写数据库。UI 测试用 `streamlit.testing.v1.AppTest` + 注入 fake `_api_client`，禁止用真实 Ollama。
- 待确认操作的确认/取消按钮只能调 `/agent/confirm`；不得在 UI 里直接调用 `create_ticket` 工具。
- rerank 的 prompt、解析和 fallback 用 fake chat client 离线测试；不要在 pytest 里调用真实 Ollama。
- 状态机的测试要同时覆盖“不会调用 LLM/工具的确定性追问”、上下文参数守卫、确认/取消、验证失败重试和转人工；真实 smoke 用来发现 fake LLM 掩盖的模型行为问题。
- 多轮状态评测每个 case 必须使用独立临时 SQLite/trace，不得碰 `data/app.db`；不要为了让真实评测通过而改期望状态或删掉安全不变量。若失败，先分类为 runner、状态机、期望值还是模型波动。
