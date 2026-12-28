# Week 4 rerank 实验：LLM listwise 重排

- 日期：2026-12-28
- 范围：在已有 BM25 + dense + RRF 检索上增加可选的 LLM listwise rerank，并做 A/B
- 模型：Ollama `qwen2.5:7b-instruct-q4_K_M`（同时用于 rerank 和回答）
- Embedding：Ollama `bge-m3`
- 数据：`data/evalset.jsonl` 的 30 条政策开发集（25 条可回答、5 条应拒答），未修改题目或 gold
- 测试：**67 passed**（新增 rerank 8 个测试）
- 结论：**实现完成，但默认关闭（`ENABLE_RERANK=false`）**

## 为什么做 rerank

Week 1–3 的基线是：

- hit@5 = 1.00，正确答案基本都在 top-5 里；
- top-1 = 0.72，第一位经常不是 gold 文档；
- 用户最终看到的是回答和引用，所以只改排序不一定改善回答。

本实验只改变“RRF 候选的排序”，不改文档、不改 gold、不改回答 prompt，观察 top-1、政策点覆盖、拒答率、延迟和 token 成本如何变化。

## 方法

流程：

```text
BM25 top-20 + dense top-20
        ↓ RRF 融合
RRF 候选列表
        ↓ 证据门通过后，取前 8 个候选
LLM listwise rerank（Qwen 2.5 7B）
        ↓ 按返回顺序取前 5 个
回答模型（同一个 Qwen 2.5 7B）生成回答
```

实现要点：

- `app/rag/rerank.py` 的 `LLMReranker` 把每个候选组织为“文档标题 + 章节 + 正文前 320 字符”，带编号交给模型，要求返回类似 `{"ranking": [3, 1, 2]}` 的 JSON。
- `temperature=0.0`、`max_tokens=160`。只依赖已有 chat client，不增加 torch / sentence-transformers 等依赖。
- 返回的编号会校验 `1..N`、去重；缺失的候选按原顺序补齐。解析失败、空响应、调用异常都不会让请求失败，而是退回 RRF 顺序，并记录 `used=false` 和 `error`。
- 只在证据门通过且候选数大于 1 时触发；证据不足直接拒答的 case 不调用 rerank。
- trace 的 `retrieval.rerank` 记录 `used`、`error`、`latency_ms`、`prompt_tokens`、`completion_tokens`、`candidate_count`、`order`。
- 通过 `ENABLE_RERANK=true` 或评测参数 `--rerank` 开启；`Settings.enable_rerank` 和 `.env.example` 默认都是 false。

> 这是 **LLM listwise reranker**，不是 cross-encoder。它输出的是候选顺序，不是校准过的相关性分数；排序和回答还共用同一个模型。

## A/B 设置

- 同一组 30 条问题、同一批文档、同一个 gold、同一个回答模型。
- 统一 `--no-tools`，只比较“基线 RRF”和“RRF + rerank”。
- 基线跑了 1 次正式 A/B + 2 次重复；rerank 跑了 1 次正式 A/B + 1 次重复。
- `data/eval_reports/` 已被 `.gitignore`，以下报告是本地运行产物：
  - `week4-baseline-30.json`、`week4-baseline-30-repeat1.json`、`week4-baseline-30-repeat2.json`
  - `week4-rerank-30.json`、`week4-rerank-30-repeat.json`

## 结果

### 检索和回答指标

| 配置 | 运行 | hit@5 | top-1 | 政策点全覆盖 | 拒答率 | 平均端到端延迟 |
|---|---|---:|---:|---:|---:|---:|
| 政策-only 基线 | 正式 | 1.00 | 0.72 | 0.92 | 0.80 | 2614.94 ms |
| 政策-only 基线 | 重复 1 | 1.00 | 0.72 | 0.92 | 0.80 | 2485.64 ms |
| 政策-only 基线 | 重复 2 | 1.00 | 0.72 | 0.92 | 0.80 | 2427.10 ms |
| 政策-only + rerank | 正式 | 1.00 | **0.84** | 0.88 | 0.80 | 3778.33 ms |
| 政策-only + rerank | 重复 | 1.00 | **0.84** | 0.80 | 0.80 | 3136.64 ms |

观察：

- top-1 从 18/25 提升到 21/25（0.72 → 0.84），两次 rerank 运行一致；hit@5 保持 1.00。
- 拒答率保持 0.80（4/5）。
- top-1 的提升并没有稳定转化为最终回答覆盖：政策点全覆盖在基线三次都是 0.92，而 rerank 两次是 0.88 和 0.80。
- 平均延迟在正式 A/B 中增加 1163.39 ms（约 +44.5%）；全部基线和 rerank 运行的延迟范围分别是 2427–2615 ms 和 3137–3778 ms。

### token 成本

| 配置 | 回答 prompt tokens | 回答 completion tokens | rerank prompt tokens | rerank completion tokens |
|---|---:|---:|---:|---:|
| 基线正式 | 19,519 | 2,518 | 0 | 0 |
| rerank 正式 | 19,573 | 2,862 | 18,583 | 533 |
| rerank 重复 | 19,573 | 2,716 | 18,583 | 533 |

`total_prompt_tokens` / `total_completion_tokens` 仍只统计回答模型；rerank 的 token 单独统计，避免重复计算。把两部分相加看，正式 A/B 的总模型 token 从 22,037 增加到 41,551（约 1.9 倍）。rerank 两次都尝试了 26 个通过证据门的 case，错误 0 次；4 个硬拒答 case 没有触发 rerank。

## 逐 case 观察

### top-1 变化

提升（4 条）：

- `ret-002`“商品有质量问题，签收 12 天了还能退吗？”：`custom-orders` → `return-policy`
- `ret-004`“退款多久到账？”：`payment-and-refund-methods` → `refund-policy`
- `ret-018`“电池保修多久？”：`warranty-policy` → `battery-warranty`
- `ret-020`“定制商品能退吗？”：`order-cancellation` → `custom-orders`

下降（1 条）：

- `ret-007`“没有 RMA 可以直接寄回吗？”：`return-address-and-rma` → `return-policy`

但这 7 个原始 top-1 未命中的 gold 本身存在多文档都相关的情况。例如：

- “退款多久到账？”同时命中 `payment-and-refund-methods#退款到账时间` 和 `refund-policy#退款时间`；
- “没有 RMA 可以直接寄回吗？”同时涉及 `return-address-and-rma` 和 `return-policy#退货流程`；
- “退换货需要满足什么条件？”同时涉及 `return-policy` 和 `care-and-returns`。

所以这里的 top-1 实质是“与单一 gold 文档的一致率”，不能直接等同于“用户拿到了更好的答案”。这也是为什么不能只凭 top-1 提升就把 rerank 默认打开。

### 政策点覆盖回退

- 基线三次都是 0.92：`ret-006` 漏“中国”、`ret-014` 漏 `DDP`。
- rerank 正式：0.88，缺失为 `ret-006` 的“中国”、`ret-007` 的“拒收”、`ret-015` 的“发货前”；`ret-014` 反而补上了 DDP。
- rerank 重复：0.80，在上面的基础上又多出 `ret-012` 的“30”和 `ret-020` 的“质量”。

两次 rerank 的检索结果和 top-1 完全一致，但回答覆盖不同（0.88 vs 0.80），说明**最终回答有明显生成波动**，不能把单次覆盖率变化全部归因于检索。基线三次覆盖一致（0.92）而 rerank 两次更低，只能说明 rerank 的上下文顺序可能让回答更不稳定，样本太小，尚不足以做统计显著性结论。

两个能解释的回退：

- `ret-007`：RRF 的 top-1 是 `return-address-and-rma#没有 RMA 的后果`，回答里出现了“拒收”；rerank 把 `return-policy#退货流程` 放第一后，回答改写了，漏掉“拒收”。
- `ret-015`“下单后还能取消吗？”：基线回答覆盖了“发货前”；rerank 把“定制订单”相关章节排到前面，两次回答都只侧重定制场景，漏掉“发货前”。同一份 top-5 中其实仍有“发货前取消”。

## 结论与决策

**保持 `ENABLE_RERANK=false`，但保留可选实现、A/B 脚本和实验记录。**

理由：

1. top-1 有明确提升，且两次 rerank 运行都稳定在 0.84；
2. 但最终回答的政策点覆盖没有提升，反而在两次运行中都低于基线；
3. 延迟和 token 成本明显上升，按正式 A/B 计算总模型 token 约为原来的 1.9 倍；
4. 当前 30 条开发集规模小、top-1 gold 有歧义，也没有 holdout，还不足以证明它在真实流量上值得默认开启。

如果以后继续做，应该先定义更好的目标指标（端到端任务成功率、必需政策点覆盖、引用支持度），并尝试：

- cross-encoder rerank（如 bge-reranker 系列）与 LLM rerank 对比；
- 只在 top-1 不确定或分数差距小的 query 上触发 rerank；
- 为回答模型保留必要的 RRF 候选或显式要求覆盖政策条件，避免重排后只盯住一个章节；
- 扩大到 120 条并建立 holdout，再决定是否默认开启。

## 当前限制

1. 只测了政策-only（`--no-tools`）的 30 条开发集；没有测工具路径下的 rerank，也没有 holdout。
2. 只有 3 次基线、2 次 rerank 运行，没有置信区间；LLM 回答本身有随机性。
3. top-1 是单 gold 命中率，多个文档都可能正确答案；政策点检查仍是子串匹配。
4. LLM listwise rerank 需要额外 ~714 prompt tokens/次（26 次共 18,583），延迟约 0.7–1.0 秒；不是生产级的低延迟方案。
5. 候选正文截断到 320 字符，可能丢掉关键条件；模型可能受候选顺序或措辞影响。
6. 这是本地 Ollama 量化模型上的结果，不代表其他模型或线上延迟。

## 面试时可以怎么讲

> 我给政策 RAG 加了可选的 LLM listwise rerank，并在同一套 30 条开发集上做 A/B。top-1 从 0.72 提升到 0.84，hit@5 保持 1.00；但 rerank 后最终回答的政策点覆盖从基线稳定的 0.92 降到 0.88/0.80，延迟增加约 44%，token 总量约翻倍。进一步检查发现，top-1 的 gold 存在多文档都相关的情况，单一 top-1 不能代表用户答案更好。因此我保留实现和实验记录，但把默认开关关掉，并用 trace 保存 rerank 元数据，后续再用 cross-encoder 和 holdout 做更严格的比较。

## 相关文件

- 实现：`app/rag/rerank.py`、`app/rag/retrieve.py`、`app/factory.py`、`app/config.py`
- trace：`app/agent/after_sales.py`、`app/agent/loop.py`
- 评测：`scripts/quick_eval.py`（`--rerank`）
- 测试：`tests/test_rerank.py`
