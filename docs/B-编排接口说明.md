# B：主流程编排与接口说明

B 的任务是产出主 Agent 基座，维护整条链路的接口、状态、路由和重试约束。

## B主要实现的文件

| 文件 | 作用 |
|---|---|
| `tabrec_agent/main_agent.py` | MainAgent 对外入口，负责启动主图 |
| `tabrec_agent/schemas.py` | 定义所有模块交接的数据模型 |
| `tabrec_agent/state.py` | 定义 LangGraph 中流动的全局状态 |
| `tabrec_agent/graph.py` | 定义主流程 DAG 和条件路由 |
| `tabrec_agent/nodes/orchestration.py` | 初始化、记录路由历史、记录尝试次数 |
| `tabrec_agent/nodes/build_rag_context.py` | 把召回结果整理成给小模型看的上下文 |
| `tabrec_agent/nodes/verify.py` | 做结果校验，决定是否重试 |
| `tabrec_agent/nodes/synthesize.py` | 把结果组织成最终输出 |

## 主流程

```text
START
-> prepare_run
-> mark_retrieval_attempt
-> retrieve_tables
-> build_rag_context
-> mark_compute_attempt
-> call_compute_agent
-> verify
-> synthesize
-> END
```

条件路由：

```text
retrieve_tables 无结果 -> synthesize
verify 不通过 -> retrieve_tables 或 call_compute_agent
verify 通过 -> synthesize
```

这个主流程就是 MainAgent 的外层 loop。它是显式控制流：哪些节点能被调用、失败后回到哪里、最多重试几次，都由 B 在 `graph.py` 里控制。

## A 同学需要接入的接口

A 负责 RAG 离线索引和在线召回，最终要替换：

```text
tabrec_agent/nodes/retrieve_tables.py
```

A 的节点至少要返回：

```python
{
    "retrieval_hits": list[RetrievalHit],
    "retrieved_table_cards": list[TableCard],
    "retrieved_tables": list[TableIR],
}
```

A 不需要维护：

```python
retry_count
route_history
```

这些由 B 的主 Agent 负责。

字段含义：

- `retrieval_hits`：召回结果和分数。
- `retrieved_table_cards`：给小模型看的表格摘要。
- `retrieved_tables`：给计算 Agent 用的完整结构化表格。

## C 同学需要接入的接口

C 负责 ReAct 计算子 Agent，最终要替换：

```text
tabrec_agent/nodes/call_compute_agent.py
```

C 的节点至少要返回：

```python
{
    "query_spec": QuerySpec,
    "compute_result": ComputeResult,
}
```

计算子 Agent 的输入已经由 B 组织成：

```python
ComputeAgentRequest(
    user_query=...,
    rag_context=...,
    tables=...,
    max_steps=6,
)
```

C 不需要决定外层是否重试。它只需要把成功/失败写进 `ComputeResult.success` 和 `ComputeResult.error`，B 的 `verify` 和 `graph.py` 会决定下一步。

## B 要守住的约束

- schema 变更前先同步 A/C。
- `TableCard` 是给召回和小模型看的，不负责精确计算。
- `TableIR` 是给计算节点用的完整结构化数据。
- `ComputeResult` 必须有 `success`，成功时尽量带 `cited_cells`。
- `verify` 不直接改计算结果，只负责判断是否可信和是否重试。
- 主图里必须有最大重试次数，避免死循环。
- A/C 节点不要直接改 `retry_count` 和 `route_history`。
- `MainAgentConfig.max_retries` 控制每类失败最多额外重试几次。

## 下一步 TODO

- 和 A 确认 `TableCard.embedding_text` 的格式。
- 和 A 确认 `TableIR.rows` 是否够用，还是需要保留 DataFrame 文件路径。
- 和 C 确认 ReAct 子 Agent 需要哪些工具：看 schema、预览行、执行 pandas、取引用单元格。
- 把 `build_rag_context` 的上下文格式调到 C 用起来最顺手。
- 把 `verify` 从 mock 校验升级为真实规则校验。
