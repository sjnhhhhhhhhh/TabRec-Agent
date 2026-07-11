# TabRec Agent

Excel RAG + 表格计算 Agent 的项目骨架。

当前版本只实现 B 同学负责的「主 Agent 编排与接口雏形」：Pydantic 数据契约、LangGraph 主流程、节点边界、mock 数据和 smoke test。真实的 Excel 离线索引、向量召回、ReAct 计算子 Agent 都只留接口和 TODO，方便三个人并行填充。

## 快速开始

```bash
cd /Users/sjn/Intern/groupWork/TabRec-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
pytest
```

## 三人分工

| 人 | 负责方向 | 主要文件 |
|---|---|---|
| A | RAG 离线索引和在线召回 | `tabrec_agent/nodes/retrieve_tables.py` |
| B | MainAgent 主编排和数据契约 | `tabrec_agent/main_agent.py`, `tabrec_agent/schemas.py`, `tabrec_agent/state.py`, `tabrec_agent/graph.py` |
| C | ReAct 计算子 Agent | `tabrec_agent/nodes/call_compute_agent.py` |

辅助节点：

| 文件 | 说明 |
|---|---|
| `tabrec_agent/nodes/build_rag_context.py` | 把召回到的 TableCard 组织成小模型上下文 |
| `tabrec_agent/nodes/verify.py` | 校验计算结果，决定是否重试 |
| `tabrec_agent/nodes/synthesize.py` | 生成最终答案 |

## 当前 MainAgent 主流程

```text
用户问题
-> prepare_run
-> mark_retrieval_attempt
-> retrieve_tables
-> build_rag_context
-> mark_compute_attempt
-> call_compute_agent
-> verify
-> synthesize
-> final_answer
```

有两个条件路由：

```text
retrieve_tables 没有召回结果 -> synthesize 返回 no hit
verify 不通过 -> 根据 retry_target 回到 retrieve_tables 或 call_compute_agent
```

这里的 MainAgent 是外层 workflow agent：它负责状态流转、条件路由、重试次数和最终输出边界。C 的 ReAct 计算子 Agent 只在 `call_compute_agent` 节点内部工作。

## 关键数据模型

| 模型 | 说明 |
|---|---|
| `InputPayload` | 用户问题、TopK、索引名 |
| `MainAgentConfig` | 主 Agent 配置，包括最大重试次数和计算子 Agent 最大步数 |
| `TableIR` | 完整结构化表格，供计算使用 |
| `TableCard` | 表格摘要、字段、样例行，供 embedding 和小模型上下文使用 |
| `RetrievalHit` | 召回结果 |
| `RAGContext` | 给 ReAct 计算子 Agent 的精简上下文 |
| `ComputeAgentRequest` | 主流程传给计算子 Agent 的请求 |
| `QuerySpec` | 计算子 Agent 理解出的结构化查询意图 |
| `ComputeResult` | 计算子 Agent 的结构化输出 |
| `VerificationResult` | 校验结果和重试目标 |
| `FinalAnswer` | 最终输出 |

## 接口约定

- 每个节点函数接收 `AgentState`，返回要更新的字段字典。
- A 接入真实 RAG 时，至少要返回 `retrieval_hits`、`retrieved_table_cards`、`retrieved_tables`。
- C 接入 ReAct 子 Agent 时，至少要返回 `query_spec`、`compute_result`。
- B 维护 `schemas.py`、`state.py`、`graph.py`，schema 变更前先同步 A/C。
- `retry_count` 和 `route_history` 由 B 的 orchestration 节点维护，A/C 不需要修改。
- 当前所有节点都是 mock 实现，只用于跑通项目骨架。
