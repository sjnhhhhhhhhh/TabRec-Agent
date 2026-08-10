# Pro 分层 Plan 与阶段 ReAct 实现记录

## 目标

把 Pro 从“一次 ReAct 从头跑到尾”调整为两层控制：

- 外层计划维护不可变的用户目标、阶段目标、依赖、成功标准和已完成产物。
- 每个阶段内部使用 stock LangChain ReAct，自主选择检查、Pandas、派生字段、Explorer、图表等工具。
- 新观察只允许补充或修复当前未完成阶段，已完成阶段及其事实和产物不被全盘重写。

本次只修改 `react_engine=langchain` 的 Pro 链路，没有改动 legacy/Fast 的 QuerySpec 链路。

## 当前链路

```mermaid
flowchart TD
    A["RAG 与唯一数据源选择"] --> B["create_pro_task_plan\n生成粗粒度持久计划"]
    B --> C["选择首个依赖已满足的阶段"]
    C --> D["run_pro_plan_stage\n阶段内部 LangChain ReAct"]
    D --> E["结构化 PlanStageReport"]
    E --> F{"阶段结果"}
    F -->|completed 且仍有后续阶段| C
    F -->|blocked| G["revise_pro_task_plan\n只插入一个局部修复阶段"]
    G --> C
    F -->|全部 completed| H["验证与 Answer Agent"]
    H --> I{"输出审查"}
    I -->|通过| J["最终答案、图表与原始证据"]
    I -->|未通过| K["追加 review_repair 阶段"]
    K --> C
```

## 状态协议

外层使用现有 `IterativeTaskPlan`，并新增 `PlanStageReport`：

- `TaskPlanStep.description`：阶段要达成的业务结果，不是工具调用序列。
- `TaskPlanStep.success_criteria`：阶段结束时必须能观察到的验收条件。
- `facts`：已由工具结果确认的事实，追加写入。
- `artifacts`：阶段产生的结果、图表或证据描述，追加写入。
- `PlanStageReport.status`：内部 ReAct 只能报告 `completed` 或 `blocked`。
- `react_messages`：保留阶段间对话与工具观察。
- `react_session_snapshot`：保留派生表、最新 Pandas 结果和证据行。

外层 Planner 不指定具体工具，也不生成 QuerySpec。它只回答“要分成哪些可验收阶段”。具体怎么做由当前阶段的 ReAct 决定。

## 局部修订规则

当阶段受阻时：

1. 已完成阶段保持 `completed`，其事实与产物不修改。
2. 外层 Planner 只增加一个 `local_repair` 阶段。
3. 原受阻阶段恢复为 `pending`，并依赖新增修复阶段。
4. 修复完成后回到原阶段继续，而不是从第一个阶段冷启动。
5. 局部修订次数由 `pro_plan_max_revisions` 限制，默认最多 3 次。

答案或图表审查失败也遵循相同原则，只在计划尾部增加 `review_repair` 阶段。输出修复使用独立的 `pro_output_repair` 计数，不再和计划阶段数共用 `react_step`。

## 本次 Codex 执行过程

这是实现该功能时实际执行的任务计划及变化：

| 阶段 | 初始目标 | 实际发现与调整 | 结果 |
|---|---|---|---|
| 1 | 检查基线与 Git 状态 | 当前位于 `release-v15`；存在未跟踪 benchmark、PPT 和 IDE 改动，全部排除 | 从基线创建 `feature/pro-hierarchical-plan-react` |
| 2 | 理解 Pro 控制流 | Pro 由一次 `create_agent` 跑到底，失败后只重放历史；状态中已有未接入 Pro 的 `IterativeTaskPlan` | 复用现有计划模型，避免重复造协议 |
| 3 | 设计分层循环 | 确认不能让外层 Planner 决定每个工具，否则会退化成 QuerySpec | 外层只写阶段目标；阶段内 ReAct 自主执行 |
| 4 | 实现状态与图节点 | 新增计划创建、阶段执行、推进、局部修订、审查修复节点 | Pro 图形成可循环的分层控制流 |
| 5 | 定向测试 | 初始 15 项旧回归通过，新增 5 项架构测试通过 | 计划持久化、局部修订和续跑协议有效 |
| 6 | 全量回归 | 发现旧逻辑把 `react_step` 同时当重试次数，而新架构将其用于阶段计数 | 局部修复为独立 `pro_output_repair` 预算 |
| 7 | 最终验证 | 检查编译后的 LangGraph 节点和边，运行完整测试 | `139 passed` |

这次过程本身体现了目标架构：初始计划没有预见到“阶段数与重试数冲突”，但前四个阶段的成果均被保留，只对重试预算做了局部调整，没有推翻整个实现。

## 主要文件

- `tabrec_agent/nodes/hierarchical_react.py`：外层计划、阶段执行、推进和局部修订。
- `tabrec_agent/graph.py`：Pro LangGraph 控制流。
- `tabrec_agent/langchain_baseline.py`：向 stock ReAct 注入当前阶段契约，并跨阶段续用历史和工具会话。
- `tabrec_agent/schemas.py`、`tabrec_agent/state.py`：计划配置和阶段报告状态。
- `tests/test_pro_hierarchical_react.py`：分层计划架构不变量测试。

## 当前限制

- 目前验证的是控制流与状态协议，尚未对 MiMoTable 全量重新跑分。
- 外层计划会增加一次模型调用；简单任务的计划通常只有一个阶段，但仍存在固定延迟。
- 阶段是否完成依赖内部 ReAct 返回结构化报告。格式错误会被视为阶段受阻并触发局部修复。
- 复杂任务的效果仍受工具能力、源表质量和数据源选择准确率影响；分层计划解决的是长程稳定性，不替代数据能力。

## 配置

```python
MainAgentConfig(
    react_engine="langchain",
    pro_hierarchical_plan_enabled=True,
    pro_plan_model="qwen-plus",
    pro_plan_max_stages=6,
    pro_plan_max_revisions=3,
)
```

设置 `pro_hierarchical_plan_enabled=False` 时会跳过模型规划，使用确定性的粗粒度备用计划，但仍保留阶段循环。若要与旧版一次性纯 ReAct 做严格对照，应直接比较本分支与其基线 commit。当前分支主要用于验证新架构，正式合并前应补一组固定案例的准确率、Token、LLM 调用次数和 P95 耗时对比。
