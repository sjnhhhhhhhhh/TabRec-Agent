# TabRec Agent V4 当前架构详细流程图

本文只描述当前代码已经实现的 LangGraph 版本。系统并不是让大模型从头到尾自由处理 Excel，而是以 `QuerySpec` 为协议、确定性工具为执行主体，并在计划不可靠或输出不合格时进入有界 ReAct。

## 1. 总体控制流

```mermaid
flowchart TD
    A["用户请求 InputPayload"] --> B["prepare_run：初始化状态、计时与调用统计"]
    B --> C["mark_retrieval_attempt"]
    C --> D["retrieve_tables"]

    D --> D1{"是否提供 oracle_workbook_paths"}
    D1 -->|"是：Benchmark"| D2["直接加载指定 Workbook，跳过召回准确性测试"]
    D1 -->|"否：产品模式"| D3["调用 MiMo RAG 检索候选 Workbook / Sheet / Chunk"]
    D2 --> E{"得到 retrieval_hits 吗"}
    D3 --> E

    E -->|"否"| Y["synthesize：返回未召回提示"]
    E -->|"是"| F["route_intent：规则识别 lookup / calculate / visualize / compare / analyze"]
    F --> G["build_rag_context：组织 Hit、TableCard 与样例上下文"]
    G --> H["mark_react_step"]
    H --> I["plan_react_action"]

    I --> J{"当前应执行什么动作"}
    J -->|"稳定计划"| K["确定性执行工具"]
    J -->|"信息不足"| L["inspect_table / search_cells"]
    J -->|"计划需修正"| M["replan"]
    J -->|"仍有歧义"| N["ask_clarification"]

    L --> O["写入 ToolObservation"]
    M --> O
    O --> H

    K --> P["ComputeResult：结果、过程、引用单元格"]
    N --> P
    P --> Q["verify：成功、引用与重试目标检查"]
    Q -->|"需重试检索，最多 2 次"| C
    Q -->|"需重试执行或探索，最多 2 次"| H
    Q -->|"完成或重试耗尽"| R["synthesize：确定性答案优先，可选 LLM 润色"]

    Y --> S["mark_review_step"]
    R --> S
    S --> T["review_output：规则审查，可选 Qwen 审查"]
    T --> U{"答案、证据和图表是否合格"}
    U -->|"合格"| Z["END：答案 + 证据 + 图表 + 指标"]
    U -->|"仅答案表达问题"| V["prepare_answer_repair"]
    V --> R
    U -->|"计划、证据、图表或探索问题"| W["prepare_output_repair：保留探索观察，清空执行产物"]
    W --> H
    U -->|"审查达到 2 次上限"| X["保留结果、降低置信度并附 warning"]
    X --> Z
```

主流程对应 [graph.py](/Users/sjn/Intern/groupWork/TabRec-agent/tabrec_agent/graph.py)。当前默认上限为：`react_max_steps=6`、`max_retries=2`、`output_review_max_steps=2`。

## 2. Excel 解析、TableIR 与 Planner

RAG 负责找到候选表，Agent 后端仍需要真正打开 Workbook，把 Sheet 解析成可执行的结构化数据。Planner 看到的是解析后的完整列名、有限样例行和检索摘要，不直接读取 Excel 二进制文件。

```mermaid
flowchart TD
    A["候选 Workbook 路径 + Sheet + Chunk 元数据"] --> B["openpyxl 打开 Workbook，data_only=true"]
    B --> C["读取 Sheet，并向下填充合并单元格值"]
    C --> D{"是否识别为横向矩阵表"}

    D -->|"是"| E["横向矩阵规则：识别实体行和描述行"]
    E --> F["转置为一行一个实体的 columns + rows"]

    D -->|"否"| G["通用规则：推断标题行、连续表头行、数据起始行"]
    G --> H["展平多级表头并物化数据区域"]
    H --> I["assess_header_parse：检查数据混入表头、重复表头、空白区等"]
    I --> J{"规则解析是否存在质量问题"}
    J -->|"否"| K["采用规则结果"]
    J -->|"是"| L["读取缓存或调用小模型 Header Parser"]
    L --> M["校验计划：表头连续，data_start 紧跟表头，区域合法"]
    M --> N["按模型计划重新物化表格"]
    N --> O{"新结果是否真正改善解析质量"}
    O -->|"是"| P["采用模型结果并缓存 Header Plan"]
    O -->|"否"| Q["回滚规则结果并丢弃错误缓存"]

    F --> R["TableIR"]
    K --> R
    P --> R
    Q --> R

    R --> R1["完整 columns"]
    R --> R2["结构化 rows"]
    R --> R3["workbook / sheet / cell_range"]
    R --> R4["parser_source / header_rows / parser_issues"]

    R1 --> S["Planner 候选上下文，最多 8 张表"]
    R2 --> S
    R3 --> S
    R4 --> S
    T["TableCard：标题、摘要、样例、检索信息"] --> S
    U["用户问题 + 意图提示 + 最近 5 条 Observation + 修复反馈"] --> S

    S --> V["Qwen Planner 只输出 JSON QuerySpec"]
    V --> W["Normalize：精确列名、目标表、union、过滤、Top-K、图表字段"]
    W --> X["assess_query_spec：计算可执行置信度"]
    X --> Y["供局部 ReAct 或确定性 Executor 使用"]
```

`QuerySpec` 是 Planner 与 Executor 之间的稳定协议，主要包含：

| 类别 | 字段示例 |
|---|---|
| 任务 | `operation`、`answer_instruction` |
| 目标数据 | `target_table_index`、`target_table_indices`、`combine_mode` |
| 查询 | `filter_conditions`、`answer_columns`、`value_column` |
| 计算 | `aggregation`、`group_by`、`sort_by`、`limit`、期间参数 |
| 图表 | `chart_type`、`x_column`、`y_column`、标题和轴标签 |
| 分析 | `analysis_type`、`analysis_columns`、`analysis_target_column` |
| 可靠性 | `planner_confidence`、`structural_confidence`、`validation_issues` |

实现位置主要是 [mimo_rag.py](/Users/sjn/Intern/groupWork/TabRec-agent/tabrec_agent/integrations/mimo_rag.py)、[header_parser.py](/Users/sjn/Intern/groupWork/TabRec-agent/tabrec_agent/integrations/header_parser.py) 和 [qwen_planner.py](/Users/sjn/Intern/groupWork/TabRec-agent/tabrec_agent/integrations/qwen_planner.py)。

## 3. Planner 置信度与局部 ReAct

Planner 的自评分不能直接决定是否执行。系统会用规则检查计划是否真的可执行，再取两者中更保守的值。

```mermaid
flowchart TD
    A["Planner 生成 QuerySpec 和 planner_confidence"] --> B["通用结构检查"]
    B --> B1["operation 是否支持"]
    B --> B2["目标表索引是否有效且存在数据"]
    B --> B3["所有引用列与过滤列是否真实存在"]

    B1 --> C["按任务检查"]
    B2 --> C
    B3 --> C
    C --> C1["Lookup：必须有 answer_columns"]
    C --> C2["Calculate：聚合方式和数值列完整"]
    C --> C3["Visualize：横纵轴不同、纵轴可数值化、标签完整"]
    C --> C4["Compare：比较维度和指标完整，多表字段一致"]
    C --> C5["Analyze：分析类型和关系字段完整"]

    C1 --> D["保真检查：Top-K、年份边界、分组要求"]
    C2 --> D
    C3 --> D
    C4 --> D
    C5 --> D
    D --> E["structural_confidence = 通过检查数 / 全部检查数"]
    E --> F{"是否存在关键错误"}
    F -->|"是"| G["structural_confidence 上限压到 0.45"]
    F -->|"否"| H["保留结构得分"]
    G --> I["effective confidence = min(planner, structural)"]
    H --> I

    I --> J{"进入探索吗"}
    J -->|"confidence 大于等于 0.6，且无失败和修复反馈"| K["直接选择确定性执行工具"]
    J -->|"低于 0.6、clarify、此前执行失败或存在修复反馈"| L["Explorer 读取 QuerySpec 与 Observation"]
    L --> M{"选择下一步动作"}
    M -->|"看结构"| N["inspect_table"]
    M -->|"找实体或关键词"| O["search_cells"]
    M -->|"修计划"| P["replan"]
    M -->|"已有充分证据"| K
    M -->|"无法消歧"| Q["ask_clarification"]
    N --> R["追加 ToolObservation"]
    O --> R
    P --> S["生成 candidate QuerySpec"]
    S --> T{"候选计划是否可靠"}
    T -->|"Planner 异常、confidence 小于 0.6，或无故退化为 clarify"| U["保留 previous QuerySpec"]
    T -->|"可靠"| V["替换为 candidate QuerySpec"]
    U --> R
    V --> R
    R --> W{"达到 6 个 ReAct step 或已得到结果"}
    W -->|"否"| L
    W -->|"是"| X["verify"]
    Q --> X
    K --> X
```

这里的 ReAct 是“局部决策循环”：模型选择工具，程序执行工具并保存 Observation；筛选、排序、聚合本身仍由确定性代码完成。相关实现位于 [plan_validation.py](/Users/sjn/Intern/groupWork/TabRec-agent/tabrec_agent/plan_validation.py) 与 [react_loop.py](/Users/sjn/Intern/groupWork/TabRec-agent/tabrec_agent/nodes/react_loop.py)。

## 4. 确定性执行、答案生成与输出审查

```mermaid
flowchart TD
    A["已验证或可执行的 QuerySpec"] --> B{"operation"}
    B -->|"lookup"| C["execute_table_plan：过滤、日期匹配、排序、Top-K、答案字段投影"]
    B -->|"多 Sheet lookup"| D["union 执行：逐表过滤并追加来源 Workbook / Sheet / Row"]
    B -->|"calculate"| E["run_calculation：sum / mean / median / count / max / min / growth / ratio"]
    B -->|"visualize"| F["generate_chart：生成数据点与 Chart Spec"]
    B -->|"compare / summarize"| G["execute_table_plan：统一指标比较或证据摘要"]
    B -->|"analyze"| H["profile_table：先做全表类型与分布画像"]
    H --> I{"analysis_type"}
    I -->|"relationship"| J["analyze_relationship：类型感知的关系分析"]
    I -->|"summary / auto"| K["build_summary_evidence：构造完整摘要证据"]

    C --> L["ComputeResult + ToolObservation + CellCitation"]
    D --> L
    E --> L
    F --> L
    G --> L
    J --> L
    K --> L

    L --> M["verify：执行成功且引用不为空"]
    M -->|"失败"| N["回到局部 ReAct 或重试"]
    M -->|"通过或重试耗尽"| O["先生成 deterministic_answer"]
    O --> P{"是否是确定性多行数值合计"}
    P -->|"是"| Q["直接保留确定性答案，避免 LLM 改错数字"]
    P -->|"否且启用 LLM"| R["Qwen Synthesizer 基于执行结果润色"]
    P -->|"否且模型不可用"| Q
    R --> S["FinalAnswer"]
    Q --> S

    S --> T["规则输出审查"]
    T --> T1["是否直接回答 Lookup，而非只报记录数"]
    T --> T2["答案字段非空、Top-K 数量完整、证据列可解释"]
    T --> T3["图表轴字段存在且不同、纵轴数值化、标题与标签完整"]
    T1 --> U{"规则是否发现问题"}
    T2 --> U
    T3 --> U
    U -->|"是"| V["分类 repair_target：answer / plan / evidence / chart / explore"]
    U -->|"否且允许模型审查"| W["Qwen Reviewer 检查答案是否被证据支持、图表语义是否匹配"]
    U -->|"否且不调用模型"| Z["END"]
    W -->|"通过"| Z
    W -->|"失败"| V
    V -->|"answer"| X["只重新合成答案"]
    V -->|"其他"| Y["保留探索 Observation，携带反馈回到 Planner / ReAct"]
    X --> T
    Y --> A
```

## 5. 当前实现边界

- 当前是一个主 Agent，不是多个独立 Subagent；Planner、Explorer、Synthesizer 和 Reviewer 是同一状态图中的不同职责节点。
- Benchmark 通过 `oracle_workbook_paths` 直接给定 Excel，只测后端表格处理能力；产品模式才经过 RAG。
- Planner 能看到候选表的**全部列名**，但 `column_hints` 只为前 24 列生成类型和样例提示，每张表只预览 3 行。
- 多 Sheet lookup 已支持 `union`；这不是 SQL join。不同 Sheet 按相同 schema 合并查询，真正的键连接仍未实现。
- Header Parser 是“规则优先、发现结构问题才调用小模型、质量未改善则回滚”，不是每个 Excel 都调用模型。
- `verify` 目前主要检查执行成功与引用存在，代码里仍保留 TODO；更细的事实正确性主要由输出审查承担。
- 输出修复和数据探索当前共用 `react_step`，因此前面探索过多时会挤占后面的修复空间。这是当前实现的真实限制。

