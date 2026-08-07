# 当前 LangGraph 主 Agent 流程图

当前版本采用“稳定 pipeline 主路径 + 两个局部 ReAct”的设计。RAG 内部的 embedding、BM25 和 rerank 不在本图展开。

```mermaid
flowchart TD
    A["用户问题"] --> B["RAG 召回候选 Workbook / Sheet / Chunk"]
    B --> C{"是否有候选表"}
    C -->|"否"| Z["返回未召回提示"]
    C -->|"是"| D["任务路由"]
    D --> E["分任务 Planner"]

    E --> F{"计划是否完整且置信度足够"}
    F -->|"是"| G["确定性 pandas Executor"]
    F -->|"否"| H["数据探索 ReAct"]

    H --> I["选择一个工具动作"]
    I --> J["inspect_table / search_cells / replan"]
    J --> K["记录 Tool Observation"]
    K --> L{"证据和计划是否充分"}
    L -->|"否且未达 6 步"| H
    L -->|"需要用户补充"| M["生成澄清问题"]
    L -->|"是"| G

    G --> N["执行结果校验"]
    N -->|"执行失败且可探索"| H
    N -->|"通过"| O["Answer Synthesizer"]

    O --> P["结果审查 ReAct"]
    P --> Q["检查答案、证据和 Chart Spec"]
    Q --> R{"输出是否合格"}
    R -->|"合格"| S["最终答案 + 证据 + Chart.js 图表"]
    R -->|"仅答案表达问题"| O
    R -->|"字段 / 图表 / 证据错误"| T["携带审查反馈重新规划"]
    T --> E
    R -->|"达到 2 次修复上限"| U["保留结果并降低置信度、附加 warning"]
```

## 稳定主路径

简单 lookup、明确计算和字段完整的可视化任务不会为了“像 Agent”而强制循环，而是直接执行：

```text
任务路由
-> 分任务 Planner
-> pandas Executor
-> Answer Synthesizer
-> 输出审查
```

这部分参考了后端同学版本中已经证明有效的做法：

- lookup、calculate、visualize、compare、summarize 使用各自的规划规则；
- 模型只负责规划，筛选、排序、聚合和 Top-K 由 pandas 执行；
- 独立的 Answer Synthesizer 根据执行结果直接回答用户问题；
- 图表使用 Chart.js，明确保存标题、横轴、纵轴和原始数据；
- 模型不可用时保留规则 Planner 和确定性答案作为回退。

## 数据探索 ReAct

只有以下情况进入探索循环：

- Planner 判断问题存在歧义或与当前 schema 冲突；
- Planner 置信度低于阈值；
- 执行后没有匹配行；
- 目标列不存在或不是可计算字段；
- 输出审查发现需要重新读取数据或修正规划。

当前探索动作：

| Action | 作用 |
|---|---|
| `inspect_table` | 查看候选表的列、样例行、解析器和表头位置 |
| `search_cells` | 在 Top-K 候选表中搜索实体或关键词 |
| `replan` | 将此前的 Observation 交回 Planner 生成新 `QuerySpec` |
| `execute_table_plan` | 执行 lookup、compare 或 summarize |
| `run_calculation` | 执行筛选、聚合、排序和 Top-K |
| `generate_chart` | 准备可追溯的图表数据和 Chart Spec |
| `ask_clarification` | 探索后仍无法消除歧义时向用户追问 |

每一轮动作都由模型根据已有 Observation 选择，不再是固定的 `inspect -> execute` 顺序。执行动作会按任务类型强制校正，例如 visualize 任务即使模型误选 lookup 执行器，也会被归一化到 `generate_chart`。

## 结果审查 ReAct

生成答案并不代表任务结束。输出审查会同时读取：

```text
用户问题
QuerySpec
确定性执行结果
最终答案
证据行和引用单元格
图表标题、横轴、纵轴和数据点
```

规则检查先处理可以确定判断的问题：

- lookup 是否只回答了“找到 N 条记录”；
- Top-K 数量是否满足用户要求；
- 证据表是否只有 `column_1` 一类占位列；
- 图表横纵轴是否存在、是否相同；
- 纵轴是否为数值；
- 用户明确指定的字段是否真的用于图表。

规则通过后，再由 qwen-plus 检查答案是否直接回答问题、证据是否支持结论，以及图表语义是否与问题一致。

修复动作按影响范围区分：

- 只有答案表达问题：重新合成答案；
- Chart Spec、证据列或计划错误：携带审查意见重新 Planner 和 Executor；
- 原始证据不足：回到数据探索 ReAct；
- 连续两次仍无法修复：停止循环，降低置信度并附加 warning。

## 当前已验证案例

`x年级x班1的班主任是谁`

稳定主路径直接输出“班主任：唐娜”，证据只保留班级名称和班主任列，不再返回“找到 12 条记录”。

`2005年前就已经建设完毕的全国超高层建筑有哪些？`

Planner 选择“国内超高层建筑列表”的“项目名称”和“竣工时间”，Executor 同时支持 Excel 日期和“1996年”文本的年份比较，最终返回 7 座符合条件的建筑。

`请根据年度经营分析表1，画出1月至12月销售统计金额占比的饼图`

Planner 使用月份和“销售统计 > 比例”，Chart Spec 保存饼图标题、轴语义和 12 个数据点，后端输出响应式 Chart.js HTML。

## 当前边界

- 数据探索目前针对 RAG 返回的 Top-K `TableIR`，还没有实现任意打开知识库中未召回 workbook；
- Excel 解析仍依赖启发式表头识别，特别复杂的多表区域可能需要更强的 table region detector；
- 输出审查使用同一个 qwen-plus 的不同角色提示词，不是独立模型；
- Chart.js 运行时从 CDN 加载，公司内网环境需要确认该地址可访问或改为本地静态依赖；
- 当前循环上限为数据探索 6 步、输出修复 2 次。
