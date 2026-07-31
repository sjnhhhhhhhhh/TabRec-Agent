# 当前工具与 QuerySpec 操作清单

本文记录当前 LangGraph 后端能够调用的工具、能够表达的数据操作，以及已知能力缺口。这里需要区分两个概念：

- **工具（Tool）**：Agent 在 ReAct 循环中可以采取的动作，例如检查表格、执行计算或生成图表。
- **操作（Operation）**：QuerySpec 交给 Pandas 执行器的数据变换，例如筛选、派生列、排序和聚合。

## 1. 主 Agent 工具

主 Agent 的工具定义在 `tabrec_agent/schemas.py` 的 `ReActAction` 中，执行入口位于 `tabrec_agent/nodes/react_loop.py`。

| 工具 | 用途 |
| --- | --- |
| `inspect_table` | 查看 TableIR 的完整列名、代表行和表头解析信息 |
| `search_cells` | 在候选 TableIR 中搜索关键词、编号、名称等单元格 |
| `replan` | 根据失败原因重新调用 Planner 生成 QuerySpec |
| `execute_table_plan` | 执行查找、筛选、普通比较和多 Sheet union |
| `run_calculation` | 使用 Pandas 执行统计、分组、排序、差值和增长率等计算 |
| `generate_chart` | 生成图表数据、标题、横纵轴和证据引用 |
| `profile_table` | 扫描全表并统计字段类型、缺失值、唯一值和数值范围 |
| `analyze_relationship` | 根据字段类型执行数值相关性、分类关联和混合关系分析 |
| `build_summary_evidence` | 为总结任务生成字段分布、代表行、合计行和质量问题 |
| `ask_user_select_table` | 多张候选表仍无法确定时请求用户选择 |
| `ask_clarification` | 问题缺少必要业务条件时请求补充信息 |
| `finish` | 结束当前 ReAct 循环 |

Spreadsheet Explorer 是主 Agent 按条件调用的独立 Subgraph，不是 Planner 可以直接选择的普通 ReActAction。

## 2. Spreadsheet Explorer 工具

Explorer 工具定义在 `ExplorerAction` 中，执行入口位于 `tabrec_agent/exploration/tools.py`。

| 工具 | 用途 |
| --- | --- |
| `inspect_region` | 直接打开原始 Workbook，读取实际使用区域、坐标、公式、合并单元格和轴快照 |
| `profile_grid` | 按模型提出的二维区域机械枚举源单元格，保留行标签、列标签、坐标和值，并计算全局极值 |
| `search_cells` | 在候选表中查找明确实体或关键词 |
| `render_region` | 把指定工作表区域渲染为图片 |
| `visual_inspect` | 使用视觉模型判断布局、表头层级、实体方向和业务语义 |
| `finish` | 返回 ExplorationReport，建议保留计划、重规划或澄清 |

Explorer 默认最多执行 3 个动作、渲染 1 次。它不能修改 Workbook，也不直接生成最终答案。

## 3. 任务类型

| 类型 | 含义 |
| --- | --- |
| `lookup` | 按条件查找字段或记录 |
| `calculate` | 执行数值统计或计算 |
| `compare` | 比较对象、时期、分组或表格 |
| `visualize` | 生成图表 |
| `summarize` | 总结表格内容和特征 |
| `analyze` | 执行关系、分布等开放分析 |
| `clarify` | 当前信息不足，需要用户补充 |

## 4. DataFrame 计划操作

QuerySpec 的 `dataframe_steps` 当前支持五种步骤。

### 4.1 derive：派生列

- 比较：`eq`、`ne`、`gt`、`gte`、`lt`、`lte`
- 文本：`contains`
- 算术：`add`、`subtract`、`multiply`、`divide`
- 空值判断：`is_null`、`not_null`

示例：`总预算成本 = 单位成本 * 总产量`，或者 `是否超期 = 超期天数 > 180`。

### 4.2 filter：筛选行

- `eq`、`ne`、`gt`、`gte`、`lt`、`lte`
- `contains`、`in`
- `truthy`、`falsy`
- 支持“列与常量”和“列与列”比较

### 4.3 rank：排名

- 单字段升序或降序
- Top N
- 可保留并列结果
- 可按 `auto`、`text`、`number`、`date`、`exact` 标准化后排序

### 4.4 aggregate：聚合

- `count`、`sum`、`mean`、`min`、`max`、`nunique`
- 支持一个或多个 `group_by` 字段

### 4.5 select：选择结果

- 选择指定列
- 去重
- 限制结果数量

DataFrame 计划按照以下顺序执行：

```text
多表按行 union
-> derive
-> filter
-> rank
-> aggregate 或 select（终止步骤）
```

## 5. 顶层统计操作

不使用 dataframe_steps 时，`run_calculation` 还支持：

| 操作 | 含义 |
| --- | --- |
| `sum` | 求和 |
| `mean` | 平均值 |
| `median` | 中位数 |
| `count` | 记录数 |
| `max` | 最大值及对应证据行 |
| `min` | 最小值及对应证据行 |
| `difference` | 目标值减去基准值 |
| `ratio` | 目标值除以基准值 |
| `growth` | `(目标值 - 基准值) / 基准值` |
| `none` | 不进行聚合 |

这些操作支持按单字段分组。多表组合目前只支持 `single` 和按行拼接的 `union`，不支持按键连接的 `join/merge`。

## 6. 图表类型

当前支持 `bar`、`line`、`scatter`、`radar`、`pie`、`doughnut` 和 `table`。图表工具会确定横纵轴、执行必要的分组聚合，并保留源数据证据。

## 7. 为什么当前不支持 melt

Pandas 本身支持 `melt`，但 QuerySpec 没有定义 `DataFrameMeltStep`。当前协议假设每个步骤大致保持“每行是一条记录”的结构；`melt/unpivot` 会同时改变列名、行数和证据坐标。

例如：

```text
姓名 | 1月 | 2月 | 3月
```

需要转换为：

```text
姓名 | 月份 | 收入
```

完整支持 melt 至少需要同时修改：

1. Schema：增加 `DataFrameMeltStep`，定义 `id_vars`、`value_vars`、`var_name` 和 `value_name`。
2. Executor：执行 `pandas.melt` 并继续后续 filter/rank/aggregate。
3. Validator：检查所有输入列和输出列是否合法。
4. Planner Prompt：把 melt 加入允许生成的协议。
5. Evidence：为展开后的每条记录保留原始单元格坐标。
6. Tests：覆盖宽表全局极值、跨月份比较和证据引用。

`chinese_606` 中，Qwen Planner 已正确提出 `melt`，但 Pydantic 因协议不支持而拒绝计划，系统随后降级到只比较 `12月` 的规则计划。这是执行协议缺口，不是模型没有理解问题。

## 8. 当前已知缺口

- `melt/unpivot`：宽表转长表
- `pivot`：长表转宽表
- `join/merge`：根据业务键横向连接多张表
- 多字段排序
- 日期拆分：年、月、季度等
- 显式文本/数值提取，例如从“230套”提取 230
- 窗口操作：排名、累计和、移动平均、环比
- 通用公式表达式
- Explorer 的 profile_grid 结果直接转换为最终计算结果

当前系统对标准纵向表格的查找、筛选、聚合和比较已经较完整；主要短板集中在宽表、交叉表、跨表连接和改变数据形状的任务。

## 9. 规则 Planner 的定位

规则 Planner 是无模型的确定性保底：根据“最高、最低、平均、多少”等关键词和已知列名生成简单 QuerySpec。它适合单表、单列、简单筛选任务，但不能可靠处理宽表变形、跨表连接和复合计算。

对于复杂任务，LLM 计划校验失败后不应静默使用规则结果作为最终计划。更合理的降级顺序是：

```text
LLM 计划校验失败
-> 根据错误类型调用 Explorer 或能力匹配器
-> Explorer 提供坐标证据并重规划
-> 仍无法表达时向用户澄清或明确报告不支持
```
