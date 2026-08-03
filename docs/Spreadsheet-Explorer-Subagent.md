# Spreadsheet Explorer Subagent

> `feature/main-agent-explorer-skill` 起，默认主流程不再同步调用完整
> Explorer Subgraph。本文后半部分保留旧图说明，便于复现实验基线。

## 当前接入方式：主 Agent 按需加载 Skill

Explorer 的领域提示词和底层工具继续保留，但它们现在属于主 ReAct
循环的一部分：

1. Planner 先基于完整列名和紧凑上下文生成 `QuerySpec`。
2. 计划置信度不足、表头解析异常、执行失败或输出复核要求探索时，主
   Agent 加载 `spreadsheet_explorer.md`。
3. 主 Agent 每轮只选择一个探索工具：`inspect_region`、
   `profile_grid`、`search_cells`、`render_region` 或
   `visual_inspect`。
4. 工具的原始观察直接追加到主 `AgentState.tool_observations`，同时保留
   类型化的 `explorer_observations`；不再先压缩成 Subagent 摘要。
5. 证据足够后生成 `ExplorationReport`，主 Agent 据此保持计划、重规划
   或向用户澄清，再继续同一个 ReAct 循环。

这样保留了 Skill 的专业探索顺序和工具约束，也让 Planner、Pandas
沙箱、输出复核器都能看到同一份坐标证据。旧的
`run_spreadsheet_explorer()` 仍作为独立基线入口保留，不再由默认主图调用。

当前主 Agent 保留确定性执行主路径，只在计划或表格结构存在不确定性时调用 Spreadsheet Explorer Subagent。

## 触发条件

- `QuerySpec.confidence` 低于 `exploration_confidence_threshold`；
- Planner 选择 `clarify`；
- 目标 `TableIR.metadata.parser_issues` 非空；
- 确定性执行工具失败；
- 输出审查返回修复反馈。

Mock 模式继续绕过探索，保证原有快速测试稳定。

## 独立边界

Subagent 从 `tabrec_agent/skills/spreadsheet_explorer.md` 加载独立提示词，并拥有自己的 LangGraph State、Observation、步数和渲染预算。当前采用“原始坐标优先”的探索顺序，不再把 `TableIR.cell_range` 和解析列名视为事实。它只能调用：

- `inspect_region`
- `profile_grid`
- `search_cells`
- `render_region`
- `visual_inspect`
- `finish`

默认最多执行 3 个动作、渲染 1 次。它不能修改 Workbook、执行最终计算或直接回答用户。`inspect_region` 默认读取源 Sheet 的真实使用区域，并额外返回顶部 3 行、左侧 3 列组成的 `axis_snapshot`、合并单元格、公式和当前 TableIR 投影。模型据此提出 `data_range`、`row_label_columns` 和 `column_header_rows`，再交给 `profile_grid` 从源单元格机械枚举并排序。

需要注意：主 Agent 会先基于 TableIR 尝试生成 QuerySpec；只有计划低置信、表头存在解析问题、执行失败或输出审查要求修复时才会进入 Explorer。强制先看顶部 3 行和左侧 3 列，是 Explorer Subgraph 内部的约束，不是整个主 Agent 在首次规划前都会执行的步骤。

## 输出协议

Subagent 只返回 `ExplorationReport`：

```text
status
recommended_action: keep_plan / replan / clarify
target_table_indices
suggested_header_plan
suggested_query_spec_patch
premise_conflict
evidence
used_visual_inspection
confidence
reason
```

主 Agent 将报告作为一条 `spreadsheet_explorer` ToolObservation 交给 Planner。报告建议 `replan` 时，原有 Planner 会读取探索证据重新生成并校验 `QuerySpec`；建议 `clarify` 时才向用户追问。

## 视觉检查

视觉检查遵循以下固定顺序：

```text
inspect_region
-> 读取真实使用区域、首行、首列和源坐标
-> 模型提出数据区域、行标签列和表头行
-> 需要全表极值或比较时调用 profile_grid
-> 仍存在表头、合并单元格、区域或行列方向问题，或连续两次 replan 无进展
-> render_region
-> visual_inspect
-> ExplorationReport
-> 主 Agent 结构化校验和重规划
```

渲染图片缓存在 `.tabrec_cache/explorer_renders/`。多模态模型只判断布局、实体类型、表头层级和问题前提冲突，不直接从截图计算答案。最终数值必须回到 `profile_grid` 或其他源单元格工具验证。

详细流程图见 `docs/坐标优先SpreadsheetExplorer-Subgraph流程图.html`。

当前所有主 Agent 工具、Explorer 工具、QuerySpec 操作及能力缺口见 `docs/当前工具与QuerySpec操作清单.md`。

## 配置

```text
enable_spreadsheet_explorer=true
explorer_max_steps=3
explorer_render_max_calls=1
explorer_model=qwen-plus
vision_model=qwen-vl-plus
enable_visual_exploration=true
```

环境变量 `TABREC_EXPLORER_MODEL` 和 `TABREC_VISION_MODEL` 可分别覆盖文本探索模型与视觉模型。
