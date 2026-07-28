# Spreadsheet Explorer Subagent

当前主 Agent 保留确定性执行主路径，只在计划或表格结构存在不确定性时调用 Spreadsheet Explorer Subagent。

## 触发条件

- `QuerySpec.confidence` 低于 `exploration_confidence_threshold`；
- Planner 选择 `clarify`；
- 目标 `TableIR.metadata.parser_issues` 非空；
- 确定性执行工具失败；
- 输出审查返回修复反馈。

Mock 模式继续绕过探索，保证原有快速测试稳定。

## 独立边界

Subagent 从 `tabrec_agent/skills/spreadsheet_explorer.md` 加载独立提示词，并拥有自己的 LangGraph State、Observation、步数和渲染预算。它只能调用：

- `inspect_region`
- `search_cells`
- `render_region`
- `visual_inspect`
- `finish`

默认最多执行 3 个动作、渲染 1 次。它不能修改 Workbook、执行最终计算或直接回答用户。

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
-> 仍存在表头、合并单元格、区域或行列方向问题
-> render_region
-> visual_inspect
-> ExplorationReport
-> 主 Agent 结构化校验和重规划
```

渲染图片缓存在 `.tabrec_cache/explorer_renders/`。多模态模型只判断布局、实体类型、表头层级和问题前提冲突，不直接从截图计算答案。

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
