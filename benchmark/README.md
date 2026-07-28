# MiMoTable Adapter

本目录使用已经筛选好的 `75` 条 MiMoTable 非 Edit 验证集测试 TabRec Agent。

## 评测口径

`run_mimo` 使用 `mimo_oracle` 模式：

```text
问题 + benchmark 指定 workbook
→ 只解析指定 workbook 的全部 Sheet
→ workbook 内部相关性排序
→ MainAgent 规划、探索、执行和审查
→ 保存预测、耗时和 token
```

标准 workbook 路径不会进入在线 RAG，也不会用于普通 `/api/ask` 请求。该模式
衡量“文件已经找对以后”的 Agent 表格处理能力，不是产品 RAG 端到端指标。

## 运行预测

所有执行命令都必须显式指定 `--limit` 或 `--all`，避免误触发大量模型调用。

先查看任务和最低调用量，不调用模型：

```bash
python -m benchmark.run_mimo --limit 5 --dry-run
```

零 token 验证适配管道：

```bash
python -m benchmark.run_mimo \
  --category Lookup \
  --limit 1 \
  --rule-only \
  --output benchmark/results/mimo_oracle_smoke.jsonl
```

正式运行少量样本：

```bash
python -m benchmark.run_mimo \
  --category Lookup \
  --limit 5 \
  --output benchmark/results/mimo_oracle.jsonl
```

精确运行某一条样本：

```bash
python -m benchmark.run_mimo \
  --validation-id chinese_101 \
  --limit 1 \
  --output benchmark/results/mimo_oracle.jsonl
```

确认预算后运行筛选出的全部 75 条：

```bash
python -m benchmark.run_mimo \
  --all \
  --output benchmark/results/mimo_oracle.jsonl
```

Runner 默认按 `validation_id` 断点续跑。每完成一条就立即追加到 JSONL，并生成：

- 候选答案、QuerySpec、图表结构和审查结果；
- oracle workbook 与候选 Sheet；
- 端到端、阶段和节点耗时；
- Planner、答案生成、审查等 LLM token；
- `P50/P95`、平均 token 和错误数汇总。

## 独立评分

评分与 Agent 执行分开，避免因为裁判失败而重新运行 Agent。

先预估裁判调用次数：

```bash
python -m benchmark.score_mimo \
  benchmark/results/mimo_oracle.jsonl \
  --all \
  --dry-run
```

评分少量文本任务：

```bash
python -m benchmark.score_mimo \
  benchmark/results/mimo_oracle.jsonl \
  --limit 5
```

文本任务使用 MiMoTable 原始 correctness Prompt 的判定原则，由 Qwen 输出结构化
`correct / incorrect / uncertain` 和分数。Reasoning 使用 `0-1` 语义分数。

Visualize 没有文本 gold，当前只报告图表是否生成、类型、字段和数据点的结构分。
这个分数是开发诊断指标，不能冒充官方视觉正确率；最终 15 条可视化样本仍应结合
参考图片人工复核，或后续补充结构化 `chart_gold_spec`。

## Pipeline V1 与 LangGraph V2 公平对比

双后端对比固定使用 MiMoTable 的 oracle Workbook 输入，跳过全库 RAG。两个后端
以及答案 Judge 都固定为 `qwen-plus`。旧 Pipeline 通过独立子进程适配，不会修改
`/Users/sjn/Intern/groupWork/MiMoTable-main/MiMoTable-main`。

先查看五类各一条的执行清单，不调用模型：

```bash
python -m benchmark.run_compare \
  --stratified-smoke \
  --dry-run \
  --output-dir benchmark/results/mimo_compare_smoke
```

零 Token 检查两个后端的数据通路：

```bash
python -m benchmark.run_compare \
  --stratified-smoke \
  --rule-only \
  --no-resume \
  --output-dir benchmark/results/mimo_compare_rule_smoke
```

正式运行五类各一条：

```bash
python -m benchmark.run_compare \
  --stratified-smoke \
  --output-dir benchmark/results/mimo_compare_smoke
```

使用同一个 Judge 评分并生成报告：

```bash
python -m benchmark.score_compare \
  benchmark/results/mimo_compare_smoke \
  --all
```

确认冒烟结果后运行全部 75 条：

```bash
python -m benchmark.run_compare \
  --all \
  --max-llm-calls 8 \
  --max-case-seconds 120 \
  --output-dir benchmark/results/mimo_compare_full

python -m benchmark.score_compare \
  benchmark/results/mimo_compare_full \
  --all
```

`run_compare` 默认限制 LangGraph V2 每条样例最多调用 LLM 8 次，并限制两个
后端的单条执行时间为 120 秒。超限样例会记为错误并保留在正确率分母中；已经产生
的 V2 token 和耗时仍会写入结果，避免把失败样例统计成零成本。Runner 默认断点
续跑，不需要额外传入 `--resume`。

输出目录包含：

- `pipeline_v1.jsonl`、`langgraph_v2.jsonl`：逐条预测与后端性能；
- `*.scored.jsonl`：同一个 `qwen-plus` Judge 的评分；
- `comparison.summary.json`：总体、分类型、Token、耗时与配对统计；
- `comparison.per_case.csv`：逐 Case 对比；
- `comparison.by_category.csv`：分任务类型指标；
- `benchmark_report.md`：可直接整理进结题材料的报告。

Token 口径只包含 DashScope 生成调用，不包含 Embedding 和 Reranker。Judge Token
独立记录，不计入后端 Token。可视化结构分不能与文本正确率合并。
