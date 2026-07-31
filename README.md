# TabRec Agent

TabRec Agent 是一个面向 Excel 知识库的检索与分析系统。用户提出自然语言问题后，系统先从知识库召回候选 Workbook，再由 LangGraph MainAgent 完成任务规划、表格探索、确定性计算、答案生成和证据审查。

当前版本适合组内联调和结题 Demo，支持查询、比较、统计计算、总结分析和图表生成。原始 Excel 只读，不会被 Agent 修改。

> 当前开发分支：`feature/spreadsheet-explorer-subagent`

## 先看这里

- [当前 V5 LangGraph 与 Spreadsheet Explorer 架构流程图](docs/当前V5-LangGraph与SpreadsheetExplorer架构流程图.html)
- [MiMoTable Benchmark 运行说明](benchmark/README.md)
- [Spreadsheet Explorer Subagent 说明](docs/Spreadsheet-Explorer-Subagent.md)

HTML 流程图需要用浏览器打开。macOS 可以执行：

```bash
open docs/当前V5-LangGraph与SpreadsheetExplorer架构流程图.html
```

## 项目结构

```text
TabRec-agent/
├── backend.py                     # HTTP 后端，同时托管静态前端
├── main.py                        # CLI / mock 冒烟入口
├── frontend/                      # 零依赖 HTML、CSS、JavaScript 前端
├── tabrec_agent/
│   ├── graph.py                   # MainAgent LangGraph 主图
│   ├── state.py                   # AgentState 公共状态
│   ├── schemas.py                 # 前后端、RAG、Agent 数据契约
│   ├── plan_validation.py         # QuerySpec 结构校验与置信度
│   ├── nodes/                     # 检索、规划、执行、校验、生成、审查节点
│   ├── exploration/               # Spreadsheet Explorer 独立子图
│   ├── integrations/
│   │   ├── mimo_rag.py            # 算法检索模块 Adapter
│   │   ├── header_parser.py       # 混合表头解析与缓存
│   │   └── qwen_planner.py        # Qwen Planner / Synthesizer / Reviewer
│   └── skills/                    # Explorer 独立提示词
├── tests/                         # 不调用真实付费模型的单元与图测试
├── benchmark/                     # MiMoTable 适配、运行、评分与报告
├── docs/                          # 架构图、复盘和产品文档
├── requirements.txt
└── .env.example
```

## 环境准备

建议使用 Python 3.11 或更高版本。首次拉取或解压后，在项目根目录执行：

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env.local
```

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env.local
```

然后编辑 `.env.local`：

```dotenv
DASHSCOPE_API_KEY=填写自己的_DashScope_Key
TABREC_MIMO_ROOT=/absolute/path/to/MiMoTable-main
```

`TABREC_MIMO_ROOT` 必须指向算法检索项目的根目录。该目录至少应包含：

```text
MiMoTable-main/
├── .table_rag_index/chunks.json
├── configs/default.yaml
├── table_rag/
└── data/
```

不要提交 `.env.local`，也不要把真实 API Key 写进源码、README 或压缩包。

## 启动前后端

推荐使用一体化启动方式：

```bash
python backend.py
```

看到以下日志即表示服务已启动：

```text
TabRec Agent backend running at http://127.0.0.1:5002
```

浏览器打开：

```text
http://127.0.0.1:5002
```

`backend.py` 同时提供：

- `frontend/` 静态页面；
- `/api/health` 健康检查；
- `/api/ask` 同步问答；
- `/api/ask/stream` NDJSON 流式问答；
- `/api/knowledge` 知识库与索引状态；
- `/api/knowledge/upload` Excel 上传与异步入库；
- `/api/knowledge/jobs/{job_id}` 入库任务状态。

因此正常联调不需要再单独启动 `frontend/`。单独执行 `python -m http.server` 只适合查看静态样式；由于前端默认请求同源 `/api`，没有代理时不能连接 `5002` 后端。

如果 `5002` 已被占用，可以更换端口：

```bash
PORT=5003 python backend.py
```

Windows PowerShell：

```powershell
$env:PORT=5003
python backend.py
```

## 启动检查

### 1. 检查服务与依赖

```bash
curl http://127.0.0.1:5002/api/health
```

正常结果应接近：

```json
{
  "status": "ok",
  "retrieval": "available",
  "llm": "qwen-plus",
  "planner_provider": "dashscope",
  "agent_graph": "langgraph_react",
  "rag_mode": "hybrid"
}
```

- `retrieval=missing_index`：检查 `TABREC_MIMO_ROOT` 和 `.table_rag_index/chunks.json`。
- `llm=rule_fallback`：检查 `DASHSCOPE_API_KEY` 和当前网络。
- `rag_mode=hybrid`：优先使用完整检索器，失败时退回本地 lexical fallback。

### 2. 检查同步接口

```bash
curl -X POST http://127.0.0.1:5002/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"x年级x班1的班主任是谁？","top_k":3}'
```

### 3. 检查流式接口

```bash
curl -N -X POST http://127.0.0.1:5002/api/ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"2005年前建成的超高层建筑有哪些？","top_k":3}'
```

流式接口逐行返回真实 LangGraph 节点进度，最终发送 `result` 和 `done` 事件。

## Excel 入库

启动后点击左侧“知识库管理”，选择中文库或英文库，再上传 `.xlsx` 文件。后端会执行：

```text
校验文件和可见 Sheet
→ 写入对应 knowledge root
→ 按 Workbook 哈希识别新增、修改、删除和未变化文件
→ 复用未变化 Chunk 的 Dense 向量
→ 仅对新增或修改的 Chunk 调用 BGE-M3
→ 使用全部 Chunk 快速重建 BM25，并重新组装 FAISS
→ 构建成功后原子切换新索引
→ 失败时恢复原 Excel 和旧索引
```

Dense Embedding 采用 Workbook 级增量更新，BM25 因全局 IDF 依赖会基于合并后的全部 Chunk 重建。BM25 是本地 CPU 统计，不调用模型；当前 4911 个 Chunk 实测约 2.2 秒。重建期间旧索引仍可回答问题，不要连续重复提交入库任务。

默认单文件限制为 30 MB，可在 `.env.local` 调整：

```dotenv
TABREC_MAX_UPLOAD_MB=30
```

接口采用原始文件体上传，示例：

```bash
curl -X POST \
  --data-binary @新增报表.xlsx \
  -H 'Content-Type: application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' \
  'http://127.0.0.1:5002/api/knowledge/upload?language=chinese&filename=%E6%96%B0%E5%A2%9E%E6%8A%A5%E8%A1%A8.xlsx'
```

接口返回 `202` 和 `job_id`，前端随后轮询 `/api/knowledge/jobs/{job_id}`。同名文件默认返回 `409`；确认覆盖时传入 `replace=true`。

## RAG 适配流程

### 当前在线流程

```text
用户问题
→ backend 构造 InputPayload，默认 top_k=3
→ retrieve_tables
→ MiMoRAGAdapter.search
→ 完整 TableRetriever：BGE-M3 + BM25 + Reranker
→ 失败时读取 chunks.json 做 lexical fallback
→ Adapter 统一转换为 RetrievalHit、TableCard、TableIR
→ MainAgent 不感知算法侧内部实现
```

当前产品模式是 Workbook-level Top 3；完整检索器对每个 Workbook 暂时只展开相关性最高的一个 Sheet 和一个 Chunk。MainAgent 可以从候选表中选择一张或多张执行。

### 算法模块必须返回什么

RAG 节点必须同时返回三个等长列表，且通过同一个 `table_id` 对齐：

```python
{
    "retrieval_hits": list[RetrievalHit],
    "retrieved_table_cards": list[TableCard],
    "retrieved_tables": list[TableIR],
}
```

三个模型的职责：

| 模型 | 用途 | 必要内容 |
| --- | --- | --- |
| `RetrievalHit` | 排名和证据展示 | `table_id`, `score`, `reason` |
| `TableCard` | 给 Planner 的紧凑上下文 | Workbook、Sheet、完整列名、摘要、样例行、embedding 文本 |
| `TableIR` | 给 pandas 工具确定性执行 | Workbook、Sheet、区域、完整列名、结构化行、解析元数据 |

`TableIR.rows` 不能只包含召回文本摘要；它必须能支持筛选、计算、排序和证据行回溯。每个字段最好保留来源 Workbook、Sheet、原始行号或单元格范围。

### 算法同学替换检索实现

最小改动点是：

```text
tabrec_agent/integrations/mimo_rag.py
```

可以保留 `MiMoRAGAdapter.search(query, top_k)` 签名，只替换内部检索调用。完成后检查：

1. `GET /api/health` 返回 `retrieval=available`；
2. `search()` 对同一问题稳定返回不超过 `top_k` 个候选 Workbook；
3. 三个列表的 `table_id` 一一对应；
4. `TableCard.columns` 和 `TableIR.columns` 是完整列名；
5. `TableIR` 能定位原始 Workbook、Sheet、区域和证据行；
6. 检索失败时返回空结果或明确异常，不要伪造表格。

### 推荐的离线入库产物

为了避免每次查询重新消耗 Header Parser Token，入库阶段建议持久化：

- Workbook 和 Sheet 元数据；
- 表格区域、表头行、数据起始行和合并单元格；
- 展平后的完整列名、字段别名和数据类型；
- `TableIR`、`TableCard` 和结构化数据地址；
- BM25 文本、Dense 向量和 Chunk 到 `table_id` 的映射；
- 解析置信度、异常信息、文件哈希和缓存版本。

在线查询应优先读取缓存结果；只有解析置信度低或源文件变化时才重新调用模型或视觉能力。

## Agent 处理流程

MainAgent 使用 LangGraph 管理完整状态：

```text
召回候选表
→ 任务路由与 RAG Context
→ Planner 生成 QuerySpec
→ 结构校验与置信度判断
→ 高置信度：直接执行 pandas 工具
→ 低置信度：调用 Spreadsheet Explorer 子图
→ verify
→ synthesize
→ output review
→ 最终答案、证据、图表和性能指标
```

Spreadsheet Explorer 有独立 State 和提示词，可调用：

- `inspect_region`
- `search_cells`
- `render_region`
- `visual_inspect`
- `finish`

它目前在主 Planner 产生首版 `QuerySpec` 后按需触发。Explorer 返回结构化 `ExplorationReport`，MainAgent 再决定保持计划、重新规划或要求澄清。

当前已知边界：Explorer 的表头发现尚未直接写回持久化 `TableIR`，全局 `replan` 的权限仍需收紧。最新 Benchmark 表明 V4 稳定控制流版仍是更好的指标基线，V5 Explorer 版主要用于继续验证复杂表格探索能力。

## 关键配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` | 无 | Qwen API Key |
| `DASHSCOPE_BASE_URL` | DashScope compatible-mode | 模型服务地址 |
| `TABREC_MIMO_ROOT` | 当前开发机算法目录 | MiMo RAG 项目根目录，团队机器必须显式配置 |
| `TABREC_RAG_MODE` | `hybrid` | `hybrid/full/mimo` 使用完整检索器，失败时按模式决定是否 fallback |
| `TABREC_PLANNER_MODEL` | `qwen-plus` | Planner、生成和审查模型 |
| `TABREC_HEADER_PARSER_MODE` | `hybrid` | `rule` 可关闭模型表头解析 |
| `TABREC_HEADER_MODEL` | `qwen-turbo` | 异常表头辅助模型 |
| `TABREC_EXPLORER_MODEL` | `qwen-plus` | Spreadsheet Explorer 决策模型 |
| `TABREC_VISION_MODEL` | `qwen-vl-plus` | 必要时的表格区域视觉检查模型 |
| `TABREC_MAX_TABLE_ROWS` | `5000` | 单张表最多物化行数 |
| `TABREC_MAX_UPLOAD_MB` | `30` | 单个入库 Excel 的大小限制 |
| `PORT` | `5002` | HTTP 服务端口 |

## 测试

运行不调用真实模型的测试：

```bash
pytest -q
```

运行 CLI mock 冒烟：

```bash
python main.py --mode react --input examples/mock_input.json
```

`subagent` 和 `direct` 是历史兼容参数，目前都会映射到同一个 MainAgent 主图；不要用它们判断当前是否启用了 Spreadsheet Explorer。

## Benchmark

MiMoTable Benchmark 使用 oracle Workbook，跳过在线 RAG，只衡量 Agent 在已知文件后的表格处理能力。所有付费命令都要求显式传入 `--limit` 或 `--all`。

先做零 Token 检查：

```bash
python -m benchmark.run_mimo \
  --category Lookup \
  --limit 1 \
  --rule-only \
  --output benchmark/results/mimo_rule_smoke.jsonl
```

少量真实模型测试：

```bash
python -m benchmark.run_mimo \
  --category Lookup \
  --limit 5 \
  --output benchmark/results/mimo_lookup_5.jsonl
```

评分单独执行：

```bash
python -m benchmark.score_mimo \
  benchmark/results/mimo_lookup_5.jsonl \
  --all
```

完整参数和四类任务运行方式见 [benchmark/README.md](benchmark/README.md)。

## 常见问题

### 前端能打开，但提交问题失败

确认页面地址是 `http://127.0.0.1:5002`，不要使用单独的 `5174` 静态服务器做端到端联调。然后检查 `/api/health`。

### `retrieval=missing_index`

检查 `.env.local`：

```dotenv
TABREC_MIMO_ROOT=/真正包含/.table_rag_index/chunks.json/的目录
```

路径应指向算法项目根目录，不是 `chunks.json` 文件本身。

### 模型退回 `rule_fallback`

检查 `DASHSCOPE_API_KEY` 是否存在、是否欠费，以及当前网络能否访问 `DASHSCOPE_BASE_URL`。

### 修改算法代码后结果没有变化

确认 `TABREC_RAG_MODE=hybrid`，并检查 `TABREC_MIMO_ROOT` 指向的是正在修改的那份算法项目。必要时删除本地 `.tabrec_cache/` 后重启服务；不要提交缓存目录。

### 修改 Python 后前端仍显示旧结果

当前没有热更新。停止 `backend.py`，重新启动服务，再新建一次前端对话。

## 打包和提交前

至少执行：

```bash
git status
git diff
pytest -q
```

打包时排除：

```text
.git/
.venv/
.env.local
__pycache__/
.pytest_cache/
.tabrec_cache/
benchmark/results/
*.zip
```

不要修改或覆盖后端同学保留的独立项目目录：

```text
/Users/sjn/Intern/groupWork/MiMoTable-main/MiMoTable-main
```

本项目默认接入的是 `TabRec-agent/MiMoTable-main/MiMoTable-main` 下的算法初版，团队成员应通过 `TABREC_MIMO_ROOT` 使用自己的实际路径。
