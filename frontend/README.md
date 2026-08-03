# TabRec Agent Frontend

这是一个零依赖静态前端，已接入 TabRec Agent V2 后端。

## 运行

```bash
cd /Users/sjn/Intern/groupWork/TabRec-agent
python -m http.server 5174 --directory frontend
```

打开：

```text
http://localhost:5174
```

## 当前支持

- 一问一答式提问窗口；
- 左侧最近问题列表，本地 `localStorage` 保存；
- `LangGraph ReAct V2` 主 Agent 展示；
- 后端 LangGraph 节点驱动的真实进度事件；
- Agent 答案 markdown 渲染，包括列表、代码块、公式文本和简单表格；
- 证据区：召回表格、证据表预览、引用单元格；
- 图表区：渲染后端返回的 Chart.js HTML；
- 桌面端右侧证据栏加宽，优先保证证据表和可视化输出可读。

## 后端接口

前端默认使用：

```text
POST /api/ask/stream
```

该接口以 NDJSON 返回真实 LangGraph 节点事件：

```json
{"type":"progress","index":1,"node":"retrieve_tables","detail":"已召回 3 个结果","elapsed_ms":6021}
{"type":"progress","index":2,"node":"plan_react_action","detail":"下一动作：execute_table_plan","elapsed_ms":9310}
{"type":"result","data":{"answer":"..."}}
{"type":"done","elapsed_ms":12180}
```

同步接口 `POST /api/ask` 仍然保留兼容。

最终 `result.data.performance` 会展示为性能统计卡片，包括端到端耗时、四阶段耗时、LLM 调用次数以及输入/输出 token。token 来自 DashScope `usage`，不包含召回 embedding 与 reranker。
