# TabRec Agent

表格理解与计算 Agent 的项目骨架。

当前版本只提供项目结构、Pydantic 数据契约、LangGraph 编排和 mock 节点，方便组员并行开发。真实的表格检测、表格提取、查询理解、代码生成、沙箱执行和校验逻辑都在对应节点文件中补充。

## 快速开始

```bash
cd /Users/sjn/Intern/groupWork/TabRec-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
pytest
```

## 项目结构

```text
TabRec-agent/
├── README.md
├── requirements.txt
├── main.py
├── examples/
│   └── mock_input.json
├── tabrec_agent/
│   ├── __init__.py
│   ├── graph.py
│   ├── schemas.py
│   ├── state.py
│   └── nodes/
│       ├── __init__.py
│       ├── detect_tables.py
│       ├── extract_table.py
│       ├── understand_query.py
│       ├── generate_pandas.py
│       ├── exec_sandbox.py
│       ├── verify.py
│       └── synthesize.py
└── tests/
    └── test_graph_smoke.py
```

## 模块分工建议

| 模块 | 文件 | 说明 |
|---|---|---|
| 编排与集成 | `tabrec_agent/graph.py`, `tabrec_agent/state.py`, `tabrec_agent/schemas.py` | 维护 DAG、State 和数据模型 |
| 表格检测 | `tabrec_agent/nodes/detect_tables.py` | 输入文件，输出表格区域 `TableRegion` |
| 表格提取 | `tabrec_agent/nodes/extract_table.py` | 输入表格区域，输出结构化表格 `TableIR` |
| 查询理解 | `tabrec_agent/nodes/understand_query.py` | 输入用户问题，输出 `QuerySpec` |
| 计算 Agent | `tabrec_agent/nodes/generate_pandas.py` | 输入 `TableIR + QuerySpec`，输出 `PandasCode` |
| 沙箱执行 | `tabrec_agent/nodes/exec_sandbox.py` | 输入代码，输出 `ComputeResult` |
| 校验与回答 | `tabrec_agent/nodes/verify.py`, `tabrec_agent/nodes/synthesize.py` | 输出校验结果和最终回答 |

## 开发约定

- 每个节点函数接收 `AgentState`，返回要更新的字段字典。
- 组员优先修改自己负责的 `nodes/*.py`。
- 修改 `schemas.py` 前先同步其他人，因为它是模块间接口。
- 当前节点都是 mock 实现，只用于跑通项目骨架。
