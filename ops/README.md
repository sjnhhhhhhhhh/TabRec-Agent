# 本地监控栈

后端在 `/metrics` 上暴露 Prometheus 格式指标（挂在应用端口上，不额外开端口）。
本目录是抓取端与看板的全部配置，均纳入版本管理；两个数据目录
（`.prometheus-data/`、`.grafana-data/`）是机器本地状态，已在 `.gitignore` 中忽略。

## 启动

三个进程，依次启动。

```bash
PORT=5002 python backend.py
```

```bash
prometheus --config.file=ops/prometheus.yml --storage.tsdb.path=ops/.prometheus-data --web.listen-address=127.0.0.1:9090
```

```bash
/opt/homebrew/opt/grafana/bin/grafana server --config /opt/homebrew/etc/grafana/grafana.ini --homepath /opt/homebrew/opt/grafana/share/grafana cfg:default.paths.data=$PWD/ops/.grafana-data cfg:default.paths.logs=$PWD/ops/.grafana-data/logs cfg:default.paths.plugins=$PWD/ops/.grafana-data/plugins cfg:default.paths.provisioning=$PWD/ops/grafana/provisioning
```

最后那条把 Grafana 的 provisioning 路径指向本仓库，因此数据源和看板由文件自动加载，
不需要在界面里点，也不会因为重装 Grafana 而丢失。

| 地址 | 内容 |
|---|---|
| http://127.0.0.1:5002/metrics | 原始指标文本 |
| http://127.0.0.1:9090 | Prometheus，先看 Status → Targets 确认 `tabrec-backend` 是 UP |
| http://127.0.0.1:3000 | Grafana，看板在 TabRec 文件夹下 |

Grafana 首次登录是 `admin` / `admin`，会强制改密码。

## 停止

```bash
pkill -f "prometheus --config.file=ops/prometheus.yml"; pkill -f "grafana server"
```

后端按 PID 停，不要按名字全杀——同一台机器上可能跑着别的实例。

## 改看板

`grafana/dashboards/tabrec-agent.json` 是唯一事实来源，provisioning 里
`allowUiUpdates: false`，所以在浏览器里的改动会在重启时被覆盖。改文件，不要改浏览器。
Grafana 会热加载该目录，保存文件后刷新页面即可看到。

## 两个容易踩的坑

**直方图分桶。** `tabrec_request_duration_seconds` 和 `tabrec_llm_call_duration_seconds`
的桶在 `tabrec_agent/prom_metrics.py` 里定制到 300s / 120s。`prometheus_client`
的默认桶最高只到 10s，会把每个 Pro 请求都归进 `+Inf`，`histogram_quantile`
返回的分位数就是噪声。加新的耗时直方图时必须显式给桶。

**标签基数。** 现有标签（`purpose`、`node`、`phase`、`model`、`engine`、`outcome`、
`status`、`kind`）都是有界小集合。绝不要加 `thread_id`、`session_id`、`table_id`、
workbook 名或 query 文本——每一个都会让时间序列数随请求数无上限增长。

## 多进程部署时

当前后端是单进程多线程（`ThreadingHTTPServer`），默认 registry 即可。
若将来换成 gunicorn 等多 worker 模型，必须启用 `PROMETHEUS_MULTIPROC_DIR`，
否则每次抓取拿到的是随机某个 worker 的数据。
