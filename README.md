> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# calciner_coal_scale

面向大型新型干法水泥熟料基地的多窑线分解炉煤耗汇总与热耗批处理回归服务，基于 Python 3.11 标准库构建，无第三方运行依赖。

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m calciner_coal_scale.cli demo
PYTHONPATH=src python3 -m calciner_coal_scale.cli bench --items 400
PYTHONPATH=src python3 -m calciner_coal_scale.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m calciner_coal_scale.cli serve --host 0.0.0.0 --port 8000
```

## 工程结构

- `src/calciner_coal_scale/kiln_feed_stream/`：多窑线喂煤/生料批次接入、切分与停窑检修边界过滤、因果时间截断。
- `src/calciner_coal_scale/clinker_pad_mask/`：煤质净热值指数分离缩放、空料斗/检修零贡献掩码与平直喂料零方差保护。
- `src/calciner_coal_scale/coal_heat_reducer/`：跨窑线确定性规范键排序、高精度补偿累加及中心化二阶矩可结合归约。
- `src/calciner_coal_scale/calciner_step_update/`：熟料热耗线性回归梯度累积、范数裁剪与学习率步长衰减。
- `src/calciner_coal_scale/ash_scale_fence/`：高灰分/高水分煤质突变衰减门限与跨标定版本陈旧状态围栏。
- `src/calciner_coal_scale/cement_wal_ckpt/`：SQLite WAL 模式窑线配方与标定版本账本、`BEGIN IMMEDIATE` 乐观锁、幂等重放、迟到分片撤回及版本回滚。
- `src/calciner_coal_scale/kiln_scale_probe/`：逐条/微批/合批/乱序/多分片等价性核验与线性内存耗时探针。
- `src/calciner_coal_scale/coordinator.py`、`http_api.py`、`cli.py`：全链路协调器、标准库 HTTP 接口与命令行入口。

## 快速运行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m calciner_coal_scale.cli demo
PYTHONPATH=src python3 -m calciner_coal_scale.cli bench --items 500
PYTHONPATH=src python3 -m calciner_coal_scale.cli fault-replay
PYTHONPATH=src python3 -m calciner_coal_scale.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

宿主机映射端口为 `18371 -> 8000`，默认健康检查端点为 `GET /healthz`。

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18371` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18371/healthz
docker compose down --remove-orphans -v
```
