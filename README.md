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
PYTHONPATH=src python3 -m calciner_coal_scale.cli guard-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m calciner_coal_scale.cli serve --host 0.0.0.0 --port 8000
```

## 工程结构

- `src/calciner_coal_scale/kiln_feed_stream/`：多窑线喂煤/生料批次接入、切分与停窑检修边界过滤、因果时间截断。
- `src/calciner_coal_scale/clinker_pad_mask/`：煤质净热值指数分离缩放、空料斗/检修零贡献掩码与平直喂料零方差保护。
- `src/calciner_coal_scale/coal_heat_reducer/`：跨窑线确定性规范键排序、高精度补偿累加及中心化二阶矩可结合归约。
- `src/calciner_coal_scale/calciner_step_update/`：熟料热耗线性回归梯度累积、范数裁剪与学习率步长衰减。
- `src/calciner_coal_scale/ash_scale_fence/`：高灰分/高水分煤质突变衰减门限与跨标定版本陈旧状态围栏。
- `src/calciner_coal_scale/extreme_coal_guard/`：极值煤质跨窑线仲裁——成批停窑空斗灌入连续槽位隔绝、稳健 z/指数尺度/灰水硬限的隔离或降权裁定、邻线工况印证下的劣质煤持续切入过渡保留（`accept_transition`），逐条留据并生成确定性指纹；同名短包 `coal_guard` 为兼容门面。
- `src/calciner_coal_scale/cement_wal_ckpt/`：SQLite WAL 模式窑线配方与标定版本账本、`BEGIN IMMEDIATE` 乐观锁、幂等重放、迟到分片撤回及版本回滚；在全量活跃分片确定性重算的同一事务内执行 guard 仲裁并落 `coal_guard_evidence`/`coal_guard_ledger` 证据表，支持台账重算对账。
- `src/calciner_coal_scale/kiln_scale_probe/`：逐条/微批/合批/乱序/多分片等价性核验、guard 五切分指纹一致性核验、线性内存耗时探针与含跨线仲裁/台账收敛的 `guard-replay` 对抗回放。
- `src/calciner_coal_scale/coordinator.py`、`http_api.py`、`cli.py`：全链路协调器、标准库 HTTP 接口与命令行入口。

## 极值煤质防护与切分一致性

- 仲裁是**规范记录全集上的纯函数**：内部按 `(kiln_line_id, batch_seq, sample_ts, sample_id)` 规范键排序，结论只依赖评估窗全集与策略，与逐条/微批/合批/乱序/哈希分片切分无关；五种切分的 guard 指纹与逐样本权重严格一致（`GET /api/v1/calciner/parity` 之外另有 guard 切分核验，`guard-replay` 会端到端验证）。
- 裁定矩阵：空斗连续槽位（含未打标涓流）→ `empty_bucket_isolated`（权重置 0）；单线极端且邻线无同向异常 → `isolate`（权重置 0）；中度偏离或邻线可见的尖峰 → `downweight`（确定性因子，下限可配）；持续劣质煤过渡且邻线同向印证 → `accept_transition`（全权重保留并登记 `RegimeTransition`），避免过度清退漏掉真实换煤。
- 证据随每次提交/撤回/回滚在同一 SQLite 事务内刷新；`GET /api/v1/calciner/guard/evidence` 查证据，`GET /api/v1/calciner/ledger/reconcile` 重算 guard 并比对指纹、逐样本决策/权重与检查点统计。
- 防护为单次/线性扫描（排序与邻域二分，O(N log N) 时间、O(N) 内存），`bench` 口径下 400 项约 50–60 ms、峰值追踪内存约 0.3 MiB，2000 项约 300 ms/1.6 MiB，耗时与峰值内存维持现网线性水平。

## 快速运行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m calciner_coal_scale.cli demo
PYTHONPATH=src python3 -m calciner_coal_scale.cli bench --items 500
PYTHONPATH=src python3 -m calciner_coal_scale.cli fault-replay
PYTHONPATH=src python3 -m calciner_coal_scale.cli guard-replay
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
