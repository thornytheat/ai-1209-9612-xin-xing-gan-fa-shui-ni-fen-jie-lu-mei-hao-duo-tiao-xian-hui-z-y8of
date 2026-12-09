# 领域契约与接口规范

## 1. 核心数据契约

### 1.1 窑线喂煤采样 (`KilnFeedSample`)
- `sample_id: str` — 采样唯一编号
- `kiln_line_id: str` — 窑线编号（如 `"K1"`, `"K2"`, `"K3"`）
- `batch_seq: int` — 窑线批次序号
- `sample_ts: int` — 采样时间（Unix 秒）
- `coal_flow_tph: float` — 分解炉喂煤量（吨/小时）
- `raw_meal_tph: float` — 生料喂料量（吨/小时）
- `qnet_ar_kj_kg: float` — 收到基低位发热量（kJ/kg）
- `ash_pct: float` — 灰分百分比 `[0, 100)`
- `moisture_pct: float` — 全水分百分比 `[0, 100)`
- `calciner_temp_c: float` — 分解炉出口温度（摄氏度）
- `sample_weight: float` — 采样权重；`<= 0` 或哨兵值视为无效
- `is_padding: bool` — 停窑/空料斗补齐槽位标记
- `rule_version: str` — 采样绑定的煤质标定规则版本

### 1.2 因果窗与掩码规则
- 任意归约计算必须指定 `window_cutoff_ts`；满足 `sample_ts > window_cutoff_ts` 的记录一律视为未来窗穿越样本予以剔除。
- 满足 `is_padding=True`、`sample_weight <= 0`、`coal_flow_tph <= 0`、`raw_meal_tph <= 0` 或命中哨兵值（`-9999.0`、`-999.0`、`-1.0`）的槽位，掩码权重强制置 `0.0`，不计入有效样本数、加权均值、中心化二阶矩与回归梯度。

### 1.3 标定规则与检查点状态
- `CalibrationRule`：`rule_version`, `base_qnet_kj_per_kg`, `ash_penalty_coeff`, `moisture_penalty_coeff`, `scale_multiplier`, `clinker_target_kcal_per_kg`。
- `KilnCheckpoint`：`ckpt_id`, `rule_version`, `lock_rev`, `step_index`, `weights`, `sample_count`, `total_weight`, `mean_heat`, `sum_sq_dev`, `state_hash`, `status`。

## 2. HTTP API 路由清单

- `GET /healthz` — 返回服务健康状态、当前 `rule_version` 与 `lock_rev`。
- `GET /routes` — 返回已注册 API 路由列表。
- `GET /api/v1/calciner/state` — 返回当前活跃标定规则、模型权重、累计热耗统计与检查点哈希。
- `GET /api/v1/calciner/parity` — 运行五态等价性核验并返回最大绝对偏差。
- `POST /api/v1/calciner/ingest` — 提交一个带 `idempotency_key` 与 `expected_lock_rev` 的窑线采样分片并更新回归参数。
- `POST /api/v1/calciner/retract` — 按 `idempotency_key` 撤回已提交的迟到分片并触发活跃分片确定性重算。
- `POST /api/v1/calciner/rules/rollback` — 回滚至目标 `rule_version` 并隔离高版本状态与缓存。
- 其余未知路径一律返回 HTTP `404` 及标准 JSON 错误体。

## 3. CLI 子命令规范

- `demo`：执行全流程演示并输出 JSON 汇总。
- `bench --items N`：执行规模探针并输出线性时间与峰值内存 JSON。
- `fault-replay`：回放极端尺度、大偏置、未来窗穿越、掩码污染、乱序分片、迟到撤回与规则回滚等故障用例。
- `serve --host 0.0.0.0 --port 8000`：启动标准库 `ThreadingHTTPServer`。
