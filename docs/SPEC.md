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

### 1.4 极值煤质跨线仲裁契约 (`extreme_coal_guard`)
- `ExtremeCoalGuardPolicy`（全部阈值可由 `config/defaults.json` 的 `extreme_guard` 段覆盖）：`spike_z_threshold=4.5`、`isolate_z_threshold=8.0`、`transition_z_threshold=2.5`、`transition_min_run=3`、`corroborate_min_lines=1`、`corroboration_tolerance_ts=300`、`downweight_floor=0.10`、`uncorroborated_transition_factor=0.50`、`isolate_extreme_exp2=360`、`empty_bucket_min_run=3`、`empty_bucket_heat_ratio=0.02`、`quality_qnet_shift_log=0.08`、`quality_ash_moist_index=0.12`、`quality_hard_qnet_log=0.35`、`max_ash_pct=42`、`max_moisture_pct=22`、`min_robust_sigma=1.0`、`relative_robust_sigma_floor=0.03`、`neighbor_shift_min_samples=2`、`enable_cross_line=true`。
- 裁定标签（`GuardEvidenceItem.decision` / `CoalGuardReport.decision_counts`）：`normal`、`already_masked`、`downweight`、`isolate`、`accept_transition`、`empty_bucket_isolated`。
- 裁定规则（规范全集上的纯函数，内部按规范键排序）：
  1. 同一窑线规范序中长度 ≥ `empty_bucket_min_run` 的连续零贡献槽位（上游 `is_padding`/哨兵/非正权重，或热率 ≤ `empty_bucket_heat_ratio × 线内稳健中心` 的未打标涓流）判定为空斗成批灌入，成员置零并记 `empty_bucket_isolated`。
  2. 连续 ≥ `transition_min_run` 个样本满足固定锚点劣质煤特征（`features[0] <= -quality_qnet_shift_log`，即净热值相对标定底数下降约 8%，或 `features[3] >= quality_ash_moist_index`）或同向稳健偏移，构成 `RegimeTransition`；时间邻域内 ≥ `neighbor_shift_min_samples` 个邻线同向样本且邻线数 ≥ `corroborate_min_lines` 时 `corroborated=true`。
  3. 印证过渡 → `accept_transition`，权重因子 1.0 全量入主盘并登记过渡事件；未印证过渡 → `downweight`，因子 `uncorroborated_transition_factor`。
  4. 其余候选（线内/跨线稳健 z 超阈、`|exp2|` 超 `isolate_extreme_exp2`、或越过灰水/热值硬限）：严重且邻线无同向异常 → `isolate`（权重 0、`masked=True`）；否则 `downweight`，因子 `max(downweight_floor, spike_z_threshold/max(z_line,z_cross,spike_z_threshold))`。
- `CoalGuardReport.fingerprint`：对 `rule_version` 与规范序逐样本 `(canonical_key, decision, final_weight)` 做 SHA-256 取前 16 位；切分/乱序/分片/撤回/回滚后同一活跃分片全集的指纹必须一致。
- 证据落库表 `coal_guard_evidence`（逐样本决策、原/终权重、因子、双 z、邻线、过渡 id、指纹、锁修订）与 `coal_guard_ledger`（规则级指纹、计数、过渡 JSON）；每次 `commit_shard_batch`/`retract_shard`/`rollback_to_rule` 在同一 `BEGIN IMMEDIATE` 事务内按规则重建。

## 2. HTTP API 路由清单

- `GET /healthz` — 返回服务健康状态、当前 `rule_version` 与 `lock_rev`。
- `GET /routes` — 返回已注册 API 路由列表。
- `GET /api/v1/calciner/state` — 返回当前活跃标定规则、模型权重、累计热耗统计与检查点哈希。
- `GET /api/v1/calciner/parity` — 运行五态等价性核验并返回最大绝对偏差。
- `POST /api/v1/calciner/ingest` — 提交一个带 `idempotency_key` 与 `expected_lock_rev` 的窑线采样分片并更新回归参数。
- `POST /api/v1/calciner/retract` — 按 `idempotency_key` 撤回已提交的迟到分片并触发活跃分片确定性重算。
- `POST /api/v1/calciner/rules/rollback` — 回滚至目标 `rule_version` 并隔离高版本状态与缓存。
- `POST /api/v1/calciner/guard/arbitrate` — 对提交的采样分片执行接入/掩码/跨线 guard 仲裁（不落账），返回 `CoalGuardReport` JSON（决策计数、证据、过渡、线画像、指纹）。
- `GET /api/v1/calciner/guard/evidence` — 返回当前（或 `?rule_version=` 指定）规则在 WAL 中留存的逐样本仲裁证据。
- `GET /api/v1/calciner/ledger/reconcile` — 重跑 guard 并与 `coal_guard_ledger`/证据表/活跃检查点比对，返回 `consistent`、指纹与 `mismatches`。
- 其余未知路径一律返回 HTTP `404` 及标准 JSON 错误体；guard 规则混版返回 `422 {"error":"coal_guard_evaluation_failed"}`。

## 3. CLI 子命令规范

- `demo`：执行全流程演示并输出 JSON 汇总。
- `bench --items N`：执行规模探针并输出线性时间与峰值内存 JSON（含 guard 防护阶段）。
- `fault-replay`：回放极端尺度、大偏置、未来窗穿越、掩码污染、乱序分片、迟到撤回与规则回滚等故障用例（含 `extreme_coal_guard_cross_line_arbitration` 跨线仲裁/切分/台账用例）。
- `guard-replay`（别名 `guard`）：回放“局部极值尖峰隔离 + 邻线印证的劣质煤持续切入保留 + 成批空斗灌入隔绝”组合场景，输出仲裁报告、五切分指纹一致性、WAL 合批/切批哈希收敛、撤回收敛与台账对账结果；全部通过时退出码 0。
- `serve --host 0.0.0.0 --port 8000`：启动标准库 `ThreadingHTTPServer`。
