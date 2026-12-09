# 系统架构与数值稳定性设计

## 1. 模块分层与单向依赖拓扑

本工程采用八个物理隔离的子包按单向无环拓扑组织，跨子包交互仅通过公开门面 `contracts.py`、`service.py` 与 `__init__.py` 完成：

1. `kiln_feed_stream`（底层接入层）：校验多产线喂煤、生料喂料、分解炉出口温度等原始采样，过滤空值与因果时间截断点之后的未来样本，生成带停窑掩码标记的标准记录与微批切片。
2. `clinker_pad_mask`（尺度与掩码层）：依赖 `kiln_feed_stream.contracts`。将煤质净热值、灰分、水分与喂煤速率映射至标准熟料热耗空间；采用底数与十进制指数分离的浮点规范化方法覆盖极微小到极大热值尺度，防止乘除上下溢；对停窑填充位、空料斗哨兵与非正权重记录执行严格零贡献掩码，并对零方差平稳段提供分母下限保护。
3. `coal_heat_reducer`（归约层）：依赖 `clinker_pad_mask.contracts`。对跨窑线有效样本按规范主键 `(kiln_line_id, batch_seq, sample_ts, sample_id)` 排序后执行分片归约；通过高精度双倍尾数误差补偿累加与固定锚点中心化平方和合并，消除大偏置恒定热耗基底下的精度抵消，保证逐条、微批、合批、乱序与多窑线分片聚合结果严格一致。
4. `calciner_step_update`（模型更新层）：依赖 `coal_heat_reducer.contracts`。基于归约特征与残差计算熟料热耗岭回归梯度，按确定性键序汇聚梯度分片并执行范数裁剪及步长衰减更新，同时记录所属标定版本标记。
5. `ash_scale_fence`（异常与版本围栏层）：依赖 `clinker_pad_mask`、`coal_heat_reducer`、`calciner_step_update` 的公开契约。在灰分或水分剧烈波动时对产线权重做平滑衰减而不产生 `NaN/Inf`；在发生煤质标定规则换版或回滚时，拦截旧版本遗留的累积梯态与中间缓存。
6. `extreme_coal_guard`（极值煤质跨线仲裁层）：依赖 `clinker_pad_mask.contracts`。在规范记录全集上以确定性纯函数执行空斗成批隔绝、稳健 MAD/跨线共识 z、指数尺度与灰水硬限裁定，参照邻线工况把极值分别判为 `isolate`/`downweight`，并把“持续且邻线印证的劣质煤切入”判为 `accept_transition` 全量保留；逐样本产出 `GuardEvidenceItem`、`RegimeTransition` 与绑定决策/权重的 `CoalGuardReport.fingerprint`。同名短包 `coal_guard` 仅为再导出门面。
7. `cement_wal_ckpt`（持久化账本层）：依赖 `coal_heat_reducer`、`calciner_step_update`、`ash_scale_fence` 与 `extreme_coal_guard`。基于 SQLite `WAL` 日志模式管理标定规则表、提交账本表、撤回审计表、模型检查点表与 guard 证据/指纹表；通过 `BEGIN IMMEDIATE` 校验 `expected_lock_rev` 防止并发写覆盖，支持幂等键去重、迟到产线分片撤回后的全量活跃分片确定性重算（重算内统一执行 guard 仲裁并同事务刷新证据），以及跨模块标定规则回滚；`reconcile_guard_ledger` 提供下游台账重算对账。
8. `kiln_scale_probe`（核验与压测探针层）：依赖前述各层服务，验证五态执行一致性、guard 五种切分指纹一致性、WAL 合批/切批/撤回哈希收敛与 `O(N)` 内存与耗时线性扩展特征，并提供 `guard-replay` 对抗回放。

## 2. 跨模块版本回滚联动

当煤质化验室修订或回滚标定规则（`rule_version`）时：
- `cement_wal_ckpt` 在单一事务内切换活跃标定规则，将高版本或失效版本对应的提交分片与检查点隔离为 `ROLLED_BACK`，并更新锁修订号 `lock_rev`。
- `ash_scale_fence` 刷新当前允许通过的规则版本号，拒绝任何携带陈旧版本标签的梯度或统计分片并入。
- `calciner_step_update` 与 `clinker_pad_mask` 同步清空未落盘的临时累积态并重新载入目标版本的基准热值与灰水惩罚系数，确保回滚前后不发生跨版本残余污染。

## 3. 极值煤质防护与切分产出一致联动

针对“极值煤质尖峰 / 成批停窑空斗灌入 → 煤耗基准坍塌，叠加并发切批与回滚 → 下游参数与对账失真”的链路，防护被设计为账本重算 chokepoint 上的确定性纯函数，而不是每分片各自为政的启发式：

- **空斗隔绝**：`clinker_pad_mask` 先对 `is_padding`、哨兵、非正权重/流量做严格零贡献；`extreme_coal_guard` 再在每条窑线的规范序上识别长度达标的连续零槽位批次（含未打标但热率相对线内稳健中心低于 `empty_bucket_heat_ratio` 的涓流槽），整批判为 `empty_bucket_isolated` 并置零，杜绝成批空斗灌入把基准拉偏。
- **尖峰 vs 真实换煤过渡**：尖峰判定使用线内 MAD 稳健 z（带绝对与相对量级双下限，避免小样本 MAD=0 的 z 虚高）、跨窑线共识 z、`|exp2|` 指数硬门限与灰水/热值硬限；过渡识别使用标定规则固定锚点特征（`features[0]` 对数热值偏离、`features[3]` 灰水指数）上的连续游程。邻线时间邻域（`corroboration_tolerance_ts`，二分扫描）同向印证决定档位：单线、严重、邻线平稳 → 隔离；中度或邻线可见 → 确定性降权；持续游程且邻线印证 → 全量接受为 `accept_transition` 并登记 `RegimeTransition`。过度清退与放任染污主盘两个极端由此被同一套留据规则约束。
- **切分一致**：仲裁只消费评估窗的规范记录全集并自行按规范键排序，不依赖分片边界、到达顺序或批次大小。协调器 `ingest_shard` 提交掩码记录，`cement_wal_ckpt._recompute_active_rule_state` 在每次提交/撤回/回滚时对全部 `COMMITTED` 分片解码出的全集重新仲裁并据此归约/更新；因此同一逻辑窗无论单分片、哈希多分片、微批还是乱序接入，最终检查点 `state_hash` 与 guard 指纹必然相同（`kiln_scale_probe.verify_guard_split_parity` 与 `run_coal_guard_replay` 固化该性质）。
- **留据与台账校验**：仲裁证据与规则级指纹在同一 `BEGIN IMMEDIATE` 事务内按规则重建到 `coal_guard_evidence`/`coal_guard_ledger`；`reconcile_guard_ledger` 独立重算并比对指纹、证据行数与逐样本决策/终权重、检查点热统计 Decimal 串，供 `GET /api/v1/calciner/ledger/reconcile` 与 `coordinator.reconcile_ledger` 调用。
- **性能与内存**：guard 每轮一次规范排序加每线中位数排序，邻线探针仅在候选/过渡游程上做二分窗口扫描，整体 O(N log N) 时间、O(N) 额外内存；不引入第三方依赖，不复用大对象拷贝之外的缓存。现网 `bench` 口径（400 项）端到端约 50–60 ms、tracemalloc 峰值约 0.3 MiB；2000 项约 300 ms / 1.6 MiB，吞吐量随规模平稳，满足“窑炉防护耗时及峰值内存维持现网”。
