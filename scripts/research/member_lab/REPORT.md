# member-lab 研究报告：新成员预报器（local GBM v2 / 形状×水平成员）

窗口：2026-11-24。代码：`scripts/research/member_lab/`；预测 npz：`results/research/member_lab/preds/`；
主表 JSON：`results/research/member_lab/final_table.json`。
管辖：只写 `scripts/research/member_lab/**` 与 `results/research/member_lab/**`；未改 src/、configs/、panel。

> **生产采纳状态（Lead 决策 2026-11-24 17:16，最终）**：
> - **15min / 24h：本轮生产未采纳**。判定依据是**集成风险与时间线**（新 local 模型类需要
>   `state_dict/from_state`、config 工厂、训练接线，回归风险高，且当前要保正式 August run 与文档交付）；
>   收益已在本报告 quantize 完整（dev 五窗 Δ 均值 +0.234 / +0.197pp、最差窗 +0.043 / +0.031pp，
>   August 15min +0.213、24h −0.025 基本持平），登记为**下一轮首选增量**（future work，§9）。
> - 4h、3d：**不采纳**（dev 最差窗回退 & August 反向，见 §0/§4；3d 形状下限不可靠下降见 §6.2）。
> - 结论可直接复用；若下一轮接入，按 §7 的 per-horizon local 替换方案实施即可，`hdsf.py` 无需改。

---

## 0. 结论速览（TL;DR）

**采纳结论（按 Lead 验收口径：dev_w1..w5 五窗、equal3 替换 local 槽位、dev 均值提升>0 且最差窗口回退≤0.05pp）：**
| 跨度 | 候选成员 | dev 单独 MAPE 均值 | equal3 生产均值 | equal3'（换新成员）均值 | **Δ 均值** | **Δ 最差窗** | 4th-member 协议 Δ均值/最差 | dev 判定 | August Δ（仅诊断） |
|---|---|---|---|---|---|---|---|---|---|
| **15min** | `anchor`（最近观测锚+GBM delta） | 2.836 | 2.922 | 2.688 | **+0.234** | **+0.043** | +0.193 / +0.027 | **dev 通过**（本轮不并入生产，§状态） | +0.213（同向） |
| 4h | `anchor` | 5.845 | 4.960 | 4.980 | −0.020 | −0.255 | +0.040 / −0.177 | 不通过 → **不采纳** | +0.052 |
| **24h** | `profile_hybrid`（level=mix_ref_last1_50） | 9.017 | 8.951 | 8.754 | **+0.197** | **+0.031** | +0.196 / +0.117 | **dev 通过**（本轮不并入生产，§状态） | −0.025（基本持平） |
| 3d | `profile_hybrid` lite（同上 level） | 12.659 | 13.062 | 12.889 | +0.173 | **−0.100** | +0.283 / +0.019 | 不通过（最差窗回退）→ **不采纳** | −0.492（反向） |

- 下一轮接入建议（**本轮生产未采纳**，见文首状态）：**只把 15min 与 24h 的 local 槽位替换为新成员**
  （成员数不变，`hdsf.py` 无需改）；4h/3d 保留现有 `TreeModel`(hdsf_local)。4h/3d 若加第 4 成员：4h 不通过；
  3d 在 dev 上通过 4way 协议（+0.283/+0.019）但 August 反向（−0.291）且需改 `hdsf.py` 成员维数 → **不建议**。
- **3d 形状下限**：dev 上替换后 equal3' 的 oracle-shape 由 8.188 降到 7.764（−0.42pp），但 August 由 5.791 升到
  6.180（+0.39pp，更差）→ **不能可靠降低 3d 形状下限**，3d 硬瓶颈（main_equal shape-oracle 5.72）依旧存在。
  24h 同理：形状下限几乎不变（dev 5.686→5.664），提升主要来自水平/多样性而非形状。

**最重要的负面结论（本报告核心）**：**自由形式 GBM 的水平/趋势校正在新窗口不可迁移**。训练期目标几乎无偏
（均值 −0.003），但 August 应用时 pred/actual 窗口均值比 = 0.923，standalone 24h 9.81（ref-flat 6.79）；
伪测试逐周比值 0.95/1.12/0.91/0.95。→ 本地树必须**结构上水平中性**（只学形状/相对量），水平锚定在因果估计上。
这与 Lead 的"验证期偏差校正反向"、"因果多起报平均有害"一致。

**规格级负面结论**：672 点上下文（7 天少最末点）下，**"最近 k=2/3/4 周同 weekday 稳健剖面"几何上不可实现**
（需 13–27 天历史）。可用的最强"周剖面" = 7 天前同 weekday+同 slot 单样本 × 水平比（August standalone 9.1–10.8，
明显差）；可行的"日剖面" = d=1..6 同 slot / 各自日块均值的稳健均值 × ref（August standalone 6.78–8.25），
但在 dev/August 混合中都没有稳定超过 hdsf_local 的贡献（§3）。

---

## 1. 协议与因果边界

- 数据：`data/processed/standard_inputs/seren/power.parquet`，15min 网格 2023-05-14 16:00 → 2023-08-09 15:45 UTC，
  8352 点，8186 有限（0.980）。缺失段：起始 57 点、06-15 20:00×2、06-16 14:00×11、**2023-07-11 16:00 整 24h（96 点）**。
- 上下文：672 点，最新点在前 `h[s]=power[origin-(s+1)*15min]`；目标 lead j → 同 slot d 天前样本 `h[96d-1-j]`；
  d=1 仅 j≤95，d=2 覆盖 j≤191，d=3 覆盖 j≤287，d=4..7 始终可用。
- 评估：官方 MAPE（valid & |actual|>1.0kW；100*mean(|a−p|/|a|)，全部 (origin,lead)）。
- 窗口：dev_w1..w5 train_end = 06-19/06-26/07-03/07-10/07-17；August = 07-24。每窗口独立拟合，标签严格 < cutoff。
  **结构/超参/level 策略全部只在 dev_w1..w5 上选；August 只作一次性诊断**（本报告所有 August 数字均在写完结论后读取）。
- 对照定义（ver 2，按 Lead 2026-11-24 16:59 架构决策：生产主融合 = equal3 =
  `mean(chronos2, tirex2, hdsf_local)` = panel 成员 `hdsf_equal_weights`，已验证与 `mean(chron,tirex,local)` 一致）：
  - **equal3（生产基座）** = `hdsf_equal_weights`（= chron+tirex+hdsf_local）；
  - **equal3'（替换协议）** = `mean(chronos2, tirex2, 新成员)`；
  - **Δ = equal3 − equal3'**（正 = 新成员更好）；
  - **4th-member 协议** = `hdsf_equal − hdsf_equal_4way`，其中 `hdsf_equal_4way = (3*hdsf_equal + 新成员)/4`；
  - 辅助：`main_equal`=(chron+tirex)/2、`half_main`=(main_equal+新成员)/2、`hdsf_style_mine`（panel 反解 mix 的近似）。
- 验收：dev 五窗 Δ 均值 > 0 **且** 最差窗 Δ ≥ −0.05pp。

## 2. 方法

### 2.1 `profile_hybrid` / 模式 A = `anchor`（15min；4h 试验后淘汰）
- 锚 = `last_observed`（最近 15min 值）；目标 `(y−anchor)/max(|anchor|,1)`；权重 `|anchor|/|y|`（MAPE 权重）。
- 特征 69 维（t=origin 可知量）：32 origin 级（lev96/192/288/672 比、7 日块比、块变化/斜率/p90、最近观测比、
  std/range、日段均值、有限比例/age）+ 23 lead 级（7 个同 slot 形状/原始比、形状均值/std、lead、slot sin/cos、
  dow sin/cos、is_weekend）+ 14 enrich。LightGBM `regression_l1`，num_leaves 15 / min_data 150 / lr 0.05 /
  240 轮 / num_threads 4 / max_pairs 280k。
- 预测 `anchor*(1+clip(pred,−0.95,4))`；无水平中性化（短跨度水平由锚决定）。

### 2.2 `profile_hybrid` / 模式 B = `hyb_neutral`（24h/3d）
- 水平锚 `ref = 0.5*(近96点均值 + 672点均值)`（≈ Lead probe4 的 blend_last7_0.5，纯因果）。
- 形状基线 `base = ref * mean_d( h[96d−1−lead] / blk[d−1] )`（d=1..7 可用同 slot 样本的相对形状均值）。
- 目标 `y/base − 1`，权重 `clip(base/|y|,0.25,4)`，同一 LightGBM 配置；预测 `base*(1+clip(pred))`。
- **水平中性化**：逐 origin `pred *= level / mean_leads(pred)`，`level` 为 `level_mode`（见 §2.3）。水平误差此后
  只等于水平锚误差，模型只贡献形状。
- **level_mode 是成员参数**（因果选择，dev 五窗选）：`ref`、`last1`、`lev96/288/672`、
  `mix_ref_last1_50/25/75`、`mix_ref_last1_lev96`。24h 选 `mix_ref_last1_50`（= 0.5*ref+0.5*last1）；
  3d 同 level 在 dev 上最好但未过最差窗门槛。

### 2.3 训练免费形状成员（`explore_simple.py`，参照系）
`prof6_blend`/`prof4_7_blend`（日剖面 d=1..6 / d=4..7 × ref）、`seasonal7`（7 天前同 slot 原值）、
`weekday7_{level}`（7 天前同 slot / 其日块均值 × level）、`shapeblend_*`（两种形状混合）。
August standalone：prof6_blend 6.78/6.93/7.29/8.25（15min/4h/24h/3d）；seasonal7 9.1–10.8。

## 3. 负面结果与失败尝试（供后续避免重复）

1. **自由 GBM 水平/趋势校正不迁移（决定性）**：见 §0；standalone August 24h 9.81 vs ref-flat 6.79。
   根因：树学到了"历史水平→未来窗口均值"的 mean-reversion，新 regime 方向反了；特征分布漂移
   （std672_lev672 训练 0.135 vs Aug 0.090）与 PDP 全负是佐证，但**不是实现 bug**。
2. **4h `anchor` 不通过**：Δ 均值 −0.020（w3 −0.105、w4 −0.255）→ 4h 保留现有 local。
   4th-member 协议同样不通过（+0.040/−0.177）。
3. **3d 替换协议不通过**：lite 预算下 Δ 均值 +0.173 但 w5 −0.100；full 预算 dev_w1 单窗 Δ=+2.14（见 §5），
   说明收益随窗口/预算波动大，August 反向 −0.492。3d 4th-member 协议 dev 过线（+0.283/+0.019）但 August
   −0.291，且需改 hdsf.py 维数 → 不建议。
4. **"k=2/3/4 周同 weekday 稳健剖面"规格级不可行**（672 上下文需 13–27 天历史）。若要做，需 context_points≥2016，
   会影响全部成员与运行时预算，需 Lead 决策。
5. **pooled/节点池预训练变体未进决赛**：pooled/pooled_rec/pooled_log 在 CPU 竞争下训练成本高且未显示优势
   （节点池 247 条 × 6751 点，仅训练期数据，尊重各窗口 cutoff）。本次最终候选**不依赖节点池**。
6. 训练免费形状成员作为新成员**没有稳定混合收益**：24h 打平，3d August 微弱正贡献（≈ −0.18pp），
   15min/4h 略伤混合；因此不作为推荐成员。
7. 早期 full-budget 3d 训练在 CPU 争用下单窗 425s，无法在预算内完成 5 窗；改用 `hyb_lite`（100k pairs/140 轮）
   完成 5 窗。**24h/15min 是 full 预算；3d 是 lite 预算**，已在表中注明，不影响判定方向（lite dev_w1 Δ=+0.555
   vs full 单窗 Δ=+2.14，同号）。

## 4. 主表（验收，`final_tables.py` 生成；完整版见 `final_table.md`）

生产基座 equal3 = `hdsf_equal_weights`；equal3' = `mean(chronos2, tirex2, 新成员)`；Δ = 基座 − 候选（正=更好）。

### 4.1 15min — `anchor`（PASS）
| window | member | equal3 基座 | equal3' | Δ | half_main | d_halfmain | d_hdsf_style |
|---|---|---|---|---|---|---|---|
| dev_w1 | 3.433 | 3.575 | 3.264 | **+0.311** | 3.178 | +0.476 | +0.313 |
| dev_w2 | 2.298 | 2.859 | 2.497 | **+0.362** | 2.350 | +0.571 | +0.359 |
| dev_w3 | 2.990 | 2.447 | 2.404 | **+0.043** | 2.463 | −0.009 | +0.067 |
| dev_w4 | 2.678 | 2.408 | 2.302 | **+0.106** | 2.329 | +0.107 | +0.040 |
| dev_w5 | 2.781 | 3.318 | 2.974 | **+0.344** | 2.840 | +0.527 | +0.282 |
| August（诊断） | 2.409 | 2.589 | 2.376 | +0.213 | 2.319 | +0.311 | +0.210 |
| **dev 均值** | 2.836 | 2.922 | 2.688 | **+0.234** | | | |
| **dev 最差** | | | | **+0.043** | | | |

### 4.2 4h — `anchor`（FAIL → 不采纳）
| window | member | equal3 基座 | equal3' | Δ |
|---|---|---|---|---|
| dev_w1 | 5.357 | 5.094 | 5.015 | +0.079 |
| dev_w2 | 5.919 | 5.061 | 5.003 | +0.058 |
| dev_w3 | 5.104 | 4.256 | 4.361 | **−0.105** |
| dev_w4 | 6.056 | 3.939 | 4.193 | **−0.255** |
| dev_w5 | 6.792 | 6.450 | 6.327 | +0.123 |
| August（诊断） | 5.182 | 4.318 | 4.266 | +0.052 |
| **dev 均值 / 最差** | 5.845 | 4.960 | 4.980 | **−0.020 / −0.255** |

### 4.3 24h — `hyb_neutral`（`level_mode=mix_ref_last1_50`，PASS）
| window | member | equal3 基座 | equal3' | Δ | half_main | d_halfmain | d_hdsf_style |
|---|---|---|---|---|---|---|---|
| dev_w1 | 8.929 | 8.888 | 8.721 | **+0.167** | 8.707 | +0.199 | −（panel 缺 hdsf_with_local）|
| dev_w2 | 10.509 | 10.313 | 10.042 | **+0.271** | 10.014 | +0.413 | +0.040 |
| dev_w3 | 7.418 | 7.529 | 7.187 | **+0.341** | 7.184 | +0.130 | +0.008 |
| dev_w4 | 7.422 | 7.201 | 7.170 | **+0.031** | 7.159 | +0.234 | +0.060 |
| dev_w5 | 10.808 | 10.827 | 10.651 | **+0.175** | 10.633 | +0.190 | +0.119 |
| August（诊断） | 6.907 | 6.168 | 6.194 | −0.025 | 6.296 | −0.129 | +0.090 |
| **dev 均值 / 最差** | 9.017 | 8.951 | 8.754 | **+0.197 / +0.031** | | | |

### 4.4 3d — `hyb_lite`（`level_mode=mix_ref_last1_50`，FAIL → 不采纳）
| window | member | equal3 基座 | equal3' | Δ | half_main | d_halfmain |
|---|---|---|---|---|---|---|
| dev_w1 | 11.632 | 11.421 | 10.865 | **+0.555** | 10.929 | +0.147 |
| dev_w2 | 18.336 | 19.816 | 19.814 | +0.002 | 19.349 | +1.553 |
| dev_w3 | 11.779 | 12.081 | 11.995 | +0.086 | 11.890 | +0.419 |
| dev_w4 | 8.749 | 9.711 | 9.391 | **+0.319** | 9.095 | +1.127 |
| dev_w5 | 12.799 | 12.281 | 12.382 | **−0.100** | 12.410 | +0.060 |
| August（诊断） | 8.721 | 6.747 | 7.239 | −0.492 | 7.495 | −0.539 |
| **dev 均值 / 最差** | 12.659 | 13.062 | 12.889 | **+0.173 / −0.100** | | |

注：3d 使用 lite 训练预算（100k pairs / 140 轮）；full 预算仅完成 dev_w1（见 §3.7）。

### 4.5 4th-member 协议（加为第 4 成员，`hdsf_equal` vs `hdsf_equal_4way`）
| 跨度 | dev 均值 Δ | dev 最差 Δ | August Δ（诊断） | 判定 |
|---|---|---|---|---|
| 15min | +0.193 | +0.027 | +0.176 | dev 通过，但弱于替换协议（+0.234/+0.043）且要多一维 |
| 4h | +0.040 | −0.177 | +0.057 | 不通过 |
| 24h | +0.196 | +0.117 | −0.034 | dev 通过，收益与替换协议相同（+0.197），无必要扩维 |
| 3d | +0.283 | +0.019 | −0.291 | dev 通过但 August 反向、需改 hdsf.py → 不建议 |

## 5. August 一次性诊断（最终确认；未参与任何结构/超参/level 选择）

| 跨度 | 成员单独 | equal3 基座 | equal3'（替换） | Δ（替换） | 4th-member Δ | 诊断解读 |
|---|---|---|---|---|---|---|
| 15min | 2.409 | 2.589 | 2.376 | **+0.213** | +0.176 | 同向支持（dev 与 August 方向一致） |
| 4h | 5.182 | 4.318 | 4.266 | +0.052 | +0.057 | 幅度小，dev 已判不通过 |
| 24h | 6.907 | 6.168 | 6.194 | −0.025 | −0.034 | 基本持平（dev +0.197 显著；August 不反向恶化） |
| 3d | 8.721 | 6.747 | 7.239 | −0.492 | −0.291 | 反向，支持"3d 不采纳" |

注：August（2023-08-01→08-09，native stride 1）只读取一次作为最终确认；所有选参均来自 dev_w1..w5。
24h 在 August 上略负（−0.025≈噪声级），15min 在 August 上同向为正（+0.213），因此 15min 是最有把握的下一轮增量。

### 5.1 level_mode 选择（dev 五窗；因果，24h）

| level_mode | member dev 均值 | Δ 均值 | Δ 最差 | dev level MAPE | August member | August Δ |
|---|---|---|---|---|---|---|
| ref | 10.477 | +0.039 | −0.410 | 8.27 | 7.144 | −0.038 |
| last1 | 9.649 | +0.106 | −0.222 | 7.37 | 7.846 | −0.183 |
| lev96 | 10.099 | +0.021 | −0.299 | 7.84 | 7.845 | −0.240 |
| lev288 | 11.989 | −0.336 | −0.910 | 9.99 | 7.404 | −0.128 |
| lev672 | 13.108 | −0.386 | −1.871 | 11.08 | 6.946 | +0.090 |
| **mix_ref_last1_50** | **9.017** | **+0.197** | **+0.031** | **6.62** | 6.907 | −0.025 |
| mix_ref_last1_25 | 9.523 | +0.147 | −0.015 | 7.22 | 6.868 | −0.010 |
| mix_ref_last1_75 | 9.050 | +0.185 | −0.070 | 6.66 | 7.245 | −0.083 |
| mix_ref_last1_lev96 | 9.111 | +0.176 | +0.030 | 6.71 | 7.056 | −0.072 |

要点：dev_w2/w5 这类波动周，ref-flat 水平很差（level MAPE 8.27 均值，w2 更高），用 0.5*ref+0.5*last1
对冲 regime；单一水平估计都不稳（level 本身是 regime-dependent，与 level-lab 结论一致）。
这一水平策略是**成员参数**，不需要外部模块，推理时纯因果。

## 6. 形状 / 水平分解（`shape_probe.py`；oracle_shape = 真实窗口水平 × 预测形状的 MAPE = 形状下限）

### 6.1 24h
| blend | dev MAPE | dev shape | dev oracle_shape | August MAPE | August shape | August oracle_shape |
|---|---|---|---|---|---|---|
| main_equal | 8.973 | 5.579 | 5.753 | 6.167 | 4.506 | 4.508 |
| equal3 基座 | 8.951 | 5.511 | 5.686 | 6.168 | 4.507 | 4.510 |
| **equal3'（新成员）** | **8.754** | 5.490 | 5.664 | 6.194 | 4.644 | 4.649 |
| equal3_4way | 8.756 | 5.467 | 5.642 | 6.202 | 4.617 | 4.622 |
| member 本身 | 9.017 | 5.866 | 6.040 | 6.907 | 5.499 | 5.509 |
| hdsf_local | 9.560 | 5.557 | 5.733 | 6.609 | 4.690 | 4.696 |

→ 24h 提升不是"形状更低"（下限几乎不变 5.686→5.664），而是水平估计 + 误差多样性（成员水平策略 mix_ref_last1_50
在 dev 周明显优于 hdsf_local 的 672 均值水平）。

### 6.2 3d（Lead 唯一架构问题：能否降低 3d 形状下限）
| blend | dev MAPE | dev shape | dev oracle_shape | August MAPE | August shape | August oracle_shape |
|---|---|---|---|---|---|---|
| main_equal | 13.396 | 8.023 | 8.275 | 6.956 | 5.738 | **5.720**（复核值，与 Lead 一致）|
| equal3 基座 | 13.062 | 7.938 | 8.188 | 6.747 | 5.807 | 5.791 |
| **equal3'（新成员）** | 12.889 | 7.516 | **7.764** | 7.239 | 6.200 | 6.180 |
| equal3_4way | 12.779 | 7.613 | 7.861 | 7.038 | 6.157 | 6.139 |
| member 本身 | 12.659 | 7.672 | 7.915 | 8.721 | 8.078 | 8.064 |
| hdsf_local | 13.988 | 8.434 | 8.680 | 7.025 | 6.142 | 6.127 |

**负面证据（单独列示，重要，供架构决策引用）**：
- **本成员不能可靠降低 3d 形状下限。** dev 五窗上 equal3' 的 3d oracle-shape 由 8.188 降到 7.764（−0.42pp），
  但 **August 由 5.791 升到 6.180（+0.39pp，更差）**，且 dev 内窗口间不稳（w2 打平 +0.002、w5 更差 −0.100）。
  即：dev 上的形状下限改善不可迁移到 August，**不构成改架构（第 4 成员 / 新 local kind）的理由**。
- 3d 的硬瓶颈仍是水平估计（dev level MAPE 10.74，August 4.05）+ 形状；要可靠降 3d，需要更稳的水平/regime 建模，
  而不是继续换形状成员（本线已证明训练免费形状成员与 profile 形状成员的 3d 形状均不优于现有 equal3 基座）。
- 24h 同理：替换后形状下限几乎不变（dev 5.686→5.664，August 4.510→4.649），提升来自水平策略与误差多样性。

## 7. 集成 spec（新 kind `profile_hybrid`）

> 目标：**按跨度分别替换 local 槽位**——15min 与 24h 用新成员，4h/3d 继续用现有 `TreeModel`。
> 成员数不变（foundation 2 + local 1），`hdsf.py` 的 `HDSFWeights` 维数 / `fit_hsdf` / 校验**不需要改**。
> 若未来要加第 4 成员见 §7.6。
> **本轮状态：未并入生产**（Lead 2026-11-24 17:16 决策：集成风险/时间线；收益已量化，下一轮首选增量，见 §9）。

### 7.1 生产候选类签名（建议放 `src/prediction/backends.py`，紧跟 `TreeModel`）

```python
class ProfileHybridModel:
    """Causal history-only member: structural baseline (profile x causal level;
    or last-observed anchor) + LightGBM residual on shape/relative target, with
    the level kept OUT of the learned part (structurally level-neutral).

    Dependencies: numpy + lightgbm only (same as existing TreeModel; no new deps).

    kind = "profile_hybrid"

    __init__(self,
             mode: str = "anchor",            # "anchor" | "level_blend"
             level_mode: str = "mix_ref_last1_50",  # only for mode="level_blend"
             level_neutral: bool = False,     # True -> force window mean to level
             tree_params: dict | None = None,
             seed: int = 20261030,
             threshold_kw: float = 1.0,
             context_points: int = 672,
             max_pairs: int = 180000,
             target_clip: tuple[float, float] = (-0.95, 4.0),
             enriched: bool = True)

    # ---- causal feature machinery (pure numpy; no dependency on
    #      tabular.history_features / the 672-point summary pipeline) ----------
    def summary(self, inputs) -> np.ndarray          # [B, F0] origin-level features
    def design(self, inputs) -> np.ndarray           # [B*H, F0+F1+5] incl. known lead/slot/dow
    def level(self, inputs) -> np.ndarray            # [B] causal level anchor (mode="level_blend")
    def baseline(self, inputs) -> np.ndarray         # [B, H] structural baseline
    # ---- training ----------------------------------------------------------
    def fit(self, batch) -> "ProfileHybridModel"     # ForecastBatch (pooled origins, lead sampling)
    def fit_compact(self, data, max_pairs=180000)    # dict-based path, mirrors TreeModel.fit_compact
    def fit_batches(self, batches) -> "ProfileHybridModel"  # accumulate -> fit_compact (training.py hook)
    # ---- inference ---------------------------------------------------------
    def predict(self, inputs) -> np.ndarray          # [B, H] finite/nonneg; base*(1+clip(pred))
    def risk(self, inputs) -> np.ndarray             # zeros((B, H))  (no jump gate)
    # ---- persistence -------------------------------------------------------
    def state_dict(self) -> dict                     # JSON-safe (kind/params/booster str/feature_names/fit_audit)
    @classmethod
    def from_state(cls, state) -> "ProfileHybridModel"
```

- `predict` 之后若 `level_neutral`：`pred *= level(inputs)[:,None] / nanmean_leads(pred)[:,None]`。
- 接口与现有 `TreeModel` 的 local 槽位消费面（`summary/design/predict/risk/state_dict/from_state/fit_compact`）
  完全兼容，训练器只需换工厂 + fit 调用（§7.2），不需要改 `hdsf.py`/推理路径。
- 参数字典可直接由 YAML 子键构造，**全部超参见 §7.3**；唯一"训练态"是 LightGBM booster 文本（bundle JSON 字符串）。
- 不依赖节点池（本次候选只用 cluster 主序列 + 672 点历史）。

### 7.2 `src/prediction/training.py` 改动点（全部在 src/prediction 内）
1. `_new_tree` 旁新增工厂（按 horizon 选 kind）：
   ```python
   def _new_local(self, horizon: str):
       cfg = self.config
       spec = dict(cfg.auxiliary.get('local_model', {}))
       if horizon in set(spec.get('profile_hybrid_horizons', [])):
           ph = dict(spec.get('profile_hybrid', {}))
           ph.setdefault('tree_params', cfg.auxiliary.get('tree', {}))
           ph.setdefault('threshold_kw', cfg.mape_threshold_kw)
           return ProfileHybridModel(seed=cfg.seed, context_points=cfg.context_points, **ph)
       return self._new_tree(())          # existing TreeModel for 4h/3d
   ```
2. `fit()`：`local = self._new_local(horizon) if cfg.main_fusion in ('hdsf','hdsf_equal') else None`；
   若是 `ProfileHybridModel` 用 `local.fit_batches(batches)`（不再走 `_summarize` 的 `hdsf_local` summary）；
   否则保留现有 `local.fit_compact({...})` 路径。
3. `self._hdsf_training[horizon] = (local, cutoff)` 不变；`build()` 用 `state_dict/from_state` 持久化（自动）。
   `restore_model(state)` 增加 `if state.get("kind") == "profile_hybrid": return ProfileHybridModel.from_state(state)`。
4. `src/prediction/method.py` 的 HDSF 状态校验（当前要求 `local.kind != 'lightgbm' or local.params['features']`）
   放宽为 `local.kind not in ('lightgbm', 'profile_hybrid')`。

### 7.3 config 键（`auxiliary` 段新增；不改已有键）
```yaml
auxiliary:
  local_model:
    profile_hybrid_horizons: [15min, 24h]     # 4h/3d 继续用 TreeModel
    profile_hybrid:
      mode: anchor                 # 15min: "anchor"; 24h: "level_blend"
      level_mode: mix_ref_last1_50 # 24h 生效
      level_neutral: true          # 24h 生效；15min 用 false
      enriched: true
      max_pairs: 180000
      tree_params: {num_leaves: 15, min_data_in_leaf: 150, learning_rate: 0.05,
                    num_boost_round: 240, feature_fraction: 0.75,
                    bagging_fraction: 0.9, bagging_freq: 1, lambda_l2: 20}
  # 按跨度的差异（anchor vs level_blend）建议在训练期用
  #   auxiliary.local_model.profile_hybrid_by_horizon: {15min: {...}, 24h: {...}}
  # 或在 _new_local(horizon) 内合并（实现 3~5 行）。
```

### 7.4 bundle 状态字段（`state_dict()`/`from_state()`）
```json
{"kind": "profile_hybrid",
 "params": {"mode": "level_blend", "level_mode": "mix_ref_last1_50", "level_neutral": true,
            "enriched": true, "max_pairs": 180000, "seed": 20261030, "threshold_kw": 1.0,
            "context_points": 672, "tree_params": {"num_leaves": 15, "...": "..."}},
 "booster": "<lgb.Booster.model_to_string()>",
 "feature_names": ["lev96_ref", "...", "ss_shape_mean", "...", "lead", "utc_slot_sin", "..."],
 "fit_audit": {"origins": 0, "horizon": 96, "used_pairs": 0, "mode": "level_blend",
               "baseline": "profile7_x_level", "target": "delta_vs_baseline"}}
```
`metadata.json` 只加 `"new_member": {"horizons": ["15min","24h"], "kind": "profile_hybrid"}` 便于审计；
`sealed.json`/`contract.json` 结构不变（`total_power_kw` + `effective_weights.main>=0.5` 自动满足：
新成员在 `hdsf_equal` 中权重 1/3）。

### 7.5 预期收益（dev 五窗均值口径；August 仅诊断）
- 15min：equal3 → equal3' 8 窗均值 **+0.234**（worst **+0.043**，全窗口同向）；
- 24h：**+0.197**（worst **+0.031**，全窗口同向）；
- 4h/3d：不替换（保持现状）。
（若 Lead 只上 15min，收益 +0.234pp；只上 24h，+0.197pp；两者独立可叠加。）

### 7.6 若加第 4 成员（不推荐首版）
需改 `hdsf.py`：`HDSFWeights.with_local` 维数 M+1→M+2、`fit_hdsf` 的 `combined` 拼接、`predict(diagnostics)`
与 `method.py` 校验（约 30–50 行）。3d 用 4way 协议 dev 过线（+0.283/+0.019）但 August 反向（−0.291）；
15min/24h 收益与替换协议相同 → 首版优先替换 local 槽位。

### 7.7 可 import 参考实现与冒烟脚本（本轮已提供，下一轮可直接验证）

- `scripts/research/member_lab/profile_hybrid_ref.py`：`ProfileHybridModel`（kind=`profile_hybrid`，
  接口按 §7.1），内部复用同目录纯 numpy 特征函数（`common.py`/`gbm_v2.py`），仅依赖 numpy+lightgbm；
  支持 `fit_compact(power, index, cutoff_pos, horizon)`、`predict(power, index, panel_or_positions, horizon)`、
  `state_dict()/from_state()`（booster 以 `model_to_string()` 持久化，新增 bundle 字段见 §7.4）。
- `scripts/research/member_lab/smoke_ref.py`：最小冒烟（dev_w1 15min `anchor` + dev_w1 24h `level_blend`），
  验证 shape/有限非负/MAPE 合理 + state 往返一致；`--full` 可直接与 `preds/candB_anchor_*`、`preds/candA_hyb_neutral_*`
  已存 npz 做逐点一致性比对（最大绝对差 < 1e-3×均值）。
- 本轮实测（fast 预算，60k pairs/100 rounds）：anchor/15min/dev_w1 MAPE 3.393（full 报告值 3.433）、
  level_blend/24h/dev_w1 MAPE 8.980（full 报告值 8.929）、state 往返完全一致；**`--full` 预算 1:1 复现报告主表**：
  anchor/15min MAPE **3.433**、max|diff| vs `candB_anchor_dev_w1_15min.npz` = 3.0e-5（float32 精度级）；
  level_blend/24h MAPE **8.929**、max|diff| vs `candA_hyb_neutral_dev_w1_24h.npz` 按 level 重锚后 = 3.6e-5；
  两次 state 往返均逐点一致 → **SMOKE PASS**（fit 时间：CPU 争用下 205s/340s，空闲时 4s/46s）。
- 接入时命令：`.venv\Scripts\python.exe scripts/research/member_lab/smoke_ref.py`（约 1min）；
  若要 1:1 复现报告数字加 `--full`（约 3–6min，视 CPU 争用）。

## 8. 复现（全部命令在仓库根目录，PowerShell；`$env:PYTHONIOENCODING='utf-8'`）

```powershell
# 1) 数据/几何自检（panel 对齐、672 点上下文语义）
.venv\Scripts\python.exe scripts/research/member_lab/common.py

# 2) 训练免费形状成员（参照系，无拟合）
.venv\Scripts\python.exe scripts/research/member_lab/explore_simple.py
.venv\Scripts\python.exe scripts/research/member_lab/eval_simple.py --windows august,dev_w1

# 3) 候选成员训练 + 预测（每窗口独立、因果 cutoff；npz 写 results/research/member_lab/preds/）
#    15min（full budget）：
.venv\Scripts\python.exe scripts/research/member_lab/gbm_v2.py --per-window --tag candB `
    --variants anchor --horizons 15min --windows august,dev_w1,dev_w2,dev_w3,dev_w4,dev_w5
#    24h（full budget）：
.venv\Scripts\python.exe scripts/research/member_lab/gbm_v2.py --per-window --tag candA `
    --variants hyb_neutral --horizons 24h --windows august,dev_w1,dev_w2,dev_w3,dev_w4,dev_w5
#    3d（lite budget, CPU 争用时的可复现回落）：
.venv\Scripts\python.exe scripts/research/member_lab/gbm_v2.py --per-window --tag candD `
    --variants hyb_lite --horizons 3d --windows august,dev_w1,dev_w2,dev_w3,dev_w4,dev_w5
#    4h（失败试验，留档）：
.venv\Scripts\python.exe scripts/research/member_lab/gbm_v2.py --per-window --tag candB `
    --variants anchor --horizons 4h --windows august,dev_w1,dev_w2,dev_w3,dev_w4,dev_w5

# 4) 分解与 level 策略（dev 选参，August 仅诊断）
.venv\Scripts\python.exe scripts/research/member_lab/eval_report.py --tag candA --variant hyb_neutral --horizons 24h
.venv\Scripts\python.exe scripts/research/member_lab/level_variants.py --tag candA --variant hyb_neutral --horizons 24h
.venv\Scripts\python.exe scripts/research/member_lab/level_variants.py --tag candD --variant hyb_lite  --horizons 3d
.venv\Scripts\python.exe scripts/research/member_lab/shape_probe.py --tag candA --variant hyb_neutral --horizon 24h --level-mode mix_ref_last1_50
.venv\Scripts\python.exe scripts/research/member_lab/shape_probe.py --tag candD --variant hyb_lite --horizon 3d --level-mode mix_ref_last1_50

# 5) 最终验收表（equal3 替换协议 + 4th-member 协议；输出 final_table.md/json）
.venv\Scripts\python.exe scripts/research/member_lab/final_tables.py

# 6) 参考实现冒烟（本轮已 PASS；--full 可 1:1 复现 candB/candA npz）
.venv\Scripts\python.exe scripts/research/member_lab/smoke_ref.py
```

**3d full-budget 重跑（若下一轮要把 3d 结论从 lite 升级为 full；预计 30–40 分钟，需 CPU 空闲，
本报告的 3d 主表是 CPU 争用下的 lite 预算 `hyb_lite`，full 版本仅 dev_w1 跑过且 Δ=+2.14pp 方向更好但不可代表五窗）**：

```powershell
$env:PYTHONIOENCODING='utf-8'
.venv\Scripts\python.exe scripts/research/member_lab/gbm_v2.py --per-window --tag candA `
    --variants hyb_neutral --horizons 3d --windows august,dev_w1,dev_w2,dev_w3,dev_w4,dev_w5
.venv\Scripts\python.exe scripts/research/member_lab/level_variants.py --tag candA --variant hyb_neutral --horizons 3d
.venv\Scripts\python.exe scripts/research/member_lab/eval_report.py --tag candA --variant hyb_neutral --horizons 3d
# 然后改 final_tables.py 的 RECOMMENDED[3d] 为 ("candA","hyb_neutral","mix_ref_last1_50") 重跑 final_tables.py
```

产物索引：`preds/{tag}_{variant}_{window}_{horizon}.npz`、`{tag}_metrics.json`、`eval_*.json/.md`、
`levels_*.json/.md`、`shape_probe_*.json/.md`、`final_table.json/.md`。

## 9. Future work（本轮未并入生产；Lead 决策 2026-11-24 17:16）

**为什么本轮不并入**：15min/24h 的收益已在 dev 五窗与 August 上量化（+0.234/+0.197pp dev 均值，August
+0.213/−0.025），但它是**新的 local 模型类**：需要新增 `kind="profile_hybrid"`、`state_dict/from_state`、
config 工厂、训练接线与 `method.py` 校验放宽，回归面覆盖正式 August run 的 HDSF 装配，而当前时间线优先保
正式 run 与文档交付。→ **登记为"已量化、下一轮首选增量"**，而不是否定该方向。

下一轮接入清单（按性价比排序）：
1. **15min 单点接入优先**（收益最大、August 同向 +0.213、成员数不变、`hdsf.py` 零改动、fit 时间最短）；
   24h 次之（+0.197 dev / August −0.025 持平），可与水平策略一起验收。
2. 实现 `ProfileHybridModel`（§7.1）+ `training.py` 三处改动（§7.2）+ config 键（§7.3）+ bundle state（§7.4）；
   **不依赖节点池**（本报告所有结果均为 cluster 单序列训练；节点池 pooled 变体在 CPU 预算下不具竞争力，§3）。
3. 下一步验收协议：先跑 dev2 五窗（Lead 重新生成的 panel）验证 Δ 均值>0 且最差窗≥−0.05pp，再跑正式 August
   一次性确认；若 15min 单项通过再评估 24h。
4. 可复用的现成资产：`scripts/research/member_lab/profile_hybrid_ref.py`（**可 import 的
   `ProfileHybridModel`，已通过冒烟与 full 预算 1:1 复现**）、`smoke_ref.py`（最小 fit_compact/predict 冒烟，
   `--full` 与已存 npz 逐点比对）、`gbm_v2.py`（`assemble_training`/`fit_v2`/`predict_on_panel`）、
   `common.py`（全部特征函数，纯 numpy）。生产接入只需按 §7.1 把 `profile_hybrid_ref.py` 的类与特征函数
   内联进 `src/prediction/backends.py`（不依赖节点池、不依赖 member_lab 状态）。
