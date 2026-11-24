# 预测优化 v2/v3（含 v4 尝试与 round-3 结构探针）：HDSF + 辅助层的稳健化（2026-11-24）

本轮在统一预测接口（`src/prediction`）内优化 HDSF 与辅助层，目标是**有泛化性**地降低
15min / 4h / 24h / 3d 四个跨度的 MAPE，尽量压到 5% 以下。方法选择只用 5 个滚动 dev
窗口（2023-06-19 ~ 08-01 之前的周），August 测试窗口（08-01 16:00Z ~ 08-09 16:00Z）
只做**一次性确认**，不参与任何选型。所有结论可由 `results/research/**` 下的冻结产物复现。

> 版本说明：v2（§3、§4.1–4.4、run `20261124T094157Z_1683e3`）交付后，第二轮在同一 dev-only
> 纪律下重新选了 level 与辅助层超参（v3，§3 参数 + §4.6、run `20261124T104849Z_340fed`）。
> v3 **没有改代码**，只改配置参数；v2 的数字保留作为历史记录，生产配置已是 v3。
> 第三轮（§4.8）用生产语义重新网格 level/aux 并做了 dev 生产确认，增益只有 ~0.02pp 且有
> 窗口回退，**未采纳**；生产维持 v3。第三轮随后又做了三个更结构化的 dev-only 探针
> （§4.9：利用率水平、TimesFM 第 4 成员、1344 点长上下文），均未达到"dev 均值改善且
> 无窗口回退"的采纳线，**生产仍为 v3**。

## 1. 约束、接口与模块边界

- **数据/评估**：Seren cluster-IT 15 分钟总功率（target_scope=it，label_origin=component_sum，
  unit_verified=false），协议 train_end 2023-07-24、validation_end 08-01、test_end 08-09 16:00 UTC，
  延迟 15 分钟，历史 672 点，不能用未来信息；正式结论不称 facility 功率。
- **模型层边界**：`src/prediction/**` 只依赖 `src/data/contracts.py` 与 `src/utils.py`，不得导入
  standardized / evaluation / scripts。数据加载、切分、评分、报告都在模型层之外。
- **公开 API 不变**：`ModelConfig, ModelInput, ModelOutput, SupervisedBatch, PowerModelTrainer,
  PowerForecaster`。主路径（纯历史功率）必须始终独立输出完整预测；辅助层只能在主预测之后校正；
  缺失字段用 mask 表达；`ModelOutput.effective_weights['main'] >= 0.5`。
- **模型层不得读取标签做推理**：本轮新增的 level 校正只读历史功率与目标时间索引；辅助权重在
  v2 中固定，不读验证标签。

## 2. 为什么改：现状诊断

原生产方法（run `20261123T082136Z_669de9`）在单个验证周上拟合 HDSF 分段权重/混合系数，并在
验证周上枚举辅助字段子集与总权重。结果表明这种“单周拟合”跨周方差不小：

| 指标（August native，832/817/737/545 起点） | 15min | 4h | 24h | 3d |
|---|---|---|---|---|
| main_equal（Chronos-2 + TiRex-2 等权） | 2.6305 | 4.3414 | 6.1668 | 6.9563 |
| fitted HDSF（含本地树，生产旧方法） | 2.5856 | 4.4025 | 6.2805 | 6.7977 |
| equal3 = mean(Chronos-2, TiRex-2, hdsf_local) | **2.5893** | **4.3180** | **6.1684** | **6.7467** |
| 旧生产 standard_power（HDSF + 验证选辅助） | 2.5709 | 4.3753 | 6.2805 | 6.4821 |

- fitted HDSF 在验证周上优于等权，但 August 上 4h / 24h 反而不如 hdsf_equal（等权含本地树），
  说明 CV 混合系数与分段权重在单个 7 天验证周上过拟合。fusion-lab 用独立离线性复现（`repro.json`）
  证实 HDSF 的冻结状态与工厂训练逐位一致，排除了实现误差。
- 5 个 dev 窗口均值（`probe6`）上 fitted HDSF 与 equal3 基本持平（15min 2.9203 vs 2.9216、
  4h 4.9801 vs 4.9598、24h 8.9472 vs 8.9514），3d 明显更差（13.4949 vs 13.0621）。
  ⇒ **单周拟合带来的收益不能跨窗复现，等权成员融合是方差更小的基座。**
- 辅助层同样：在 equal3 基座上用生产 in-sample 选字段/α，4h August 出现符号反转、24h dev 均值
  +0.0669（最差窗 +0.2212）、3d 最差窗 +0.6638；固定小 α 更稳（fusion-lab `aux_robust.json`）。
- 误差结构（`probe1/probe3`）：24h/3d 的主要误差来自**每个起报的窗口水平**与**夜间形状**
  （23–01 点最差，24h 23 点 8.27%、3d 0 点 9.98%）；用 oracle 逐起报水平重标后 24h 可到 4.32、
  3d 仍 5.59 ⇒ level 是长跨度最大杠杆，且 3d<5% 需要同时改善形状。

## 3. 最终方法（v3）

1. **主融合 `hdsf_equal`**：保留本地 LightGBM 成员（只用历史功率 + 目标时间索引），与 Chronos-2、
   TiRex-2 一起简单等权 `equal3`；不拟合分段权重或混合系数，验证标签只记录诊断 MAPE。
2. **辅助层 `fixed_alpha`**：所有字段等权、固定总权重（15min 0.25、4h 0.25、24h 0.15、3d 0.20），
   不使用验证标签挑字段/α；缺字段按可用性逐行回退，缺全部字段严格回到主预测。
3. **因果水平校正 `level_correction`**：24h 窗口级 `blend`（`w=0.40`，`γ=0.25`）；3d 日片级
   `day_lw_regime`（`gate=0.15`、`clip=[0.82,1.22]`、`γ=0.30`）；15min/4h 不校正。
   规则在 dev 五窗上选型，August 仅确认一次。

| 冻结参数（v3） | 24h | 3d |
|---|---|---|
| level 类型 | window / blend，w=0.40，γ=0.25 | day / day_lw_regime，gate=0.15，clip[0.82,1.22]，γ=0.30 |
| 辅助固定 α | 0.15 | 0.20 |
| 15min / 4h | 辅助 α=0.25，无 level | 辅助 α=0.25，无 level |

三个组件都作用在“主路径之后”：`main_power` 始终是完整主预测，辅助与 level 只做校正；
所有参数随配置冻结进 bundle，旧 bundle 行为不变。v3 相对 v2 只改了上表参数（`level_correction`
与 `auxiliary.selection.horizon_overrides`），代码与接口完全不变。

## 4. 证据

### 4.1 dev 五窗 + August（v2 离线冻结评估，equal3 基座）

| 跨度 | dev 五窗均值 equal3 → v2 | Δ 均值 | 最差窗 Δ | 改善窗口 | August equal3 → v2 |
|---|---|---|---|---|---|
| 15min | 2.9216 → 2.9102 | −0.0114 | +0.0034 | 4/5 | 2.5893 → **2.5757** |
| 4h | 4.9598 → 4.9182 | −0.0416 | +0.0057 | 4/5 | 4.3180 → **4.3161** |
| 24h | 8.9514 → 8.8543 | −0.0971 | −0.0538 | 5/5 | 6.1684 → **6.1215** |
| 3d | 13.0621 → 12.6721 | −0.3900 | −0.1037 | 5/5 | 6.7467 → **6.4904** |

（24h/3d 的“最差窗 Δ”为负表示五个窗口全部改善；15min/4h 的固定辅助 α 有 1 个窗口
+0.003~0.006pp 的可忽略回退。）

### 4.2 与旧生产方法对比（dev 五窗）

旧方法 = fitted HDSF 主融合 + 验证周选辅助字段/α（frozen run `20261123T082136Z_669de9` 的配置，
五个 dev run 各自训练）；v2 = 离线冻结评估（用同样的五个 dev run 的冻结成员预测 + fixed_alpha +
冻结 level 规则）。两侧训练密度、掩码、评分阈值完全一致，只差方法：

| 跨度 | 旧生产 dev 五窗均值 | v2 dev 五窗均值 | Δ |
|---|---|---|---|
| 15min | 2.9207 | 2.9102 | −0.0105 |
| 4h | 4.9679 | 4.9182 | −0.0497 |
| 24h | 8.9880 | 8.8543 | −0.1337 |
| 3d | 13.2593 | 12.6721 | −0.5872 |

分窗明细与冻结产物见 `results/research/lead_probe/final_compare.json` 与
`results/research/fusion_lab/final_combo.json`。旧方法在 August 上 15min/3d 略好，但 4h/24h 被
拟合 HDSF 拖累，且其 15min/3d 优势来自验证周偶然选中的辅助权重（dev 上并不稳定）；v2 以 dev 五窗
为选型依据，August 仅一次性确认，泛化性更强。另注：`results/research/dev2_runs` 下的管线
smoke 运行使用了更稀疏的训练起报步长（4 而非 1），只用于验证生产链路可跑通，不用于方法对比。

### 4.3 生产管线一次性确认（run `20261124T094157Z_1683e3`）

用正式配置 `configs/experiments/standard_acmetrace_v2.yaml`（stride 1、节点池扩充训练、
hdsf_equal + fixed_alpha + 冻结 level）在 August 测试窗跑通全链路，结果与离线冻结组合一致：

| 跨度 | 离线冻结 combo | 生产 run | 差值 | 说明 |
|---|---|---|---|---|
| 15min | 2.5757 | 2.575671 | +0.0000 | primary_only 辅助，固定 α=0.25 |
| 4h | 4.3161 | 4.316065 | −0.0000 | primary_only 辅助，固定 α=0.25 |
| 24h | 6.1215 | 6.121298 | −0.0002 | aux 关闭（α=0），仅 level 校正 |
| 3d | 6.4904 | **6.447785** | −0.0426 | pooled 辅助被验证选中（12.12089 vs primary_only 12.14979），额外收益 |

各跨度 `main_power_no_level` 分别为 15min 2.589296 / 4h 4.318050 / 24h 6.168369 / 3d 6.746686，
证明 level 校正实际生效（24h −0.047pp、3d −0.255pp）；去掉任一辅助字段或全部辅助时逐行严格
回退到主预测（`without_all_auxiliary == main_power`）。扩充训练在 15min/4h/24h 均未被选中
（pooled 验证更差），仅在 3d 被选中，与 2026-11-02 的池化结论一致。

### 4.4 断言与机制核查

- 生产实现 `src/prediction/level.py` 与 level-lab 冻结离线规则逐点一致：
  24h 6.121526089 vs 6.121526089（max abs diff 2.1e-5 kW），3d 6.492024240 vs 6.492024247
  （`results/research/lead_probe/level_port_check.json`）。
- `main_power` 与 `without_all_auxiliary` 在无辅助时严格相等（pipeline 断言）；level 生效时
  `main_power` 为校正后值，诊断额外给出 `main_power_no_level`。
- 主路径纯功率可独立输出完整预测；辅助层全部缺失/陈旧时逐行回退到主预测。

### 4.5 其它变体（记录，不进入生产）

- **激进 level 变体**（24h blend γ=0.20、3d γ=0.20）：dev 均值 Δ 更大（24h −0.131、3d −0.456），
  August 更低（24h 6.0943、3d 6.4304）；但它的选参/评估与 August 确认混在一张表里，且 3d 最差窗
  −0.092pp。按“测试集不参与选型”的纪律记录为已观测变体，生产采用保守冻结版。
- **profile_hybrid 新 local 成员**（member-lab）：15min dev Δ+0.234/worst+0.043、24h Δ+0.197/
  worst+0.031，但集成需要新 local 类状态/工厂/校验，回归风险与时间线不允许，本轮不并入，作为
  下一轮首选（收益已量化，见 `results/research/member_lab/REPORT.md`）。
- **HDSF 向 equal 收缩 / 多窗 hindcast 池化权重**：只能补回一部分，4h/3d 仍不如纯等权。

### 4.6 v3 升级（dev-only 重选 level/aux 超参，2026-11-24 第二轮）

**选型纪律**：只读 5 个 dev 窗口的测试窗（`results/research/panel/dev_w*`，equal3 基座），
网格搜索 level 参数与固定 α，候选按“dev 均值改善最大、且最差窗不回退超过 −0.05pp（vs equal3）”
筛选；August 只用同一脚本算诊断值，不参与选择（脚本 `scripts/research/lead_probe/level_v3_select.py`
→ `level_v3_select.json`）。拒绝的过激候选：24h γ=0.35（dev worst −0.287）、3d γ=0.35
（worst −0.429）、3d γ=0.30+α=0.10（worst −0.187）。

选型结果（dev 五窗 base equal3：24h 8.8876/10.3125/7.5285/7.2014/10.8268；
3d 11.4207/19.8163/12.0815/9.7105/12.2814）：

| 跨度 | 选定参数 | dev 均值 Δ vs equal3 | dev 最差窗 Δ | dev 五窗改善 | August 诊断 |
|---|---|---|---|---|---|
| 24h | window/blend w=0.40 γ=0.25，α=0.15 | **+0.1867** | **+0.0798** | 5/5 | 6.1119 |
| 3d | day_lw_regime gate=0.15 γ=0.30，α=0.20 | **+0.6287** | **+0.0694** | 5/5 | 6.3300 |

**dev 五窗生产确认**（用 v3 配置跑完整管线，5 个并行 run，`results/research/dev2_runs/20261124T102911Z_*`；
train_stride=1，与参考协议一致；对比见 `scripts/research/lead_probe/dev2_v3_compare.py`）：

| 跨度 | 旧生产 dev 均值 | v2 dev 均值 | v3 dev 均值 | v3 vs v2 |
|---|---|---|---|---|
| 15min | 2.9207 | 2.9102 | 2.9103 | +0.0001 |
| 4h | 4.9679 | 4.9182 | 4.9182 | 0 |
| 24h | 8.9880 | 8.8543 | **8.7582** | −0.0961 |
| 3d | 13.2593 | 12.6721 | **12.3906** | −0.2815 |

（v3 相对旧生产方法在 w3 的 3d/24h 上有局部回退，因为旧方法在 w3 验证周偶然选到了对测试窗
有效的辅助权重；v3 相对 equal3 在 24h/3d 上五窗全部改善，这才是选型判据。）

**正式 August 一次性确认**（run `results/runs/20261124T104849Z_340fed`，配置
`configs/experiments/standard_acmetrace_v2.yaml`，stride 1 + 节点池扩充训练）：

| 跨度 | v2 生产 | v3 生产 | 变化 | 机制 |
|---|---|---|---|---|
| 15min | 2.575671 | 2.575671 | 0 | 参数未变 |
| 4h | 4.316065 | 4.316065 | 0 | 参数未变 |
| 24h | 6.121298 | **6.076109** | −0.0452 | level 更强（`main_power_no_level` 6.168369 → `main_power` 6.057832）；辅助 α=0.15 在 August 上略反向（+0.0182），但 dev 五窗为正，仍保留 |
| 3d | 6.447785 | **6.280225** | −0.1676 | level（6.746686 → 6.329937）＋扩充训练验证选中 pooled（11.97340 vs primary_only 12.16264）＋辅助 α=0.20 |

该 run 的 `test_report.json` 五项断言全 true（含 `test_used_for_selection=false`）、
从 `predictions.parquet` 独立重算 MAPE 与 metrics.csv 完全一致、`effective_weights['main']`
最小 0.75/0.75/0.85/0.80（满足 ≥0.5）、起报数 832/817/737/545。v3 只改配置，未改代码，
`tests/test_prediction_api.py` 17 passed 复核通过。

### 4.7 profile_hybrid 生产可用性审计（round 2，未采纳）

member-lab 的 15min 候选在研究报告里是 dev 五窗 +0.234pp、August +0.213pp（五窗全正）。本轮把
`ProfileHybridModel` 移植进生产模型层，并用真实 trainer/`ModelInput` 路径复核，结论是**该收益
不可迁移到生产契约**，因此已回退全部接线、不进入生产：

- 研究实现的基座是"原始序列最后一格"，即 `origin-15min` 的观测；生产契约由
  `normalize_frame` 固定 `available_at = slot + 15min(interval) + 15min(latency) = slot+30min`，
  起报点 `origin` 能用的最新槽是 `origin-30min`。研究候选因此隐式使用了 1 个尚未可用的 15 分钟槽
  （15 分钟前视），其增益主要来自这个更新的基座。
- 用生产语义（`SupervisorBatch` + `ModelInput`，NaN 槽按因果前向填充）重新训练/预测后：
  - 单独成员 dev 五窗 MAPE 3.9145/2.8022/3.0941/2.8248/3.6345，均值 3.2540%（研究 2.836%）；
  - `equal3' = mean(chronos2, tirex2, profile)` 五窗 3.6765/2.8525/2.5720/2.4854/3.4006，
    均值 2.9974%，比 `equal3` 的 2.9216% **回退 +0.0758pp**（August：2.5893% → 2.6405%，
    回退 +0.0512pp）；每一窗都劣于 `hdsf_local` 槽位。
- 结论：在"只能使用已可用观测"的契约下，profile_hybrid 的 level-neutral 结构不足以弥补失去
  最新槽的损失；研究结论保留在 `results/research/member_lab/REPORT.md`，生产不启用。
  （证据读数在 `results/research/lead_probe/profile_port_check.json`。）

### 4.8 v4 尝试：生产语义一致的 level/aux 再调参（round 3，未采纳）

第三轮在没有新数据/新结构的前提下，先修正了选型口径：v3 的离线选型用"按行标量辅助均值"近似
生产融合，而生产 `apply_policies` 是逐单元格（每行都有自己的可用字段/权重）。用逐单元格语义
重算后，v3 的参数与网格最优点是自洽的，但存在一档更优小步；因此按 dev-only 纪律重新网格：

- 网格（仅 dev_w1..w5；August 只做诊断）：24h `window/blend` w∈{.2..6}×γ∈{.15..35}×α∈{0,.05..25}；
  3d `day_lw_regime` gate∈{.05,.1,.15,.2}×γ∈{.2..4}×α∈{.1..3}；15min/4h 不动。
- v4a 候选：24h 辅助 α 0.15→0.20（γ/w/估计器不变）；3d γ 0.30→0.35、辅助 α 0.20→0.25。
- dev 五窗生产确认（5 个 run 在 `results/research/dev4a_runs/20261124T122612Z_*`，
  对比读数 `results/research/lead_probe/dev4a_compare.json`）：

| 跨度 | v3 dev 均值 | v4a dev 均值 | 改善 | 最差窗口 |
|---|---|---|---|---|
| 15min | 2.9103 | 2.9103 | 0 | 0 |
| 4h | 4.9182 | 4.9182 | 0 | 0 |
| 24h | 8.7581 | 8.7414 | +0.0167 | **−0.0421**（w5 10.6477→10.6898） |
| 3d | 12.3906 | 12.3749 | +0.0157 | **−0.0529**（w3 11.9685→12.0153） |

- 同时验证了固定成员权重方向（`scripts/research/lead_probe/member_weight_select.py`）：在
  equal3 的 3 成员单纯形上按 dev 五窗选固定权重，15min 最好仅 +0.005（August 诊断 −0.005）、
  4h +0.009（August −0.025）、24h +0.018 但最差窗 −0.067、3d +0.044 但最差窗 −0.42 且
  August −0.15 ⇒ 没有满足"dev 改善且无窗口回退"的权重，等权成员仍最优。
- **决策：不采纳 v4a。** 理由：(1) dev 均值增益 ≤0.02pp，且 24h/3d 都出现单窗回退（3d 超过
  预设 −0.05pp 约束）；(2) August 已用于 v3 的一次性确认，如果为了这 0.02pp 重跑 August 再按
  结果选版本，就是用测试集做选型，违反协议；(3) 离线 August 诊断方向也显示 24h 略差、3d 略好，
  净收益接近 0。研究产物（`configs/research/dev4a_w*.yaml`、`make_v4_configs.py`、
  `dev4a_compare.py`、`level_v4_select.py`、`member_weight_select.py`）保留可复现。
- 结论：**level/aux 超参已到平台期**。继续降低 24h/3d 需要"更准的起报水平（regime/更长上下文）"
  或"能降低 3d 形状下限的成员/结构"，而不是继续在现有规则上网格搜索。

### 4.9 round 3 结构探针：利用率水平、TimesFM 第 4 成员、长上下文（均未采纳）

§4.8 的结论是"超参平台期，需要新信息/新结构"。第三轮随后做了三个结构探针，全部只用 dev
五窗选型、August 仅诊断，结论都是**不采纳**：

**（1）利用率信号做水平估计（level-lab）**：panel 里的 `aux_gpu/cpu/memory_utilization`
是 kW 量纲的功率预测（median 743.6 kW），不是利用率预测，因此"用辅助层预测利用率"无法按
字面构造。退而用原始 gpu/cpu/memory 的因果动量（最近 96/672 均值比）修正水平：12 个候选
（raw 家族 + aux 隐含水平家族）在 dev 五窗上全部未能同时满足"均值改善 + 最差窗 ≥ −0.05pp"
（24h 最好 −0.019 但最差 −0.223；3d 最好 −0.024 但最差 −0.448），August 诊断也同向恶化
（24h 6.11→6.65、3d 6.35→6.79）。机制：利用率动量比与真实水平比的相关性在窗口间**符号翻转**
（24h +0.08~−0.49；3d −0.84~+0.81），固定乘性规则必然在某些窗口放大误差；且该动量与 v3 的
`blend/last1` 水平已重复计数。证据 `results/research/level_lab/util/REPORT_round3.md`。

**（2）TimesFM 作为第 4 成员（Lead）**：用生产 672 上下文生成 dev+August 的 TimesFM 预测，
在 v3 生产栈（equal3 + 因果 level + fixed-α aux）上比较 equal4、三成员 foundation
（chronos2/tirex2/timesfm）与 `(1−s)·equal3 + s·timesfm`（s=0.10/0.20/0.33）。dev 五窗
Δ（正=改善）：24h equal4 −0.011（worst −0.109）、tfm0.10 −0.000（worst −0.042）；
3d equal4 −0.061（worst −0.363）、tfm0.10 −0.018（worst −0.125）；August 同向变差
（24h 6.1095→6.2092；3d 6.3527→6.3550）。⇒ 不采纳。证据
`results/research/lead_probe/timesfm_eval.json`、`timesfm/<window>/*.npz`。

**（3）1344 点长上下文（Lead）**：用 5 个滚动窗口跑完整的 1344 上下文生产管线
（`configs/research/lc_w*.yaml`，evaluation stride=16 降低筛查成本），与冻结 672 panel
在同一批起报点上对比（`lc_compare.py`）。dev 五窗 Δ（正=改善）：15min −0.024（worst −0.067）；
4h −0.002（worst −0.157）；24h +0.027（worst −0.112）；3d **+0.239**（worst **−0.224**；
逐窗 +0.50/−0.22/+0.27/+0.31/+0.34）。再做"672 与 1344 等权成员收缩混合"
（`lc_blend.py`）：24h blend0.5 = +0.0295/worst −0.0418（过 dev 约束）；3d blend0.25 =
+0.0464/worst −0.0552（差 0.005pp 未过）。机制：长上下文主要改善 chronos2 在 3d 的形状
（如 dev_w1 chronos2 12.35→10.91），但在 07-05 这样的 regime 台阶窗口（dev_w2）反而更差。
⇒ 不采纳，原因：(a) 3d 变体未过 dev 最差窗约束；(b) 24h 变体虽过约束，但生产启用需要把
`context_points` 从全局 672 改成按跨度 1344 —— `ModelInput`/`ForecastInputs`/本地树训练
都建立在单一 context 契约上，属公共 API 变更且会改变所有跨度（全 1344 已使 15min/4h
回退）；为 ~0.03pp 承担该结构风险不划算。研究产物与 run 保留可复现。

三个探针后的判断：在 Seren 单站点、单一 target 与 15 分钟上报延迟的现有契约下，v3 已经是
这一族方法的稳定平台；24h/3d 继续显著下降需要**新的信息源**（更细粒度的负载/温度/调度信号）、
**更小的上报延迟**，或**跨站点/跨域数据**来验证并改进形状，而不是继续换模型或加大搜索。

## 5. 与 5% 目标的差距（诚实版）

下表为 v3 之后的生产数字（5% 目标按测试 MAPE 计）；§4.8 的 v4 候选与 §4.9 的结构探针均未采纳，因此生产数字不变：

| 跨度 | v3 August（生产 run） | 5% 目标 | 结论 |
|---|---|---|---|
| 15min | 2.58% | 已达成 | — |
| 4h | 4.32% | 已达成 | — |
| 24h | 6.08% | 未达成 | oracle 逐起报水平 4.32% 说明水平估计仍是主因；v3 把 level 从 γ=0.10 提高到 0.25 后已从 6.12 降到 6.08。第三轮试了利用率动量与 1344 长上下文两条水平/形状路径（§4.9）：前者窗口间符号翻转，后者只有收缩混合勉强过 dev 约束且需改 context 契约，均未采纳；继续提升需要更准的起报水平（regime 检测/新信息源），单纯加大 γ 会在 dev 窗口回退 |
| 3d | 6.28% | 未达成 | oracle 水平 5.59%、双成员等权形状下限 5.72%，当前成员结构下 3d<5% 不可达；v3 的 level+aux+pooled 已把 6.45 降到 6.28；dev 窗口（含 07-05 台阶）误差 9~20%。第三轮试了 TimesFM 第 4 成员（dev 五窗全回退）与 1344 长上下文（均值 +0.24pp 但 dev_w2 −0.22pp，未过最差窗约束，§4.9），均未采纳 |

## 6. 代码与配置变更

- `src/prediction/hdsf.py`：新增 `fit_equal_weights`（等权成员融合，不拟合）。
- `src/prediction/contracts.py`：`main_fusion` 支持 `hdsf_equal`；新增 `level_correction` 配置。
- `src/prediction/level.py`：新增窗口级/日片级因果水平校正模块。
- `src/prediction/fusion.py`：新增 `fixed_policies`（`auxiliary.selection.mode=fixed_alpha`）。
- `src/prediction/training.py` / `method.py`：接线 level 校正、等权融合、诊断字段
  （`main_power_no_level`）、签名与保存校验。
- `src/standardized/model_bridge.py` / `pipeline.py`：传递 `level_correction`；报告融合标签；
  `auxiliary_weights.csv` 增加 `selection_mode`/`alpha_source`，`training_data_usage.json`
  记录辅助选择与 level 配置。
- 配置：`configs/experiments/standard_acmetrace_v2.yaml`（正式，含节点池扩充训练；参数已是 §3 的
  v3 值）、`configs/research/dev2_w1..w5.yaml`（滚动验证，不含扩充训练——节点池截止 07-24，
  滚动窗口使用会看到未来数据，TrainingPool 会显式拒绝）。
- v3 研究脚本：`scripts/research/lead_probe/level_v3_select.py`（dev-only 网格选型）、
  `scripts/research/lead_probe/dev2_v3_compare.py`（五窗生产确认对比）；配置生成器
  `scripts/research/make_v2_configs.py` 已含 v3 参数。
- round 3（§4.8，未采纳）研究脚本与配置：`scripts/research/lead_probe/level_v4_select.py`
  （逐单元格辅助语义的 level/aux 重网格）、`scripts/research/lead_probe/dev4a_compare.py`
  （v4a 五窗生产确认对比）、`scripts/research/lead_probe/member_weight_select.py`
  （equal3 固定成员权重选择，负结果）、`scripts/research/make_v4_configs.py` +
  `configs/research/dev4a_w1..w5.yaml`（dev-only 确认配置）。
- round 3 结构探针（§4.9，均未采纳）：
  - 利用率水平：`scripts/research/level_lab/stage5_util.py`、`stage5b_auxlevel.py`、
    `util_diag.py` → `results/research/level_lab/util/`（`REPORT_round3.md`）。
  - TimesFM 第 4 成员：`scripts/research/lead_probe/timesfm_member.py`（生成预测到
    `results/research/lead_probe/timesfm/`）、`timesfm_eval.py` → `timesfm_eval.json`。
  - 1344 长上下文：`scripts/research/make_lc_configs.py` + `configs/research/lc_w1..w5.yaml`
    （run 在 `results/research/lc_runs/`）、`lc_compare.py` → `lc_compare.json`、
    `lc_blend.py` → `lc_blend.json`。
- 测试：`tests/test_prediction_api.py` 17 passed（新增 hdsf_equal、fixed_alpha、level 三组测试）；
  v3/v4/round-3 探针均未改生产代码，只有配置参数与研究脚本变化。

## 7. 复现

```powershell
# 单元/接口测试
.venv\Scripts\python.exe -m pytest tests/test_prediction_api.py -q

# v3 选型（dev 五窗）与 dev2 生产确认对比
.venv\Scripts\python.exe scripts\research\lead_probe\level_v3_select.py
.venv\Scripts\python.exe scripts\research\lead_probe\dev2_v3_compare.py

# round 3：生产语义 level/aux 重网格、v4a 五窗生产确认、成员权重负结果
.venv\Scripts\python.exe scripts\research\lead_probe\level_v4_select.py
.venv\Scripts\python.exe scripts\research\lead_probe\dev4a_compare.py
.venv\Scripts\python.exe scripts\research\lead_probe\member_weight_select.py

# round 3 结构探针（§4.9，均未采纳）
.venv\Scripts\python.exe scripts\research\lead_probe\timesfm_member.py       # 生成 TimesFM 预测
.venv\Scripts\python.exe scripts\research\lead_probe\timesfm_eval.py         # equal4/share 评估
.venv\Scripts\python.exe scripts\research\make_lc_configs.py                 # 生成长上下文配置
#（再对 configs\research\lc_w1..5.yaml 各跑一次 scripts\standard_power.py run）
.venv\Scripts\python.exe scripts\research\lead_probe\lc_compare.py           # 672 vs 1344
.venv\Scripts\python.exe scripts\research\lead_probe\lc_blend.py             # 收缩混合

# 生产管线（正式 August）
.venv\Scripts\python.exe scripts\standard_power.py run --config configs\experiments\standard_acmetrace_v2.yaml
```

## 8. 下一轮建议

0. 现有 level/aux 超参已到平台（§4.8）：生产语义重网格只能带来 ~0.02pp 的 dev 均值增益并伴随
   单窗回退，等权成员权重也无可行改善；round 3 的三个结构探针（§4.9）同样没有可采纳的
   dev-pass 增量。再往下需要新信息源或契约变化，而不是继续网格搜索/换模型。
1. profile_hybrid 方向已做生产可用性审计（§4.7）：研究增益来自尚未可用的 `origin-15min` 槽，
   在生产可用性契约下反而使 dev 五窗等权回退 +0.0758pp，已放弃。若未来允许更小的上报延迟或
   允许外推最新槽，可再评估；不建议在当前契约下接入。
2. 24h 起报水平：v3 的 γ=0.25 已接近 dev 网格安全边界。§4.9 显示 1344 上下文 + 收缩混合
   （blend0.5）在 dev 五窗勉强满足约束（+0.0295pp，最差窗 −0.0418pp），但生产启用需要
   "按跨度 context" 的公共契约改动（ModelInput/ForecastInputs/本地树训练都假设单一 context），
   且会改变所有跨度；建议作为独立特性评估（per-horizon context），而不是为 0.03pp 临时改造。
   更高杠杆的是 regime/新信息源本身（更细负载信号、更小上报延迟）。
3. 3d 形状：TimesFM 第 4 成员（§4.9）与 1344 上下文的 3d 变体都未过 dev 最差窗约束；当前
   双成员等权形状下限 5.72%，仅靠 level 无法达标。若做，需要真正降低 3d 形状下限的新成员
   （节点级/区域级分解、或跨站点预训练），并先验证 dev 五窗 worst。
4. 跨站点泛化验证（M100 / NLR / UCC）与 GPU 领域适配，避免只在 Seren 单站点过拟合——
   这是当前最缺口的一块证据，也是用户强调的"泛化性"的直接检验。
