# 预测模型的输入、输出与封装边界

本文同时适用于 `工程` 和 `工程-前后端融合`。融合分支的网页启动示例固定使用 Seren v3 冻结模型包。

模型可以理解为一个函数：**历史总功率＋可选利用率＋起报时间 → 未来15分钟功率序列**。
数据集名称、CSV路径、原始列名、时间聚合、HTTP请求和MAPE报告都放在函数外面。
主预测、辅助模型、融合权重、缺字段处理和历史不足回退放在函数里面。

通用实验默认使用 Chronos-2 与 TiRex-2 等权主预测。融合分支的 Seren v3 模型包配置为 `hdsf_equal`，将两种基础模型与本地 LightGBM 等权融合，并应用冻结的功率水平校正与利用率辅助权重。全部辅助缺失时回到主功率预测。

## 1. 项目代码中的边界

```mermaid
flowchart TB
    RAW["任意数据集的CSV / Parquet / 观测请求"] --> DATA["数据接入层<br/>列映射、单位/时区转换、聚合到15分钟<br/>质量与上报时间过滤、构造历史窗口"]
    DATA --> INPUT["公开ModelInput<br/>只有历史功率、可选利用率与时间信息"]
    subgraph MODEL["src/prediction：模型封装边界"]
        API["PowerForecaster.predict"] --> MAIN["基础模型适配与功率主预测"]
        API --> AUX["可用辅助分支、缺字段权重"]
        MAIN --> FUSE["融合、质量判断与回退"]
        AUX --> FUSE
        FUSE --> OUTPUT["公开ModelOutput<br/>功率、目标区间、实际权重、质量状态"]
        TRAINER["PowerModelTrainer<br/>离线训练辅助分支、验证校准"] --> STATE["冻结模型状态与权重"]
        STATE --> API
    end
    INPUT --> API
    DATA --> SUP["独立SupervisedBatch<br/>历史输入＋监督标签＋标签可用时间＋截止"]
    SUP --> TRAINER
    OUTPUT --> EVAL["离线评价层<br/>同起点同标签MAPE、缺字段对照、结果落盘"]
    OUTPUT --> HTTP["服务层<br/>JSON序列化与HTTP响应"]
    ACTUAL["测试期真实功率"] --> EVAL
```

| 部分 | 代码位置 | 负责什么 | 不负责什么 |
|---|---|---|---|
| 数据接入 | `src/standardized/data.py`、`time_grid.py`、`csv_input.py`、`adapters.py` | 识别/映射字段、单位、时区、只聚合到15分钟、覆盖与可用性过滤 | 基础模型选择、融合公式、测试后调权重 |
| 接口转换 | `src/standardized/model_bridge.py` | 将合法历史窗口转成`ModelInput`，将离线标签转成`SupervisedBatch` | 计算预测、判断哪个模型更好 |
| **模型核心** | **`src/prediction/`** | **基础模型、辅助树模型、字段质量、融合、回退、训练校准、模型状态** | **读取数据集、HTTP、原始字段解析、测试评分与图表** |
| 实验编排 | `src/standardized/pipeline.py` | 按时间切分、调用公开Trainer/Forecaster、冻结运行证据、组织对照 | 拆开模型重新组合权重或另写一套预测逻辑 |
| 结果评价 | `src/standardized/metrics.py`及pipeline | 从落盘预测独立复算MAPE，输出每日/lead/缺字段表 | 将测试标签传回预测器或用于选择冻结参数 |
| JSON/HTTP服务 | `src/standardized/runtime.py`、`bundle.py` | 模型包完整性校验、历史请求接入、调用同一预测器、输出响应 | 实现另一套主模型/辅助模型/融合/回退 |

依赖只能从应用层指向模型层。模型层不导入`standardized`、`evaluation`、`training`或`scripts`。
共享的`src/data/contracts.py`是数值/物理契约，`src/utils.py`与离线权重定位器是通用工具，属于允许复用的基础设施；它们不是数据集适配器。

融合分支在 `model_bridge.py` 直接从标准化历史构造 `ModelInput`，在离线训练时单独构造 `SupervisedBatch`。旧 `src/forecasting/` 工程流程在 `工程` 分支保留；共享主预测和轻量回归实现位于 `src/prediction/backends.py`、`tabular.py`。

## 2. 对外稳定的模型API

应用代码只从以下入口导入：

```python
from src.prediction import (
    ModelConfig, ModelInput, ModelOutput, SupervisedBatch,
    PowerModelTrainer, PowerForecaster,
)
```

| 公开对象/方法 | 用途 |
|---|---|
| `ModelConfig` | 只包含模型选项：历史长度、跨度、基础模型、权重资源、辅助参数、线程与随机种子等 |
| `ModelInput` | 推理历史，不能携带未来标签；构造时校验时间、范围、形状和可用性 |
| `ModelOutput` / `HorizonForecast` | 按跨度返回固定单位/频率的预测，以及实际权重和质量状态 |
| `SupervisedBatch` | 离线监督数据；标签与`ModelInput`分开，构造时检查标签可用时刻和截止 |
| `PowerModelTrainer.fit(horizon, batches)` | 训练该跨度的辅助分支；只接受数值监督批次 |
| `PowerModelTrainer.prepare_validation(inputs)` | 可选：内部共享主模型验证计算，输入仍然只有合法历史 |
| `PowerModelTrainer.calibrate(batch)` | 只用验证监督批次确定缺字段策略与融合权重 |
| `PowerModelTrainer.build(model_version=...)` | 所有跨度完成训练与验证后，生成用于推理的预测器 |
| `PowerForecaster.predict(inputs, horizons=...)` | 统一推理入口；离线回放与HTTP共同使用 |
| `PowerForecaster.save(path)` / `.load(path)` | 保存/加载独立模型目录，核验状态、权重和模型定义 |
| `PowerForecaster.describe()` | 返回接口、模型成员和策略说明的副本；修改说明不会修改模型 |
| `PowerForecaster.close()` | 释放已加载的基础模型运行资源，不改变冻结参数 |

预测器没有`fit`或`calibrate`入口。它也不接受外部提供的“未来主预测缓存”；内部验证缓存只能由Trainer根据历史输入生成，按权重内容、冻结跨度、历史功率与起报核对。

## 3. 模型输入的精确定义

原始表格和JSON字段继续固定为：

| 字段 | 必需 | 含义 |
|---|---|---|
| `timestamp` | 是 | 15分钟区间起点 |
| `total_power_kw` | 是 | 该数据源声明的总功率通道，kW |
| `gpu_utilization` | 否 | GPU利用率，0–100% |
| `cpu_utilization` | 否 | CPU利用率，0–100% |
| `memory_utilization` | 否 | 内存利用率，0–100% |
| 可用时间 | 可显式提供 | 默认按区间结束加配置延迟确定 |

进入模型代码前，它们被转换成以下数值对象。`B`是一次预测的起点数，`L`是冻结历史长度。

| `ModelInput`属性 | 形状 | 要求 |
|---|---|---|
| `past_total_power_kw` | `[B,L]` | 非负kW；缺测为NaN，每行至少一个有效历史功率 |
| `history_timestamps` | `[B,L]` | UTC `datetime64[ns]`，严格连续15分钟位置，结束于起报前一个位置 |
| `origin_timestamps` | `[B]` | UTC起报时间，位于15分钟网格 |
| `power_available_at` | `[B,L]` | 有效功率值必须在区间完成后且不晚于起报时可用 |
| `past_features` | 固定字段到`[B,L]`的映射 | 缺少的字段自动成为全NaN；不接受未知字段 |
| `feature_available_at` | 固定字段到`[B,L]`的映射 | 有效辅助观测同样必须已完成、已可用 |

数组会复制为只读值，避免调用方复用工作缓冲区时意外改变模型输入。缺测由NaN和对应的有限性掩码表达，不补成真实0。

**模型不接收**：数据集ID、CSV路径、原始列名、站点时区转换指令、标签测量边界、未来真实功率、未来CPU/GPU观测、作业最终状态、HTTP请求对象。

Seren IT功率可以在应用层映射为`total_power_kw`；真实来源、`unit_verified=false`和计量范围保存在应用元数据，不因模型字段统一而改写成设施总表。

模型只接受已经标准化的15分钟位置。更细区间聚合、重复时间处理、粗区间拒绝和网格补行属于数据层，不能在模型内部悄悄拆分30分钟/1小时标签。

## 4. 模型输出的精确定义

`ModelOutput.forecasts`按跨度返回`HorizonForecast`：

| 属性 | 形状/内容 |
|---|---|
| `total_power_kw` | `[B,H]`，有限且非负的未来区间平均功率 |
| `target_timestamps` | `[B,H]`，从各自起报开始的连续15分钟区间起点 |
| `effective_weights` | `main`及三个固定辅助字段各一个`[B]`权重，非负、归一，主功率权重至少0.5 |
| `available_fields` | 每个起点实际可用且已训练的辅助字段 |
| `history_valid_fraction` | 每个起点的历史功率覆盖率 |
| `fallback` | 每个起点的回退原因，正常时为`None` |
| `components` | 显式开启诊断时返回基础模型、主预测、辅助、缺字段对照等同形状结果 |

顶层单位固定`kW`，频率固定`15min`。四种跨度为：15min=1点、4h=16点、24h=96点、3d=288点。输出不是kWh，也不是分钟级预测。

正常调用只需要最终功率。实验调用可使用`diagnostics=True, ablations=True`，从同一模型取得对照分量，评价层不再自己拼装融合公式。历史不足回退不会冒充Chronos/TimesFM等模型的独立测试成绩。

## 5. 模型内部包括什么

```text
src/prediction/
├── __init__.py       公开入口
├── contracts.py      输入、输出、监督批次、模型选项
├── method.py         PowerForecaster：唯一推理门面
├── training.py       PowerModelTrainer：辅助训练与验证校准
├── backends.py       基础时序模型、周期/持续基线、树模型适配
├── tabular.py        历史滞后/滚动特征与轻量回归实现
├── fusion.py         字段质量、缺字段组合策略与融合
└── persistence.py    模型状态、权重引用与完整性检查
```

默认主模型只看历史功率。每个辅助树模型看历史功率加一种固定利用率；未来协变量始终为空。

```text
main = 0.5 × Chronos-2 + 0.5 × TiRex-2
final = (1 - α) × main + α × 可用辅助预测的归一加权均值
0 ≤ α ≤ 0.5
```

各辅助字段是否有足够独立历史观测、是否为常量，由Trainer从训练窗口判断，不由HTTP层指定。三个字段最多8种存在/缺失组合，策略全部在验证集确定。

字段过旧或缺失时贡献为0；全部辅助缺失时逐点严格等于主预测。历史功率覆盖不足时显式persistence回退；没有有效功率或最近功率超过两小时陈旧时拒绝。非负截断、输出形状/有限性检查也属于模型内部。

当前Trainer训练的是轻量辅助树模型和融合策略；默认基础模型使用已有权重推理。本接口没有声称完成新的Chronos/TiRex GPU微调，原GPU领域适配路径保留为独立研究流程。

多序列扩充训练通过`fit(horizon, batches, additional_batches=...)`进入同一Trainer；两组都只能提供`SupervisedBatch`，不能传入原始文件或数据集对象。Trainer分别拟合“主训练序列”和“主序列＋扩充序列”，在同一验证批次上校准、按MAPE选择，冻结时仅保留胜出辅助模型。功率特征和目标变化以各自最近可用功率归一，减少节点与集群功率量级差异；这种处理不保证跨粒度迁移有效，必须看验证结果。

扩充序列的字段映射、15分钟聚合、训练截止裁剪、文件校验及窗口采样属于`src/standardized/node_adapter.py`和`training_pool.py`，位于模型封装之外。通用训练池清单可由其他数据集提供；AcmeTrace导入器是可替换的数据适配器。具体数据使用量、采样和出报含义见[扩充训练与出报说明](LARGE_DATA_AND_ISSUANCE_20261102.md)。

### 可选 HDSF 主模型融合

在标准实验 YAML 的 `main` 下设置 `fusion: hdsf`，保留同一配置的 `models`、数据路径及时间协议，继续用 `scripts.run_experiment --config` 运行。省略 `fusion` 时使用等权。直接使用 Python API 时设置 `ModelConfig(main_fusion="hdsf")`，按现有 `PowerModelTrainer.fit()`、`calibrate()`、`build()` 生命周期调用。

每个配置跨度独立训练一个仅使用历史功率和预测时间索引的本地 LightGBM。HDSF 对基础成员、基础成员加本地模型这两组候选分别拟合非负归一的分段权重，每段 48 个预测点。15min、4h、24h、3d 分别有 1、1、2、6 段。各段用验证标签掩码拟合绝对误差。两组预测的混合系数通过验证期分块交叉验证选择，拟合折移除与留出折有目标时间重叠的起报窗口。验证期需有足够不重叠目标的起报点，尤其是 3d。

本地功率树沿用当前训练配对预算，配置中的基础模型成员和权重仍按当前接口加载。融合系数、分段权重和本地功率树随模型冻结。诊断和统一结果表提供 HDSF、基础成员等权及 HDSF 消融。GPU、CPU、内存辅助模型仍在主预测之外应用。 [标准后端](STANDARD_BACKEND.md)

HDSF 的分段权重与交叉验证混合系数只在一个验证周上拟合，跨周会过拟合（详见[优化报告](PREDICTION_OPTIMIZATION_V2.md)）。因此 v2 生产配置改用下面的等权成员融合；`fusion: hdsf` 保留为研究选项，旧模型包行为不变。

### 等权成员融合（`fusion: hdsf_equal`，v2 生产配置）

`main.fusion: hdsf_equal`（或 `ModelConfig(main_fusion="hdsf_equal")`）仍按跨度训练同一个仅使用历史功率与预测时间索引的本地 LightGBM，但**不拟合任何分段权重或混合系数**：基础成员与本地模型一起取简单等权，即 `main = mean(成员预测, 本地模型预测)`。验证标签只用于记录冻结诊断 MAPE，不参与权重选择。它保留了“本地功率树作为成员”的增益，同时去掉了单周拟合带来的方差；冻结状态、保存格式、诊断字段与 HDSF 完全一致。

### 因果水平校正（`level_correction`）

v2 配置在 `config` 顶层增加 `level_correction`，对**已融合的主预测**做窗口级（`kind: window`）或日片级（`kind: day`）的因果水平重标定：

```yaml
level_correction:
  enabled: true
  horizons:
    24h: {kind: window, est: blend, w: 0.5, gamma: 0.10}
    3d:  {kind: day, method: day_lw_regime, gate: 0.10, clip: [0.82, 1.22], gamma: 0.15}
```

- 只用历史功率与目标时间索引（最近 672 点＝7 天），不读取任何未来标签或未来协变量；未显式配置 `gamma` 的跨度不校正，`gamma` 同时受 `[0,1]` 校验。
- `kind: window` 用 `last/blend/median/ewma` 估计窗口平均水平；`kind: day` 以“上周同一时刻”（`history[i]`）作为每个预测点的基础水平，再对 UTC 日片用同片均值重标；`day_lw_regime` 仅在最近 96 点与 672 点均值比偏离 1 超过 `gate` 时启用比率修正，并用 `clip` 截断、`damp` 阻尼。
- 校正函数属于模型层（`src/prediction/level.py`），拟合参数随配置冻结进 bundle；`ModelOutput.effective_weights['main']` 不变。诊断的 `standard_power` 与 `main_power` 是校正后的主路径，`main_power_no_level` 给出校正前值。

### 固定辅助权重（`auxiliary.selection`）

默认辅助选择仍在验证周上枚举字段子集与总权重（`weight_grid`）。v2 配置改用跨窗口更稳的固定策略：

```yaml
auxiliary:
  selection:
    mode: fixed_alpha
    fields: all_present_equal
    alpha: 0.25
    horizon_overrides: {15min: 0.25, 4h: 0.25, 24h: 0.0, 3d: 0.1}
```

`fixed_alpha` 不使用验证标签选择字段或权重：所有已训练字段等权，总权重由 `horizon_overrides`（或 `alpha`）给定，必须位于 `[0, 0.5]`；`alpha: 0` 表示该跨度关闭辅助。缺字段仍按逐行可用性回退，全部缺失时严格回到主预测。输出的 `auxiliary_weights.csv` 通过 `selection_mode`/`alpha_source` 列记录该语义。

## 6. 模型本身的保存边界

新后端`deploy/`把应用信息和模型信息分开：

```text
deploy/
├── bundle.json          应用封套：配置、模型位置、外层哈希
├── metadata.json        数据源、计量边界、字段与单位核验状态
└── model/               只传此目录也可通过PowerForecaster.load加载
    ├── model.json       模型选项、成员、辅助状态、冻结融合策略
    ├── sealed.json      模型定义哈希，发现意外改动即拒绝
    ├── contract.json    输入输出契约与能力说明
    ├── requirements-model.txt
    ├── models/*.json    基础模型引用与辅助树状态
    └── weights/         冻结基础权重
```

`model/`不包含训练/验证/测试表、实际标签、数据集路径、时间切分、HTTP代码或结果报告。数据身份、运行源码哈希、切分和MAPE仍由外层run保存。

独立模型目录保存模型状态与权重。运行环境提供 `src/prediction`、通用契约、工具及第三方依赖。融合分支的 `scripts.standard_power export` 只打包网页预测入口、运行依赖和冻结模型包。标准训练与实验入口在源码仓库运行。

保存不允许覆盖已有目录，也不能写到原始数据或输入权重目录中。新模型格式与后端封套版本分开：模型格式1，应用封套2。旧标准后端封套1仍可只读加载；不会原地改写旧权重、预测或指标。

## 7. 典型调用

应用层已准备好合法历史数组时：

```python
from src.prediction import ModelInput, PowerForecaster

model = PowerForecaster.load("results/runs/<run_id>/deploy/model")
inputs = ModelInput(
    past_total_power_kw=power_history,       # [B,L]，不可用位置已屏蔽为NaN
    history_timestamps=history_times,       # [B,L] UTC
    origin_timestamps=origins,              # [B]
    power_available_at=power_available,     # [B,L]
    past_features={"gpu_utilization": gpu_history},  # 可为空映射
    feature_available_at={"gpu_utilization": gpu_available},
)
result = model.predict(inputs, horizons=("15min", "24h"))
curve = result.forecasts["24h"].total_power_kw
model.close()
```

普通用户仍通过现有CSV/JSON和正常CLI运行，不必手工构造数组：

```powershell
python -m scripts.run_experiment --config configs/experiments/standard_acmetrace.yaml
python -m scripts.run_experiment --results <run目录>
```

## 8. 后续换模型时需要改什么

1. 在`src/prediction/backends.py`实现新基础模型适配，保持历史输入与`[B,H]`功率输出约束。
2. 在模型包内的支持清单、创建/恢复逻辑和运行依赖中注册；不在数据接入、HTTP或评价层增加模型分支。
3. 用同一正常入口和固定配置完成保存恢复、时间隔离、缺字段与MAPE复算检查。
4. 小规模尝试使用独立配置和`results/model_trials/`，不自动替换默认模型，不根据测试排名反向改权重。

本轮TimesFM尝试的固定输入、起点、实际MAPE和样本量见[MODEL_TRIALS_20261102.md](MODEL_TRIALS_20261102.md)。接口封装、历史数值一致性检查和模型精度尝试分别报告，避免把代码重构当成准确率收益。
