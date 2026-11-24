# 标准功率预测后端

更新：2026-11-02。当前分支：`工程`；标准化前源码快照：`bc95ca4`。

软件只要求用户提供一个具有真实物理单位的总功率通道。当前以Seren IT功率充当软件的“总功率”输入输出；原始测量边界、cluster-IT范围与单位未核验状态仍保留在元数据中。字段名称统一不代表把IT功率变成设施总表。

## 1. 当前交付流程

```mermaid
flowchart TB
    A["任意数据集的CSV / TSV / Parquet"] --> B["显式列映射、单位和时区<br/>仅从更细区间聚合到15分钟"]
    B --> P["必需：total_power_kw"]
    B --> O["可选：GPU / CPU / 内存利用率"]
    P --> M["仅历史功率主预测<br/>Chronos-2与TiRex-2固定等权"]
    P --> X["每个可用字段一个轻量辅助模型"]
    O --> X
    M --> V["验证MAPE<br/>确定不同缺字段情况下的辅助权重"]
    X --> V
    V --> F["保存、重载核对、冻结模型与权重"]
    F --> E["同起点、同标签的测试回放<br/>完整字段及移除字段对照"]
    E --> R["逐点预测、MAPE、每日/步长分层<br/>实际有效权重与运行报告"]
    F --> D["完整后端模型包<br/>JSON / HTTP / 独立CPU部署"]
```

默认路径不再需要作业日志、原始监控文件、节点ID、17类monitor、节点分钟面板或数据集专用目录。旧研究、GPU适配和A/B/C路径保留，可显式使用对应旧配置，不混作默认软件方法。

## 2. 固定字段

| 字段 | 必需 | 标准单位 | 说明 |
|---|---|---|---|
| `timestamp` | 是 | 带时区时间；离线也可在配置声明时区 | 区间开始；区间结束时间可显式配置转换 |
| `total_power_kw` | 是 | kW | 该数据集声明的总功率通道，15分钟区间平均值；缺测为null/NaN |
| `gpu_utilization` | 否 | 0–100% | 聚合GPU利用率 |
| `cpu_utilization` | 否 | 0–100% | 聚合CPU利用率 |
| `memory_utilization` | 否 | 0–100% | 聚合内存利用率 |
| `available_at` | 否 | 带时区时间 | 该行实际可用时刻；默认区间结束加配置上报延迟 |
| `<固定字段>__available_at` | 否 | 带时区时间 | 单个字段的可用时间，优先于行级时间 |

输入不能用利用率充当总功率。未知附加字段不会进入模型；无效、缺测、单位不支持、原始区间与功率不匹配的**可选**字段被屏蔽并记录原因，不让它们中断主功率输入。总功率缺失、时间冲突、时区不明或区间无法合法转换时会明确报错。

默认识别有限且明确的别名，例如`power_kw`、`it_power_kw`、`node_cpu_utilization`。名称不同时用`data.columns`映射。多个功率列匹配时要求明确选择，不猜测哪个是总功率；多个可选别名冲突时关闭该辅助字段。不会根据新字段名称自动扩展模型输入。

示例表格：

```csv
timestamp,total_power_kw,gpu_utilization,cpu_utilization,memory_utilization
2024-01-01T00:00:00Z,500,60,40,55
2024-01-01T00:15:00Z,510,65,,56
2024-01-01T00:30:00Z,505,,,54
```

以上只是字段示例，不是训练数据或预测结果。

## 3. 时间规则

- 标准输入输出始终为15分钟一个区间。5分钟、1分钟等能整除15分钟的区间均值，可按完整15分钟区间聚合。
- 30分钟、1小时不能细拆成15分钟；10分钟不能跨边界切割成15分钟。程序明确拒绝，不插值、不复制粗粒度标签。
- 时间必须落在声明的网格上；乱序可以排序，重复时间拒绝，偏移几秒不会静默四舍五入。
- 缺失的15分钟位置继续保留NaN与掩码；默认`min_coverage: 1.0`要求每个聚合区间的全部预期样本都有效。
- 可选字段声明了不同原始区间时，本版关闭该字段，不将更粗的利用率冒充15分钟观测。异步多表需先由接入适配器整理为同一时间语义的宽表。
- 主模型可以在内部对已经合法取得的历史功率做因果补齐以满足模型形状，但不会补造监督标签，也不会输出分钟级预测。
- 输入只能使用起报时已完成且已可用的区间。默认延迟15分钟时，00:00起报可使用23:30区间，不能使用23:45区间。聚合可用时刻至少为整个15分钟区间结束加配置延迟。
- 历史覆盖不足会明确返回persistence回退；没有可用功率或最近功率超过两小时陈旧时拒绝预测。

## 4. 简单的“功率主导、多字段辅助”方法

主预测只看历史总功率：

```text
main = 0.5 × Chronos-2(历史功率) + 0.5 × TiRex-2(历史功率)
```

每个可选利用率字段训练一个小型LightGBM，输入为历史功率加该字段的历史滞后/滚动统计，以及已知日历与预测步长，输出同一功率目标的辅助预测。预测时不需要未来GPU/CPU/内存真实值。

```text
final = (1 - α) × main + α × 可用辅助预测的加权平均
0 ≤ α ≤ 0.5
```

- 辅助字段在训练侧至少有96个有效观测且非常量，才训练该分支。
- 字段相对主预测的验证修正收益决定初始权重；再在验证集选择α，候选包含0。没有验证收益就不用辅助修正。
- 三个可选字段最多只有8种存在/缺失组合，各自冻结一个简单权重策略。没有另加TCN、风险专家或跨源编码器。
- 推理时根据字段是否可用、最近观测年龄和近期覆盖率重分配有效权重；陈旧或缺失字段权重为0。
- 全部辅助字段缺失时，最终预测**逐点严格等于**主功率预测。它不意味着任意缺字段时精度都不退步，实际效果由缺字段回放MAPE显示。
- 默认同时要求两种基础模型权重和依赖可用；缺失时明确失败，不静默用别的模型冒充。`main.models: [persistence]`只用于显式轻量诊断，运行记录会如实显示。

这条默认方法符合“多字段辅助主功率预测”。此前的多变量直接输入基础模型、设备分钟网络、作业事件专家属于专项研究路径；本轮将它们从默认软件方法中移出。

## 5. 新数据接入与运行

```powershell
python -m pip install -e ".[backend]"
```

复制并修改`configs/experiments/standard_power.yaml`：

1. `data.path`指定CSV/TSV/Parquet。
2. `data.columns`映射固定字段，缺少可选列无需伪造该列。
3. `data.units`声明原始单位，功率支持W/kW/MW；利用率支持percent/fraction/ratio。
4. `data.interval`声明每行实际表示的区间；`timestamp_position`声明开始或结束，`timezone`解释离线无时区时间。
5. 修改训练、验证、测试截止；它们必须依次递增、落在15分钟网格上。
6. 在`main.weights_cache`指定离线权重缓存，或`main.checkpoints`分别指定两个模型目录。
7. 核对`target`中的来源、测量范围和单位核验状态。`power_domain`只是用户提供的功率范围，不自动宣称facility。

```powershell
python -m scripts.standard_power prepare --config configs/experiments/standard_power.yaml
python -m scripts.run_experiment --config configs/experiments/standard_power.yaml
python -m scripts.run_experiment --results latest
```

标准后端默认历史672点/7天，四种跨度1、16、96、288点。评价步幅`evaluation_stride_points`默认1，即每15分钟一个起点；它仅改变计分起点的密度，不改变输入/输出的15分钟频率。修改评价步幅后必须报告实际起点数，不能与旧结果混称同协议。

已有Seren数据仅需一次显式导入：

```powershell
python -m scripts.standard_power import-acmetrace
python -m scripts.run_experiment --config configs/experiments/standard_acmetrace.yaml
```

导入器只读取现有功率/运行特征/元数据缓存，转换三个可选字段，不重扫原始盘。导入后主后端只需要新宽表与元数据；换其他数据集无需修改预测代码。

## 6. MAPE与缺字段对照

每个跨度的同一组合法起点、真实值和有效掩码上输出：

- Chronos-2、TiRex-2、等权主功率预测`main_power`。
- 各已训练的单字段辅助模型。
- 最终`standard_power`。
- 移除GPU、CPU、内存后的冻结策略预测，以及移除全部辅助字段后的预测。
- persistence参考。

这里只用MAPE评价精度，同时记录起报数、有效点、排除点、独立标签时间数。默认只计`abs(actual)>1.0kW`；阈值可按目标量级预先配置，不能看测试后改。

缺字段对照只移除冻结模型的输入，不重训、不按测试改权重。测试已被查看的Seren结果属于开发回放，接口标准化不等于已证明新中心精度泛化。

```text
results/runs/<run_id>/
├── manifest.json / source_hashes.json
├── data_audit.json / split_audit.json
├── input_feature_selection.csv
├── validation_selection.csv
├── auxiliary_weights.csv          每种缺字段组合的冻结策略
├── frozen_before_test.json
├── predictions.parquet            标准16列，逐点可复算
├── metrics.csv                    所有实际评价方法的MAPE
├── lead_metrics.csv / daily_metrics.csv
├── effective_weights.parquet      每起点实际生效的主/辅权重
├── test_report.json
├── standard_report.md
└── deploy/                        完整独立推理模型包
```

## 7. JSON、HTTP和独立部署

在线接口要求已经标准化的15分钟宽表；原始细粒度数据先用`prepare`聚合。字段平铺，与CSV列名完全一致。

```json
{
  "schema_version": 1,
  "series_id": "center_a",
  "issued_at": "2024-01-01T01:00:00Z",
  "horizons": ["15min", "4h"],
  "observations": [
    {"timestamp": "2024-01-01T00:30:00Z", "total_power_kw": 500, "gpu_utilization": 60}
  ]
}
```

这是最小字段示例；只有一行历史会触发明确的历史不足回退。正常请求应携带模型需要的历史长度，或由上游业务维护并提供历史。

```powershell
python -m scripts.standard_power schema
python -m scripts.standard_power forecast --bundle <run>/deploy --input request.json --output prediction.json
python -m scripts.standard_power serve --bundle <run>/deploy
python -m scripts.standard_power export --bundle <run>/deploy
```

HTTP 提供 `GET /health`、`GET /v1/schema`、`GET /v1/model` 和 `POST /v1/forecast`。预测响应包含各点的 `interval_start`、`interval_end` 和 `total_power_kw`，以及主辅权重、可用辅助字段、历史覆盖率、回退状态、模型版本和目标元数据。

同一服务的根页面提供 CSV 上传、曲线和预测 CSV 下载。上传接口 `POST /v1/forecast-csv` 接收 UTF-8 的 `text/csv`，上限为 10,000 行、8 MiB，使用 15 分钟网格上的带时区区间起点及 kW 数据。起报时间是文件中最后一个区间的结束时间加模型的上报延迟，图中历史只显示起报时可用的观测。页面以北京时间展示曲线，导出文件以 UTC 表示时间戳。

独立导出包包含运行源码、必要权重、最小运行依赖和启动说明，不含训练/测试数据。默认需要基础模型依赖但无需GPU；可部署不代表启动时无需安装依赖。`latest`优先解析已完成的标准后端run，正式复现/部署应显式指定固定路径。

## 8. 验证与历史证据

新的专项测试覆盖时间不能细拆、精确区间边界、缺失标签、单位转换、未知/异常可选字段、训练可用性、未来污染、缺字段权重、冻结恢复、正常CLI、落盘MAPE复算与搬移部署。测试中的persistence/生成数据仅用于工程验证，不作为基础模型真实精度证据。

本轮真实Seren运行结果另见[标准化后端结果](STANDARD_BACKEND_RESULTS.md)；该文件只记录实际完成的run。历史数据研究说明仍保留在原文档中。
