# AcmeTrace 设备与区间动态增强

本文记录 `工程` 分支的历史流程。文中的配置和命令在该分支运行。

本轮保留早期集群聚合基线，重新利用原始数据中的设备差异和区间内变化。原始文件保持只读，不能把读过的字节数等同于真正进入模型的信息量。

## 实际实现

`rich_data.py` 流式处理 Seren 的全部 17 类 monitor 文件，原始大小合计 66.98 GB。作业日志和 IPMI 派生功率继续复用已有可审计产物。已有均值缓存无法恢复设备差异，因此本轮重新读取原始 monitor，随后复用新的富数据缓存。

- 每个原设备保留 15 分钟均值和标准差；没有把所有 GPU 先压成一列。设备 ID 与缺测保留。
- 每节点保留分钟均值、标准差，GPU 利用率额外保留高利用率样本比例。分钟标准差由区间内全部有效 15 秒样本及设备值计算，包含局部动态与设备离散程度。
- CPU 训练增加跨设备 p10/p90、离散程度、设备内波动、区间末端偏移、前后段趋势，共 102 个候选动态字段。
- GPU 新增 `node_tcn`：共享节点时间编码器、节点间均值/最大值池化，与集群慢时间序列结合；使用集群 MAPE 主损失及下一时刻节点 IT 功率的辅助 MAPE。节点编码器权重共享，不依赖固定节点顺序。

Seren 当前节点分钟面板为 **125,280 × 249 × 35**，NPY 约 4.37 GB；设备 15 分钟统计约 1.79 GB。两者用途不同，不能相加冒充独立训练信息量：CPU 增强特征使用设备统计；节点 GPU 模型直接使用分钟面板、历史节点功率和集群历史。设备统计张量没有直接输入当前节点 GPU 模型。

节点功率辅助标签来自原 IPMI 服务器功率，GPU 功率没有充当节点 IT 标签。未来节点功率只进入训练损失；预测时只能使用已完成、已上报的历史。模型不会用未来真实上报节点集合去筛选或求和预测。

## 数据边界

输出仍为 15 分钟区间平均 cluster-IT 功率。保留一分钟输入不等于声称有分钟级 IT 标签。原生 15 秒的精确顺序仍未完整建模；当前用均值、标准差与趋势保留部分高频信息，不声称穷尽原始数据的全部信息。

所有文件都被读取，但标签结束之后的遥测不能进入更早的训练/测试；Kalos 没有匹配的 IT 功率标签，也未拼成 Seren 的监督样本。GPU 包只携带验证截止前可用的数据，不包含最终测试标签。新增节点监督样本不等于新增独立集群样本，集群功率时间轴仍是 8,352 个 15 分钟位置。

POWER_USAGE 的非正读数作为无效/离线，保留缺测；利用率真实零值保留。缓存版本 2 修正了这一策略，复用其他 16 类未受影响的中间产物，仅重读 POWER_USAGE。覆盖不足、设备不在某字段覆盖范围和未到上报时间，都不会填成真实零值。原始单位仍未官方核验。

## 运行与 GPU 交接

```powershell
python -m scripts.prepare_rich_acmetrace --config configs/experiments/power_rich.yaml
python -m scripts.run_experiment --config configs/experiments/power_rich.yaml
python -m scripts.power_engineering export-gpu --config configs/experiments/power_rich.yaml --output exports/gpu_rich
```

队友解压新包，推荐先只训练节点模型：

```powershell
powershell -ExecutionPolicy Bypass -File gpu/train.ps1 -Engine node_tcn
```

Linux：`ENGINE=node_tcn bash gpu/train.sh`。默认节点 batch=4、宽度=8、分钟上下文=60，GPU 可根据显存调整 `node_gpu` 配置。配置在导出前冻结；更换配置应重新生成包。正式运行要求 NVIDIA CUDA，不会静默退到 CPU。

显式 CPU 冒烟：`python -m scripts.power_engineering train-gpu --package <包目录> --engine node_tcn --cpu-smoke`。只运行下一时刻的一轮，不能当正式效果或 NVIDIA 验证。模型状态里的 `fit_audit` 记录唯一分钟窗口覆盖、实际有限特征值及有效节点辅助目标数量，不将重叠窗口累计为独立样本。

把队友打印的 `deploy` 目录带回：

```powershell
python -m scripts.power_engineering run --config configs/experiments/power_rich.yaml --gpu-bundle <队友返回目录>
```

数据身份、时间截止、面板清单及文件哈希需要一致。随后在验证集比较候选、冻结，再对本地测试回测。CPU 冒烟模型不能作为正式 GPU 候选导入。

## 基础模型完整比较

```powershell
python -m scripts.run_experiment --config configs/experiments/power_foundation_complete.yaml
```

Chronos-2、TiRex-2 对全部合法验证和测试起点运行，取消旧 250 ms 晋级门槛；最大跨度预测按起点缓存，各跨度使用相同预测前缀，避免重复 CPU 计算。精度仍只用 MAPE，时延另行报告。这个配置用于完整基础模型比较，使用原聚合集群历史；节点分钟面板由 node_tcn 使用，不假称所有模型都直接吃了面板。

## 节点模型的推理接口

旧 `observations`、历史功率回退及接口保持兼容。节点模型使用附加字段：

```json
{
  "node_observations": [{
    "timestamp": "2023-08-01T00:00:00Z",
    "available_at": "2023-08-01T00:16:00Z",
    "nodes": {"10.140.1.10": {"GPU_UTIL__mean": 50, "GPU_UTIL__std": 20, "GPU_UTIL__high_fraction": 0.2}}
  }],
  "node_power_observations": [{
    "timestamp": "2023-07-31T23:45:00Z",
    "available_at": "2023-08-01T00:15:00Z",
    "node_id": "10.140.1.10", "power_kw": 3.1
  }]
}
```

它们与标准集群 `observations/issued_at/series_id/horizons` 放在同一请求中。分钟时间标记 `[t,t+1min)`；节点功率标记 `[t,t+15min)`。每条都必须完成并到达 available_at。分钟指标沿用未核验的原始单位，`POWER_USAGE__mean` 仍是原始 GPU 读数单位，`node_power_observations` 才是推断换算后的 kW。

字段全集和节点列表由 `/v1/schema` 的 `node_input_contract` 提供。通常携带模型需要的 60 个已可用分钟及历史节点功率；缺少节点分钟输入时明确回退功率模型。节点输入的默认 HTTP 上限为 64 MiB，可用 `service.max_request_bytes` 配置。

当前 SQLite 只持久化集群观测，节点上下文仍由调用方随每个请求提供；`/v1/forecast`、`/v1/forecast/latest` 和带预测的 `/v1/observations` 均可携带。节点分钟持久化/采集代理尚未实现，不把它算成已经完成的自动节点数据接入。后续前端只消费预测 API，设备数据整理应由后端采集适配器完成。

## 当前验收边界

节点模型代码、结构化数据、GPU 训练脚本和 CPU 训练/重载/防泄漏测试已实现。正式 NVIDIA 训练及节点模型的最终测试收益仍需真实执行后确认。CPU 增强特征与完整基础模型的实际结果另见本轮结果报告；增加字段或字节数本身不构成预测改善证据。
