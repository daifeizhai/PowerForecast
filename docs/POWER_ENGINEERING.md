# 15 分钟滚动功率预测工程

本文记录 `工程` 分支的历史流程。文中的配置和命令在该分支运行。

设备级与分钟动态扩展见 [ACMETRACE_RICH.md](ACMETRACE_RICH.md)，最新对比见 [增强结果报告](ACMETRACE_RICH_RESULTS.md)。本页保留聚合基线的通用接口和工作流说明。

本工程保留既有 A/B/C 结果，当前交付目标是可部署、可回放的多变量预测。默认每 15 分钟接收已完成区间的观测，预测下一个区间的平均功率，并提供 4h、24h、3d 连续曲线。没有分钟级标签，不插值制造分钟级精度。

## 运行

```powershell
python -m pip install -e ".[engineering]"
# 路径、覆盖率、上报延迟、时间切分、模型候选均在 YAML 中
python -m scripts.power_engineering prepare --config configs/experiments/power_engineering.yaml
python -m scripts.run_experiment --config configs/experiments/power_engineering.yaml
python -m scripts.power_engineering results
# 扩展训练窗口，逐折验证选型和冻结，再测试；不重复 A/B/C
python -m scripts.power_engineering rolling --config configs/experiments/power_engineering.yaml
python -m scripts.power_engineering serve --bundle latest
python -m scripts.power_engineering export-service --bundle latest
```

可设 `ACMETRACE_RAW_ROOT` 环境变量更换原始数据根目录。已有功率、GPU/CPU/内存/网络缓存优先复用；其余 11 个 Seren monitor 文件只需执行一次 `python -m scripts.prepare_operational_metrics`，生成带哈希的 15 分钟汇总缓存。基础模型权重可在 `foundation.weights_cache` 设置；离线权重缺失会明确记录 unavailable，不自动下载或伪造结果。

`latest` 只引用完成的正式工程 run；滚动折、CPU 冒烟和失败运行不作为默认部署模型。可直接指定固定的 `results/runs/<id>/deploy`。模型目录有文件哈希，重载后先核对预测，再开展测试。复制部署目录、代码及依赖即可在 CPU 使用；生产场景需要由部署方配置网络边界和进程管理。

## 模型与数据使用

- LightGBM 直接多步预测：1/3/7 天历史候选；历史滞后、滚动统计、掩码、距上次观测时间，结合已知日历和预测步长。功率特征按历史功率尺度归一，学习相对残差，用 MAPE 等价权重优化 L1。
- 突变专家：历史功率变化、排队 GPU 需求、提交/启动/活跃作业及设备指标预测变化风险，混合普通预测与突变加权专家。是否作为主模型仅由验证 MAPE 决定。风险分数未经概率校准，不能理解成可靠的事件发生概率。

风险门控的训练事件是未来点相对最近可用功率偏离超过训练阈值，属于水平变化风险；不是该点相邻 15 分钟跳变的概率。相邻点突变的实际误差另用 `ramp_metrics.csv` 评价。
- persistence、日周期、历史功率回退与可用 Chronos-2、TiRex-2、TimesFM 都进入统一候选记录。基础模型先在预先固定的验证起点筛选，满足 MAPE 和 CPU 时延条件才完整验证；未晋级不等于已有完整测试成绩。
- TCN 使用历史序列、掩码和观测年龄，训练时随机丢弃部分特征以适应缺测。NVIDIA 正式训练与 Chronos-2 LoRA 训练独立交接，见 [GPU 说明](../gpu/README.md)。本机 CPU 冒烟不代表实际 CUDA 训练完成。

完整保留 87 天功率网格。基础 8 字段加任务排队/启动、服务器功率分位数和上报比例、GPU 功率及其余 11 个监控汇总，共 27 个候选运行字段。训练期样本不足、常量、极高相关重复字段会被剔除，规则不读取验证/测试数据。每次运行输出逐字段 `input_feature_selection.csv`、逐日 `data_usage_by_day.csv`、覆盖表与原始字段清单。保留早期缺测掩码，不把 CPU/内存/网络缺失当零，也不因它们 7 月才出现而丢掉前面的功率样本。

Kalos 没有可匹配的 cluster-IT 功率标签，且其时段不能用来训练更早的 Seren 预测；因此保留在数据清单中，不强行合成监督标签。原始最终状态、任务实际持续时长、最终 GPU 时间不进入预测。队列/启动事件按发生时刻重放；假设生产调度器能够在事件发生后提供这些事件，上报延迟仍由配置统一约束。

正式切分使用截止前全部合法历史训练，验证选型，测试前冻结。另有 expanding-window 多折回测覆盖更早时段；每折扩展历史后重新训练，前折标签进入后折训练符合实际时间可用性。轻量多折用固定较小搜索空间，作为时间稳定性检查，不能冒充完整候选的多折排名。数据此前已被查看，所有结果称为工程回测，不宣称新盲测或跨中心泛化已证明。

仅报告 MAPE：真实标签有效、预测有限且 `abs(actual)>1.0 kW` 的点计入；被排除数一并保存。同一跨度候选采用完全相同的测试起点和标签掩码，各跨度使用自己的完整合法尾段，避免 3d 限制下一时刻的测试数据。重叠长跨度误差不是独立样本。`lead_metrics.csv`、`daily_metrics.csv` 和 `ramp_metrics.csv` 分别分析步长、日期和突变；突变阈值来自训练期。

## 输入契约与前端接口

所有时间必须带 `Z` 或显式偏移。`timestamp` 是半开区间 `[timestamp,timestamp+15min)` 的开始；`issued_at` 是第一个预测区间开始。聚合必须完成，且已到 `available_at` 才可输入。未指定可用时间时使用区间结束加配置延迟，默认保守延迟 15 分钟。历史长度不足 80% 回退 persistence，距最近功率观测超过两小时拒绝预测。

生产采集延迟应实测后写入训练配置，并重新训练/回测；仅修改上线请求中的可用时间不能代表已验证的新精度。

```json
{
  "schema_version": 1,
  "series_id": "seren",
  "issued_at": "2023-08-01T00:00:00Z",
  "horizons": ["15min", "4h", "24h", "3d"],
  "target": {"unit": "kW", "scope": "it"},
  "observations": [{
    "timestamp": "2023-07-31T23:30:00Z",
    "available_at": "2023-08-01T00:00:00Z",
    "power_kw": 650,
    "features": {"gpu_utilization": 61, "node_cpu_utilization": null,
      "job_active_gpu_num": 1200, "job_queued_gpu_num": 200}
  }]
}
```

通常发送过去 7 天（672 行）或保存在服务 SQLite 中。字段分组如下；准确单位、范围和字段全集以部署模型的 `GET /v1/schema` 为准，不同来源网络/新 monitor 原始单位仍未核验。

| 字段 | 输入约定 |
| --- | --- |
| `power_kw` | 必需键；非负区间平均 kW；缺测为 null |
| `gpu_utilization`, `node_cpu_utilization`, `node_memory_utilization` | 可选，百分比 0–100 |
| `node_ib_receive_rate`, `node_ib_send_rate` | 可选，沿用准备缓存的原始数值单位 |
| `job_active_count`, `job_active_gpu_num`, `job_submitted_count` | 可选，区间活动均值及提交数，按数据注册表 |
| `job_queued_count`, `job_queued_gpu_num`, `job_started_count`, `job_started_gpu_num` | 可选，等待资源与启动活动 |
| `server_power_p10_kw`, `server_power_p90_kw`, `server_reporting_fraction`, `gpu_power_sum_kw` | 可选，历史设备功率分布/覆盖率；与目标不是额外相加关系 |
| `monitor_*` | 可选，DRAM、显存、温度、时钟、计算活动等 11 种设备汇总 |

可选 `feature_available_at` 为各字段单独指定可用时间。未知字段会被忽略并返回警告；要让新字段参与预测，需更新注册表、训练并发布新版本模型。缺少全部运行指标有明确功率模型回退。偏离训练功率尺度时返回域偏移标记，尺度归一不能替代另一中心的实测验证。

`export-service` 输出独立 CPU 服务 zip，只保留选定模型、回退、风险模型及实际需要的权重，附代码、运行依赖和启动命令，不携带训练/测试数据。基础模型未被选中时不会把无用的大权重打进服务包。

| HTTP | 功能 |
| --- | --- |
| `GET /health` | 服务与模型版本 |
| `GET /v1/schema` | 输入 JSON Schema 和字段注册表 |
| `GET /v1/model` | 模型选择、目标定义、跨度及字段 |
| `POST /v1/forecast` | 上述完整历史请求，返回预测，不写历史库 |
| `POST /v1/observations` | 写入已接收观测，默认立即预测下一时刻；`predict:false` 只回填历史 |
| `POST /v1/forecast/latest` | `{series_id, issued_at, horizons}`，使用持久化历史预测 |

观测写入可带 `received_at`；修订必须带真实的新 `available_at`，历史回放仅能看到当时已收到的版本。服务输出每点 `interval_start/end`、`power_kw`、经验残差上下界、`change_risk_score`，以及数据质量、回退、模型版本和目标边界，供后续前端直接展示。经验区间没有保证覆盖率。各跨度独立选型，首点可能不同；前端应按用户选定跨度展示对应曲线。

离线同接口：

```powershell
python -m scripts.power_engineering schema --bundle latest
python -m scripts.power_engineering forecast --bundle latest --input request.json --output prediction.json
```

## 交付边界

Seren 标签是上报服务器求和的 **cluster-IT**，不是完整设施总用电。原始功率按 W 推断后换算 kW，仍为 `unit_verified=false`；其他新 monitor 的原始单位亦未官方核验。任务是功率预测，不能把 kW 当 kWh；区间需按 0.25h 积分才得到能量。没有提前可见信号的随机负载突变无法保证准确预测，应同时展示风险、误差及实时更新结果。
