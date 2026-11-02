# PowerForecast 全工程流程图：从输入数据到预测结果

核对日期：2026-11-01（Asia/Shanghai）。代码基线：`research/power-transfer-v2`，HEAD `9b8bb96`，**同时包含当前工作区尚未提交的实现**。以下描述代码实际路径，不将旧版文档中的阶段状态直接当成当前状态。

本文包含 11 张分层 Mermaid 图。实线表示已实现的执行或数据依赖；虚线表示可选分支、旁路或研究预留，节点文字会进一步注明状态。某路径已实现，不等于已经执行、已证明精度提升或已部署。

当前工程的核心输出是 **15 分钟区间平均功率序列**。Seren 是上报服务器求和的 cluster-IT，保留 `unit_verified=false`；NLR 是五项分表求和的 `facility_derived_kw`。二者不能混称为独立实测设施总功率。

独立可编辑图源：[01总图](diagrams/project_workflow_20261101/01-overview.mmd)、[02数据分流](diagrams/project_workflow_20261101/02-datasets.mmd)、[03基础处理](diagrams/project_workflow_20261101/03-seren-data.mmd)、[04富数据](diagrams/project_workflow_20261101/04-rich-data.mmd)、[05时间契约](diagrams/project_workflow_20261101/05-time-contract.mmd)、[06CPU模型](diagrams/project_workflow_20261101/06-cpu-models.mmd)、[07GPU适配](diagrams/project_workflow_20261101/07-gpu-foundations.mmd)、[08冻结评价](diagrams/project_workflow_20261101/08-freeze-evaluation.mmd)、[09在线服务](diagrams/project_workflow_20261101/09-online-service.mmd)、[10独立实验](diagrams/project_workflow_20261101/10-historical-experiments.mmd)、[11预留研究](diagrams/project_workflow_20261101/11-planned-research.mmd)。

## 1. 总图：全部工程链路

```mermaid
flowchart TB
    subgraph IN[输入数据与配置]
        S["AcmeTrace Seren<br/>IPMI服务器功率、17类设备监控、作业事件"]
        N["NLR ESIF<br/>IT、冷却、HVAC、照明插座、泵功率"]
        M["M100 / UCC / Alibaba / Kalos等<br/>源域面板或候选清单"]
        Y["YAML配置<br/>路径、阈值、切分、延迟、跨度、模型"]
        W["本地预训练权重 / GPU返回权重"]
    end
    S --> D["只读审计与数据适配<br/>时间、设备、范围、缺失、覆盖率、标签边界"]
    D --> P["Seren 15分钟功率与运行特征<br/>保留完整网格和掩码"]
    D --> R["富数据缓存<br/>设备15分钟统计 + 节点分钟面板 + 动态摘要"]
    P --> J["工程数据集装配<br/>作业队列/启动、服务器分布、GPU功率等"]
    R --> J
    Y --> J
    J --> T["按时间切分与可用性检查<br/>训练 → 验证 → 测试"]
    T --> X["ForecastInputs / ForecastBatch<br/>历史值、掩码、可用时间、标签分离"]
    X --> C["CPU候选<br/>LightGBM、突变专家、功率回退、基线"]
    X --> Z["可选零样本候选<br/>Chronos-2 / TiRex-2 / TimesFM"]
    W --> Z
    X -. "只导出训练与验证侧数据" .-> G["独立GPU训练包<br/>文件哈希、代码、配置、节点数据"]
    G --> A["当前默认：节点领域适配<br/>再按跨度适配Chronos-2 / TiRex-2"]
    W --> A
    A --> B["返回中间模型包<br/>验证记录、权重、CPU恢复检查"]
    B --> V["本机重新比较验证MAPE<br/>每个跨度选主模型和回退"]
    C --> V
    Z --> V
    V --> F["保存 → 重载核对 → 哈希冻结<br/>冻结后才进入测试评分"]
    F --> E["同起点、同标签、同掩码回放<br/>从落盘预测复算MAPE"]
    E --> O["离线结果<br/>predictions、metrics、分层表、图、报告、审计"]
    F --> DEP["完整deploy模型包<br/>选定模型、回退、风险模型、元数据"]
    DEP --> API["CPU HTTP / JSON推理<br/>请求校验、可用性过滤、质量与回退判断"]
    API --> OUT["最终在线输出<br/>1 / 16 / 96 / 288点功率曲线<br/>经验上下界、变化风险、质量、版本"]
    N --> NP["NLR独立历史功率实验<br/>Chronos-2、TiRex-2、等权融合、周期基线"]
    NP --> NO["NLR独立预测、指标与图表"]
    M --> REG["源域处理、字段注册与对齐报告"]
    REG -. "研究预留，尚未实现" .-> FUT["无标签跨源预训练 → 目标映射 → 主辅融合"]
    P --> ABC["Seren独立A/B/C与分组消融"]
    ABC --> AO["独立MAPE对照结果"]
```

**读图顺序**：先看 2–5 的数据和时间契约，再看 6–8 的训练、选型、冻结与评价，最后看 9 的服务输出。10–11 解释历史研究链路与预留接口。

## 2. 数据集分流：每份数据到底进入哪里

```mermaid
flowchart LR
    S["Seren IPMI服务器功率<br/>原生约300秒"] --> SL["15分钟cluster-IT标签<br/>目标功率与历史功率输入"]
    S --> NS["节点历史IT功率<br/>节点领域适配 / 历史node_tcn辅助监督"]
    GPU["Seren 17类monitor<br/>GPU、CPU、内存、网络及其他设备指标"] --> SF["聚合运行特征与动态摘要"]
    GPU --> NF["节点分钟面板<br/>供指定节点路径使用"]
    JOB["Seren job trace<br/>submit / start / end / gpu_num"] --> EV["按事件时刻重放<br/>活跃、提交、排队、启动活动"]
    SL --> OP["Seren滚动预测工程"]
    SF --> OP
    EV --> OP
    NF --> AD["可选GPU训练<br/>新基础模型适配 / 历史node_tcn"]
    NS --> AD
    NLR["NLR五个功率分量"] --> NL["15分钟分量均值后求和<br/>facility_derived_kw"]
    NL --> NA["NLR零样本主模型实验<br/>仅历史功率"]
    M100["M100节点硬件遥测<br/>当前源域配置保留原生15分钟"] --> PANEL["无标签长表面板<br/>字段语义、单位、掩码、覆盖率"]
    PANEL --> ALIGN["FieldRegistry语义对齐<br/>共享 / 源独有 / 目标独有 / 不可比"]
    UCC["UCC原生10分钟"] --> UC["审计并保留原生频率<br/>不强造15分钟产品"]
    ALI["Alibaba GPU事件和机器指标"] --> AC["候选审计<br/>不伪造连续监督序列"]
    K["Kalos GPU遥测<br/>无匹配cluster-IT标签"] --> KC["候选登记<br/>不并入Seren有监督训练"]
    GG["Google power_utilization"] --> GC["比例代理任务候选<br/>不能改名为设施kW"]
    SYN["synthetic配置"] --> SM["合成smoke闭环<br/>synthetic=true / research_result=false"]
    ALIGN -. "尚未接通算法" .-> FUT["跨源无标签预训练 / 迁移研究"]
```

| 数据路径 | 已实现的用途 | 需要保留的边界 |
|---|---|---|
| Seren IPMI | cluster-IT 标签、历史功率、节点功率输入/监督 | 上报服务器集合求和，单位推断，非设施总表 |
| Seren monitor | 聚合特征、设备统计、节点分钟输入 | 不同模型消费不同产品，不能说所有模型直接使用原始15秒数据 |
| Seren作业日志 | 时间事件重放后的集群活动 | 无节点ID；最终状态、最终GPU时间和实际总时长不作提前已知输入 |
| NLR | 独立的历史功率零样本实验 | 五项分量之和，不是独立设施总表测量 |
| M100 | 源域长表、分析、字段对齐 | 当前源域配置未批准作为预训练输入；跨源编码器仍仅接口 |
| UCC / Alibaba / Kalos / Google等 | 不同深度的审计、登记或候选研究 | 未接入当前Seren监督预测，不默认具有设施kW标签 |
| 合成数据 | 契约与生命周期工程验证 | 不作为真实预测效果 |

依据：[数据源配置](../configs/datasets/sources.yaml)、[来源注册](../configs/datasets/registry.yaml)、[NLR目标配置](../configs/datasets/nlr_target.yaml)、[工程数据装配](../src/forecasting/data.py)。注册表的早期快照和后续专门数据配置详略不同，实际执行以对应入口读取的配置和实现为准。

## 3. Seren基础数据处理：原始文件到规范15分钟数据

```mermaid
flowchart TB
    RAW["原始快照 / 已准备缓存<br/>ACMETRACE_RAW_ROOT可覆盖原始盘路径"] --> GUARD["输入清单、文件身份与输出路径检查<br/>禁止写入原始目录或覆盖受保护输入"]
    GUARD --> IP["IPMI功率解析<br/>节点ID、时间、非有限值、物理范围、采样覆盖"]
    GUARD --> MT["监控解析<br/>GPU设备ID与节点ID、显式时区、排序/重复检查"]
    GUARD --> JB["作业事件解析<br/>生命周期、submit/start/end、GPU申请数"]
    IP --> PI["节点功率15分钟区间均值<br/>区间为左闭右开，保留coverage与valid"]
    PI --> CO["节点集合与层级审计<br/>Seren交集、IPMI-only、服务器与GPU层级分开"]
    CO --> CL["上报服务器求和<br/>cluster-IT power_kw / power_valid / coverage"]
    MT --> MF["15分钟运行指标汇总<br/>上报设备均值或约定统计，记录覆盖"]
    JB --> JE["事件重放<br/>半开生命周期与区间实际重叠"]
    JE --> JA["作业活动特征<br/>活跃作业、活跃GPU、提交"]
    CL --> GRID["以功率跨度为完整UTC 15分钟网格<br/>不因缺测删行或重新编号"]
    MF --> GRID
    JA --> GRID
    GRID --> MASK["质量门槛<br/>低覆盖/无效值 → NaN + mask<br/>真实利用率0继续保留"]
    MASK --> PP["acmetrace_target_power.parquet<br/>timestamp、site_id、power_kw、power_valid、coverage_ratio"]
    MASK --> FP["acmetrace_target_features.parquet<br/>timestamp、domain_id、feature_name、value、unit、mask、coverage"]
    MASK --> META["metadata / quality / audit<br/>目标范围、单位核验状态、来源、规则、配置"]
    PP --> BASE["prepare_dataset复用规范产物"]
    FP --> BASE
    META --> BASE
    BASE --> EXTRA["补充队列与启动事件<br/>服务器p10/p90、上报比例、历史GPU功率、额外monitor"]
    EXTRA --> CACHE["operational版本化缓存<br/>frame.parquet / metadata.json / complete.json<br/>覆盖表 / 原始字段清单 / 文件哈希"]
```

具体行为：

- 基础装配复用已生成的功率与运行监控缓存，避免每次训练重读大体积原始文件。不同准备步骤仍需各自的输入完整性条件。
- 工程默认功率覆盖门槛 `0.9`、特征覆盖门槛 `0.5`；精确行为以当前YAML和各准备层的配置为准。覆盖不足保留缺测。
- 工程特征的服务器分位数使用经过集合核对的节点队列；这些分布统计的固定节点集合不等于给原cluster-IT标签补造完整设施总量。
- 历史GPU功率只作为辅助输入，不能再加到IPMI服务器IT功率标签上。
- 原始结束时间用于重放历史活动边界，不把未来实际持续时长作为模型提前可见字段。
- `complete.json`及文件哈希用于复用与核对；富缓存配方还记录文件大小/修改时间，但原始monitor内容哈希核验状态会明确保留为未核验，不能把派生文件哈希等同于原始内容已完整核验。

依据：[功率审计](../src/data/acmetrace_power.py)、[监控审计](../src/data/acmetrace_ops.py)、[目标装配](../src/data/acmetrace_target.py)、[工程数据集](../src/forecasting/data.py)、[作业重放](../src/data/acmetrace_multivariate.py)。

## 4. 富数据：哪些信息保留，哪些模型真正使用

```mermaid
flowchart TB
    RAW["Seren全部17类monitor<br/>原始15秒观测，设备ID保留"] --> QC["分块流式读取<br/>时间合法且递增、无重复、无inf、限定标签时间跨度"]
    QC --> VALID["按指标定义有效性<br/>POWER_USAGE非正无效<br/>利用率真实0有效"]
    VALID --> DEV["设备级15分钟张量<br/>每设备均值 / 标准差 / 缺测"]
    VALID --> MIN["节点级分钟张量<br/>均值 / 标准差<br/>GPU_UTIL额外高利用率比例"]
    DEV --> DS["跨设备p10/p90、设备离散度<br/>设备内波动"]
    MIN --> DY["分钟汇总形成区间动态<br/>末端偏移、前后段趋势"]
    DS --> SUM["summary.parquet<br/>17类 × 6项 = 102个动态候选字段"]
    DY --> SUM
    SUM --> CPU["训练侧筛选后的工程特征<br/>LightGBM / 突变专家"]
    SUM --> CF["集群基础模型候选特征<br/>训练侧选择，默认最多16项"]
    MIN --> PANEL["panel.json + 各指标NPY<br/>节点顺序、字段、时间起点、文件清单"]
    IP["已有IPMI服务器功率缓存"] --> NP["node_power.npy<br/>节点15分钟IT功率与缺测"]
    PANEL --> FD["新基础模型节点领域适配<br/>分钟字段在各15分钟区间内汇总<br/>训练侧选最多8项"]
    NP --> FD
    FD --> NEW["节点共享参数学习<br/>再进入集群分跨度适配"]
    PANEL -. "显式历史复现" .-> NT["node_tcn<br/>分钟快速编码 + 集群慢序列<br/>节点间均值/最大池化"]
    NP --> NT
    NT --> LOSS["集群MAPE主损失<br/>下一时刻节点IT功率辅助MAPE"]
    DEV -. "仅保留统计，无直接输入该模型" .-> KEEP["设备统计张量不直接送入node_tcn"]
```

当前富数据描述为 `125280分钟 × 249节点 × 35通道`，外加设备15分钟统计。这里是已生成产物的描述，**不是本次重新扫描原始盘得到的新统计**。原生15秒顺序未完整保留；新基础模型路径进一步在15分钟区间内聚合分钟输入；输出仍是15分钟功率。

节点领域适配使用真实节点IT功率监督，因此与未来研究计划中的“跨源无标签表征预训练”不是同一个阶段。未来节点标签只进入训练目标，不能放入预测输入。

依据：[rich_data.py](../src/forecasting/rich_data.py)、[node_inputs.py](../src/forecasting/node_inputs.py)、[node_sequence.py](../src/forecasting/node_sequence.py)、[foundation_training.py](../src/forecasting/foundation_training.py)。

## 5. 时间、可用性与样本契约

```mermaid
flowchart TB
    FRAME["完整15分钟数据网格"] --> CUT["按配置设时间截止<br/>train_end / validation_end / test_end"]
    CUT --> TR["训练候选窗口<br/>历史与监督标签必须在训练侧合法可用"]
    CUT --> VA["验证候选窗口<br/>用于选参、早停、选模型与经验残差"]
    CUT --> TE["测试候选窗口<br/>冻结后回放，标签仅用于评分"]
    TR --> OR["生成forecast origins<br/>上下文长度L、跨度H、步幅、最低历史覆盖"]
    VA --> OR
    TE --> OR
    OR --> AV["逐字段可用性判断<br/>默认available_at = interval_end + latency<br/>显式available_at不得早于区间结束"]
    AV --> OK{"available_at ≤ origin？"}
    OK -- "否" --> NA["屏蔽该值为NaN<br/>保留观测mask与可用时间"]
    OK -- "是" --> USE["允许作为历史观测"]
    NA --> INPUT["ForecastInputs<br/>past_power [B,L] + valid mask<br/>past_covariates [B,L,F] + mask + available_at<br/>target_timestamps [B,H]"]
    USE --> INPUT
    INPUT --> PRED["predict只接收inputs<br/>输出[B,H]，不接收未来真实标签"]
    LABEL["未来真实功率[B,H]<br/>target_valid_mask"] --> BATCH["ForecastBatch<br/>inputs与targets分离"]
    INPUT --> BATCH
    BATCH --> FIT["fit / 训练损失 / 评价"]
    CUT --> STAT["全局训练统计同样受截止约束<br/>interval_end + latency ≤ train_end"]
    STAT --> PARAM["字段筛选、功率尺度、突变阈值、训练范围"]
```

以默认上报延迟15分钟、起报 `2023-08-01 00:00Z` 为例：

| 观测区间 | 区间结束 | 默认可用时刻 | 在00:00起报时可用？ |
|---|---|---|---|
| `[23:30,23:45)` | 23:45 | 00:00 | 是 |
| `[23:45,00:00)` | 00:00 | 00:15 | 否 |
| `[00:00,00:15)` | 00:15 | 00:30 | 否，也是第一个预测目标区间 |

当前新适配配置的UTC截止：训练 `2023-07-24 00:00`，验证 `2023-08-01 00:00`，测试 `2023-08-09 16:00`。这些是数据切分时间，不是工程运行日期。默认每15分钟起报一次，各跨度保留自己的完整合法测试尾段。

| 输出跨度 | H | 每点间隔 | 新基础模型默认历史长度 |
|---|---:|---|---:|
| 15min | 1 | 15min | 288点 / 3天 |
| 4h | 16 | 15min | 288点 / 3天 |
| 24h | 96 | 15min | 672点 / 7天 |
| 3d | 288 | 15min | 672点 / 7天 |

工程CPU候选上下文另由 `contexts` 选择，当前新适配配置是96/288点；零样本比较上下文由 `foundation.context_points` 配置。这里不把某一类模型的历史长度当成全部模型的统一值。

依据：[contracts.py](../src/forecasting/contracts.py)、[data.py](../src/forecasting/data.py)、[pipeline.py](../src/forecasting/pipeline.py)、[新适配配置](../configs/experiments/power_foundation_adapt.yaml)。

## 6. CPU训练与候选模型内部流程

```mermaid
flowchart TB
    DATA["工程frame + feature_registry"] --> FS["只按训练侧可用数据筛字段<br/>至少96个观测、非常量、去极高相关重复"]
    FS --> AUD["input_feature_selection.csv<br/>保留每个字段入选或剔除原因"]
    FS --> HIST["按窗口提取历史特征<br/>滞后、滚动统计、缺测比例、距上次观测时间"]
    HIST --> NORM["功率相关数值按最近历史功率归一"]
    NORM --> ADD["附加已知信息<br/>预测lead、UTC日内/周内周期编码"]
    ADD --> PAIR["训练origin × lead样本<br/>保留全部origin；按预算抽取部分lead对<br/>首步始终纳入"]
    PAIR --> Y["相对残差标签<br/>(未来功率 - 最近功率) / 历史尺度"]
    Y --> LGB["LightGBM普通回归<br/>L1 + MAPE等价样本权重"]
    Y --> EXP["突变加权回归专家<br/>变化事件样本提高权重"]
    Y --> GATE["变化风险二分类门控<br/>阈值来自训练功率变化"]
    LGB --> BASE["普通未来绝对功率"]
    EXP --> EP["专家未来绝对功率"]
    BASE --> MIX["普通预测 + 风险分数 × 专家修正"]
    EP --> MIX
    GATE --> MIX
    POW["仅历史功率、无运行特征"] --> FB["power_fallback树模型"]
    POW --> PER["persistence<br/>最近可用功率延续"]
    POW --> SEA["seasonal<br/>历史日周期轮廓"]
    WEIGHT["本地冻结基础模型权重"] --> ZERO["Chronos-2 / TiRex-2 / TimesFM<br/>按配置启用，缺失明确unavailable"]
    BASE --> VAL["统一验证origin / 标签 / mask<br/>分跨度计算MAPE"]
    MIX --> VAL
    FB --> VAL
    PER --> VAL
    SEA --> VAL
    ZERO --> VAL
    VAL --> SEL["每跨度选择主模型<br/>另选功率回退、保留persistence与风险模型"]
```

有两种基础模型验证模式：旧工程配置可先在固定验证起点筛选并受时延门槛约束；`full_validation=true` 则执行完整验证，时延单独报告。没有晋级的候选记录 `screened_not_promoted`，依赖或权重缺失记录 `unavailable`，都不能当成已有完整测试成绩。

突变专家的事件目标是未来点相对最近可用功率的水平偏离，风险分数未做概率校准；相邻15分钟实际跳变误差另由 `ramp_metrics.csv` 分析。

依据：[models.py](../src/forecasting/models.py)、[历史特征实现](../src/models/acmetrace_multivariate.py)、[pipeline.py](../src/forecasting/pipeline.py)。

## 7. 当前GPU默认：节点领域适配 → 集群分跨度适配

```mermaid
flowchart TB
    CACHE["已核对的数据缓存 / 可选旧训练包复用"] --> EXPORT["export-gpu<br/>按验证截止与上报延迟裁剪"]
    EXPORT --> PACK["独立训练包<br/>代码、配置、frame、节点分钟NPY、节点IT功率<br/>training_package.json + SHA256"]
    PACK --> CHECK["GPU机器验证包哈希与时间范围<br/>拒绝测试数据与未保护文件"]
    CHECK --> PRE["后端预检<br/>NVIDIA CUDA、依赖版本、微分接口<br/>有限且非零梯度，不更新参数"]
    PRE --> NODE["节点训练池<br/>分钟字段按各自15分钟区间汇总<br/>仅训练侧筛最多8个字段"]
    NODE --> NS["节点共享参数领域适配<br/>真实节点IT功率监督<br/>默认遍历全部合法节点窗口一轮"]
    NS --> DC["每种基础模型的领域检查点"]
    DC --> HS["分别初始化1 / 16 / 96 / 288点集群任务"]
    CF["集群训练侧候选字段<br/>按质量与相关性选最多16项"] --> HS
    HS --> CH["Chronos-2<br/>rank=8 LoRA适配"]
    HS --> TI["TiRex-2<br/>冻结骨干，仅训练原输出头"]
    CH --> LOSS["掩码MAPE<br/>集群abs(y)大于1；节点大于0.01"]
    TI --> LOSS
    LOSS --> STEP["梯度累积与优化器更新<br/>逐步日志、用时、采样审计"]
    STEP --> CP["保存step检查点<br/>参数、优化器、随机状态、采样位置、身份哈希"]
    CP -. "显式恢复，写入新run" .-> STEP
    STEP --> EV["每50步检查固定32个验证起点<br/>按验证MAPE早停并恢复最佳权重"]
    EV --> FULL["完整验证：适配模型 vs 原始零样本<br/>同字段、历史、跨度、推理选项、起点"]
    FULL --> WIN{"适配模型验证MAPE更低？"}
    WIN -- "是" --> TUNED["保留适配候选"]
    WIN -- "否" --> ZERO["保留零样本候选"]
    TUNED --> CPU["导出并用CPU重载核对预测"]
    ZERO --> CPU
    CPU --> MID["GPU中间deploy<br/>不含训练数据与优化器<br/>附验证表、日志、恢复检查"]
    MID --> LOCAL["带回本机 --gpu-bundle<br/>拒绝CPU smoke；校验数据/截止身份"]
    LOCAL --> REVAL["与CPU树模型、回退及零样本一起重新验证"]
    REVAL --> FINAL["正常工程完整deploy<br/>冻结后测试，再按固定版本部署"]
    PACK -. "显式历史复现" .-> OLD["tcn / node_tcn训练<br/>不进入新默认foundation或all"]
```

必须区分三个包：

1. **训练交接包**：有训练/验证数据与训练代码，不含测试标签。
2. **GPU返回中间deploy**：只完成GPU候选内部的验证选择；不能直接当作HTTP完整服务包。
3. **本机正常工程deploy**：重新参加本机统一验证，附主模型、回退、风险、目标定义和冻结信息，可供服务加载。

当前默认 `foundation` / `all` 只训练 Chronos-2、TiRex-2。`tcn` / `node_tcn` 保留源码、历史结果和显式执行能力。

新流程代码与CPU最小链路已实现；**新版正式NVIDIA精度尚待执行**。旧GPU返回包已经过审计，包含TCN、node_tcn和旧Chronos LoRA；其中没有TiRex训练结果，也不是上述新两阶段方案的效果证据。

恢复会核验数据、模型、阶段、设置与基座身份。只有保留所需基座、源领域检查点、PT及其同名JSON等材料时，才能恢复最近保存步骤；不能把旧返回包没有的优化器状态描述为可恢复。

依据：[gpu.py](../src/forecasting/gpu.py)、[foundation_training.py](../src/forecasting/foundation_training.py)、[训练启动器](../gpu/train.ps1)、[新训练说明](FOUNDATION_ADAPTATION.md)、[旧返回包审计](../results/returned_training_audit/20261101_3f5b9f/REVIEW.md)。

## 8. 离线选型、冻结、测试与结果生成

```mermaid
flowchart TB
    CFG["配置 + 代码哈希 + 数据身份"] --> RUN["创建唯一run目录<br/>manifest、环境、seed、目标定义"]
    RUN --> TRAIN["训练侧拟合 / 零样本加载 / 导入GPU候选"]
    TRAIN --> VAL["验证期搜索与比较<br/>每个跨度取最低验证MAPE"]
    VAL --> RES["验证残差q05 / q95<br/>供服务经验区间使用"]
    VAL --> CHOICE["确定selected / fallback<br/>emergency_fallback / change_risk"]
    CHOICE --> SAVE["保存模型状态与必要基础权重"]
    SAVE --> RESTORE["重新加载<br/>验证前缀预测allclose一致"]
    RESTORE --> BUNDLE["deploy/bundle.json<br/>模型索引、字段、上下文、跨度、目标、文件SHA256"]
    RES --> BUNDLE
    BUNDLE --> FROZEN["frozen_before_test.json<br/>冻结配置、源码、数据身份、选型与bundle哈希"]
    FROZEN --> VERIFY["核验包与引用文件<br/>丢弃内存训练模型，重新加载"]
    VERIFY --> TEST["测试回放<br/>各跨度自己的合法尾段<br/>同跨度所有冻结候选使用相同起点与标签"]
    TEST --> PRED["predictions.parquet<br/>标准16列逐点预测"]
    PRED --> DISK["从磁盘重新读取预测<br/>与内存计算结果严格核对"]
    DISK --> SCORE["MAPE + 有效/排除数<br/>origin数、独立标签时间数"]
    SCORE --> TABLES["metrics.csv<br/>lead_metrics.csv / daily_metrics.csv / ramp_metrics.csv"]
    SCORE --> FIG["figures/回放曲线<br/>engineering_report.md"]
    VERIFY --> AUDIT["data_audit / split_audit / test_report<br/>字段筛选、每日数据使用、覆盖、来源清单"]
    TABLES --> DONE["manifest status=completed<br/>控制台统一结果表"]
    FIG --> DONE
    AUDIT --> DONE
    CFG -. "rolling旁路" .-> FOLDS["扩展窗口时间折<br/>每折重新训练 → 验证选型 → 冻结 → 测试"]
    FOLDS --> ROLL["results/rolling<br/>fold_metrics、逐点预测、汇总MAPE"]
```

当前Seren工程精度口径为 MAPE：真实标签有效、预测有限、`abs(actual)>1.0` 的点进入评价，排除点同时记录。长跨度预测窗会重叠，因此逐点误差数不等于独立样本数。历史研究NLR路径还输出WAPE/MAE/RMSE，不能把这些指标表的口径和Seren工程表混为一套。

普通工程路径在完整准备frame中保留历史测试数据，但拟合、训练侧统计和候选选择通过时间约束隔离测试；冻结后的评分代码才读取测试目标。GPU交接包则进一步物理排除测试数据。

当前rolling实现关闭基础模型和GPU，用较小固定树模型搜索检查时间稳定性；它不是新基础模型的完整多折GPU评估。测试时可使用该起报时刻之前已经可见的新观测历史，不使用该起报时刻之后的真实输入。

依据：[pipeline.py](../src/forecasting/pipeline.py)、[rolling.py](../src/forecasting/rolling.py)、[artifacts.py](../src/evaluation/artifacts.py)。

## 9. 在线服务：请求如何变成最终JSON

```mermaid
flowchart TB
    DEP["显式选定完整deploy版本"] --> LOAD["ForecastRuntime<br/>校验bundle及模型文件哈希，按需加载模型"]
    LOAD --> HEALTH["GET /health、/v1/schema、/v1/model<br/>版本、输入契约、字段、目标、跨度"]
    DIRECT["POST /v1/forecast<br/>请求携带完整集群历史"] --> VALID["JSON请求校验<br/>series_id、时区、15分钟网格、唯一时间、数值范围、目标边界"]
    ING["POST /v1/observations<br/>已完成且已收到的观测或修订"] --> STORE["SQLite追加版本<br/>series / timestamp / available_at<br/>同可用时刻冲突修订拒绝"]
    STORE --> AUTO["默认立即预测；predict:false仅写入"]
    LATEST["POST /v1/forecast/latest<br/>指定series / issued_at / horizons"] --> READ["查询历史版本<br/>只取available_at不晚于起报的最新修订"]
    AUTO --> READ
    STORE --> READ
    READ --> VALID
    NODE["可选node_observations<br/>node_power_observations"] --> ATTACH["节点输入契约校验<br/>分钟区间/节点功率区间、字段、节点与可用时间"]
    VALID --> INPUT["与离线一致的build_inputs<br/>不可用观测屏蔽，未知字段忽略并提示"]
    INPUT --> QUALITY{"逐跨度质量判断"}
    QUALITY -- "没有可用功率或功率陈旧超过2小时" --> REJECT["拒绝预测，返回错误"]
    QUALITY -- "历史覆盖不足80%" --> PER["紧急persistence回退"]
    QUALITY -- "运行指标缺失或必要节点输入缺失" --> FB["验证选定的历史功率回退"]
    QUALITY -- "功率尺度显著偏离训练范围" --> SHIFT["域偏移标记 + 功率回退"]
    QUALITY -- "满足输入要求" --> MAIN["该跨度验证选定的主模型"]
    ATTACH --> MAIN
    MAIN --> PRED["按冻结跨度推理<br/>校验有限值，非负截断"]
    PER --> PRED
    FB --> PRED
    SHIFT --> PRED
    LOAD --> QUALITY
    PRED --> RISK["附加变化风险<br/>独立风险模型或专家风险输出"]
    RISK --> RANGE["附加验证残差经验上下界<br/>q05 / q95，不保证覆盖率"]
    RANGE --> JSON["最终JSON<br/>schema_version、issued_at、frequency、model_version、target<br/>forecasts按跨度列出points与data_quality，附warnings"]
    JSON --> UI["后续前端消费接口<br/>曲线、区间、风险、回退与版本展示"]
```

当前SQLite只持久化**集群**观测。节点分钟历史与节点功率上下文由调用方随请求提供；节点采集代理和节点分钟持久化尚未实现。HTTP服务代码已实现，图中前端是下游消费者，不能据此声称完整生产采集、定时调度或前端页面已经交付。

服务按四个跨度分别选模型，短跨度首点与长跨度首点可能不同。后续界面应展示用户所选跨度的对应曲线。

最终单个预测点的结构：

```json
{
  "lead": 1,
  "interval_start": "2023-08-01T00:00:00Z",
  "interval_end": "2023-08-01T00:15:00Z",
  "power_kw": "number：预测区间平均功率",
  "lower_kw": "number：经验下界",
  "upper_kw": "number：经验上界",
  "change_risk_score": "number：可用时返回的未校准风险分数"
}
```

上例用字符串说明数值含义，**不是可直接提交的真实预测响应，也不是实验结果**。实际接口中这些值为数值。若要由功率计算能量，需按每点 `power_kw × 0.25h` 积分，不能把kW列直接标成kWh。

依据：[service.py](../src/forecasting/service.py)、[contracts.py](../src/forecasting/contracts.py)、[node_inputs.py](../src/forecasting/node_inputs.py)、[deployment.py](../src/forecasting/deployment.py)。

## 10. 历史与独立实验：NLR主模型、Seren A/B/C、合成smoke

```mermaid
flowchart TB
    subgraph NLR[NLR Stage 1 / Stage 2 独立历史功率链路]
        N0["NLR原始五项分量"] --> N1["prepare_target_power<br/>15分钟均值、完整网格、分量求和、coverage与mask"]
        N1 --> N2["processed_target_power.parquet<br/>target_metadata / target_quality"]
        N2 --> N3["analyze_power<br/>曲线、典型日、ACF、爬坡、峰谷、覆盖率"]
        N2 --> N4["run_power_main<br/>14天历史1344点，D14开发 / D22起测试协议"]
        N4 --> N5["Chronos-2 P50 / TiRex-2 P50<br/>固定0.5 / 0.5等权融合"]
        N4 --> N6["前一天同刻 / 前三天均值基线"]
        N5 --> N7["4h / 8h / 24h / 3d<br/>可选7d；同起点同标签比较"]
        N6 --> N7
        N7 --> N8["逐点预测、MAPE/WAPE/MAE/RMSE<br/>origin / daily / improvements / figures"]
    end
    subgraph ABC[Seren A/B/C 独立多变量实验]
        A0["规范Seren功率与运行特征<br/>使用7月以后共同覆盖段"] --> A1["A：仅历史功率<br/>B：功率加GPU<br/>C：功率加全部8项运行特征"]
        A1 --> A2["C_no_gpu / cpu / memory / network / jobs<br/>加persistence参考"]
        A2 --> A3["acmetrace_lightgbm<br/>训练选参 → 验证 → 冻结与重载"]
        A3 --> A4["4h / 24h / 3d<br/>逐行公平性核对、仅MAPE、消融与图表"]
    end
    subgraph SMOKE[通用契约与smoke工程链路]
        S0["synthetic配置与合成数据"] --> S1["DatasetSpec / FeatureSpec / TargetSpec<br/>TraceGrid / Protocol / OriginPlan"]
        S1 --> S2["ForecastInputs / ForecastBatch<br/>seasonal_naive / three_day_mean"]
        S2 --> S3["development / finalize / final-test / smoke<br/>冻结凭据、哈希校验、重载、评分复算"]
        S3 --> S4["synthetic=true<br/>research_result=false"]
    end
```

这里A/B/C是Seren输入特征对照，**不是**研究任务书中“A历史功率主模型、B无标签预训练、C目标映射、D融合”的阶段命名。两个命名体系应按上下文区分。

旧通用模型注册表中的 `lightgbm` 仍可为planned占位；独立已实现名称为 `acmetrace_lightgbm`，工程候选则由 `forecasting/models.py` 自己管理。不能仅看到旧注册表就判断当前工程没有树模型。

依据：[run_power_main.py](../scripts/run_power_main.py)、[power_run.py](../src/evaluation/power_run.py)、[Seren A/B/C评估](../src/evaluation/acmetrace_multivariate.py)、[通用入口](../scripts/run_experiment.py)、[模型接口注册](../src/models/interfaces.py)。

## 11. 研究预留：当前还没有接通的跨源主辅融合

```mermaid
flowchart LR
    S["源域运行指标<br/>已完成部分处理/登记/字段对齐"] -.-> P["PretrainBatch契约<br/>无标签输入容器已实现"]
    P -. "planned" .-> E["resource_encoder.py<br/>无标签多源表征预训练：仅接口"]
    E -.-> R["历史运行表征"]
    R -. "planned" .-> M["target_mapping.py<br/>目标域有监督功率映射：仅接口"]
    T["目标域历史与监督标签"] -.-> M
    M -.-> AUX["辅助功率预测：预期输出"]
    MAIN["已实现的独立历史功率预测路径"] -.-> F["fusion.py<br/>研究主辅融合：仅接口<br/>全局融合权重None"]
    AUX -.-> F
    F -.-> FUT["未来融合预测<br/>当前不能产出此链路的实验结论"]
```

新基础模型的“节点监督领域适配”、CPU突变专家的“风险门控混合”、NLR的“两个基础模型等权平均”，均有各自的真实实现，但都不自动补齐这条尚未实现的跨源无标签预训练、目标映射和主辅融合链路。

`power_backbone.py` 的抽象占位也仍为planned；其存在不代表独立的零样本、树模型或工程预测路径未实现。判断状态应落到具体模块和入口。

依据：[resource_encoder.py](../src/models/resource_encoder.py)、[target_mapping.py](../src/models/target_mapping.py)、[fusion.py](../src/models/fusion.py)、[registry.py](../src/data/registry.py)。

## 12. 入口与最终产物索引

| 操作 | 正常入口 | 主要输出 |
|---|---|---|
| NLR目标准备 | `python -m scripts.prepare_target_power --config configs/datasets/nlr_target.yaml` | 目标功率、metadata、quality |
| 源域准备 | `python -m scripts.prepare_source_features --config configs/datasets/sources.yaml` | 源域长表、字段注册与质量报告 |
| Seren功率/监控审计 | `scripts.audit_acmetrace_power` / `scripts.audit_acmetrace_ops` | 15分钟功率缓存、监控缓存、审计 |
| Seren目标装配 | `python -m scripts.prepare_acmetrace_target --config configs/datasets/acmetrace_target.yaml` | 目标功率、特征、元数据 |
| 扩展monitor准备 | `python -m scripts.prepare_operational_metrics` | 其余监控的聚合缓存 |
| 富数据准备 | `python -m scripts.prepare_rich_acmetrace --config configs/experiments/power_rich.yaml` | 设备统计、分钟面板、动态摘要 |
| 工程数据装配 | `python -m scripts.power_engineering prepare --config configs/experiments/power_engineering.yaml` | `data/processed/operational/<identity>/` |
| 增强CPU工程 | `python -m scripts.run_experiment --config configs/experiments/power_rich.yaml` | 完整run、验证表、冻结、预测、deploy |
| 完整零样本比较 | `python -m scripts.run_experiment --config configs/experiments/power_foundation_complete.yaml` | 完整基础模型验证/测试对照 |
| 新GPU训练包 | `python -m scripts.power_engineering export-gpu --config configs/experiments/power_foundation_adapt.yaml --output exports/gpu_foundation` | 训练文件夹与zip，不含测试标签 |
| GPU机器训练 | 在新包目录运行 `powershell -ExecutionPolicy Bypass -File gpu/train.ps1` | GPU run、日志、检查点、中间deploy |
| 返回GPU候选接入 | `python -m scripts.run_experiment --config configs/experiments/power_foundation_adapt.yaml --gpu-bundle <返回deploy>` | 本机统一验证、冻结、回放与完整deploy |
| 多折回测 | `python -m scripts.power_engineering rolling --config configs/experiments/power_engineering.yaml` | 分折与汇总结果 |
| 已有结果展示 | `python -m scripts.run_experiment --results <run目录>` | 对应实验的统一结果表，不重训 |
| 服务包导出 | `python -m scripts.power_engineering export-service --bundle <完整deploy>` | 最小依赖、代码、选定权重、启动说明、zip |
| HTTP服务 | `python -m scripts.power_engineering serve --bundle <完整deploy>` | 本地HTTP预测服务 |
| 离线JSON预测 | `python -m scripts.power_engineering forecast --bundle <完整deploy> --input request.json --output prediction.json` | 同契约JSON响应 |
| NLR历史实验 | `python -m scripts.run_power_main --config configs/experiments/power_main_v1.yaml` | NLR独立run |
| Seren A/B/C | `python -m scripts.run_experiment --config configs/experiments/acmetrace_multivariate.yaml` | 独立特征对照与消融run |
| 合成smoke | `python -m scripts.run_experiment --config configs/smoke.yaml --demo --horizon 24h` | 合成冻结重载测试闭环 |

工程run产物示意：

```text
results/runs/<UTC时间>_<ID>/
├── manifest.json                 状态、配置、环境、seed、目标和用途
├── source_hashes.json            当前实际Python源码身份，包含未提交实现
├── data_audit.json               数据来源、准备身份、标签与覆盖边界
├── split_audit.json              训练/验证/测试窗口与重叠说明
├── input_feature_selection.csv   训练侧字段筛选原因
├── data_usage_by_day.csv          每日可用数据使用记录
├── data_coverage.csv             字段覆盖与缺失
├── raw_metric_inventory.csv      原始指标清单及使用状态
├── validation_selection.csv      搜索、筛选失败原因和最终验证选择
├── frozen_before_test.json       冻结配置/源码/数据/模型包身份
├── predictions.parquet           逐点预测，可独立复算
├── metrics.csv                   各跨度各模型MAPE与计数
├── lead_metrics.csv              按预测lead分层
├── daily_metrics.csv             按UTC目标日分层
├── ramp_metrics.csv              按实际相邻点突变筛选后的误差
├── test_report.json              重载、包校验、落盘复算检查
├── engineering_report.md         运行报告与结果边界
├── figures/                      可选预测回放图
└── deploy/
    ├── bundle.json               每跨度主模型、回退、风险与文件哈希
    ├── metadata.json             字段、目标、节点契约等
    ├── models/*.json             可恢复模型状态/基础模型引用
    └── weights/                  实际需要的基础模型权重
```

`predictions.parquet`的16列：`run_id, dataset_id, domain_id, scope, label_origin, synthetic, model, protocol_id, horizon, origin_timestamp, timestamp, lead, actual, predicted, unit, valid_label`。

`latest`只代表相应入口解析到的最近完成run，不代表验证最优或已审核生产版本。需要固定复现或部署时显式传入run/deploy路径。

## 13. 本图的核对范围

本次只读核对当前README、配置、核心代码与已有GPU审计报告，新增本文及对应11份Mermaid源文件；没有启动训练、重新解析原始数据、覆盖结果、切换分支或更换部署模型。图中的数值配置来自当前配置，已有数据规模与历史执行状态来自已保存文档/产物描述，不作为本次新实验结果。

当前仍待完成：新版正式NVIDIA训练与多折GPU验证、独立新时段或跨中心泛化、节点分钟数据的自动持久化采集、研究预留跨源编码/映射/主辅融合。具体生产部署与下游前端建设另按实际环境实施。
