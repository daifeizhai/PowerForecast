# Chronos-2 / TiRex-2领域适配（2026-11-01）

本文记录 `工程` 分支的历史流程。文中的配置和命令在该分支运行。

TCN不再进入默认训练，源码和已有结果保留。新默认`foundation`和`all`均只训练Chronos-2、TiRex-2；显式`tcn`/`node_tcn`供历史复现。

## 为什么训练后退步

Seren功率时间网格只有87天，CPU/内存/网络在训练段只有约23天；大量重叠窗口不等于独立工况。返回TCN的长跨度模型常在早期达到最佳，后续验证误差上升。旧Chronos将113个协变量直接输入单条集群序列，固定训练至最终步骤，没有按验证MAPE恢复中途最佳状态，并使用288点预测的前缀代替各跨度。上述是已观察到的限制，不能据此断言某一种模型必然更优。

## 实际实现

1. 两个模型先做合成短输入的有限、非零梯度预检，不更新参数；缺CUDA、TiRex编译工具或梯度接口时先失败。
2. 复用节点分钟面板和服务器IT功率。35个分钟字段在各自已完成的15分钟区间内汇总，按训练侧质量与下一功率相关性最多保留8项。节点序列共享参数做领域适配，默认遍历一轮所有符合历史覆盖要求的窗口，审计实际节点、窗口和不同节点标签单元数。缺失保留NaN，不插值分钟IT标签，不声称保留原生15秒顺序。
3. 从领域权重分别适配1/16/96/288点的集群预测；短跨度历史288点、长跨度672点，可配置。聚合及动态候选同样只按训练数据筛选，最多16项。
4. Chronos-2采用rank=8 LoRA；TiRex-2冻结骨干、训练原输出头，使用0.3.0版`_predict_once(..., preserve_grad=True)`，不额外接TCN。TiRex接入历史协变量，未来观测协变量为空。
5. 直接优化掩码MAPE。集群abs(y)>1kW；节点辅助任务abs(y)>0.01kW，节点分数不冒充集群结果。每50个优化器步骤在固定32个覆盖验证段的起点检查MAPE、早停并保留最佳状态；输出逐步日志、用时和估计剩余时间。
6. 完整验证阶段比较最佳适配模型与原始零样本模型，输入字段、历史、跨度、推理选项和预测起点相同。微调更差时保留零样本候选；**这只是验证期防退步，不保证未来测试改善**。保存逐日MAPE和两组完整验证预测。
7. 导出后以CPU重新加载并核对预测，再接回正常工程比较、冻结、回放和服务导出。旧TiRex冻结状态缺少新标记时仍恢复为原单变量路径，不改变历史预测语义。

## 导出和训练

```powershell
python -m scripts.power_engineering export-gpu --config configs/experiments/power_foundation_adapt.yaml --output exports/gpu_foundation
```

原始盘未挂载而旧交接数据仍在时，显式复用哈希已验证的真实数据（新旧时间划分、延迟和质量阈值必须一致）：

```powershell
python -m scripts.power_engineering export-gpu --config configs/experiments/power_foundation_adapt.yaml --output exports/gpu_foundation --reuse-package exports/gpu_rich/20261030T145629Z_3f5b9f
```

队友解压**新包**到新目录，使用Python3.11/3.12和兼容GPU环境：

```powershell
powershell -ExecutionPolicy Bypass -File gpu/train.ps1
# 单独训练：加 -Engine chronos2 或 -Engine tirex2
```

Linux：`bash gpu/train.sh`，或`ENGINE=chronos2 bash gpu/train.sh`。

脚本安装Python依赖，不安装驱动、CUDA Toolkit和Windows MSVC。TiRex CUDA路径需Ampere及更新GPU和编译工具链，RTX4060符合架构要求但仍需检查Toolkit。固定`tirex-2==0.3.0`内部接口和Chronos2.3.2；不可擅自升级内部API。`-TorchIndex`/`TORCH_INDEX_URL`可更换兼容Torch wheel。

模型可自动下载。离线可设置`CHRONOS2_CHECKPOINT`、`TIREX2_CHECKPOINT`，或配置`foundation.weights_cache`。`ACMETRACE_RAW_ROOT`覆盖原始盘根目录，其他缓存/数据路径在配置中指定。导出复用现有产物，不重新解析几十GB原文件；训练包不含测试数据。

默认完整节点遍历有实际计算成本，会先打印窗口和步数。可用`node_max_steps`做预算试跑，但audit会显示未遍历完，不能称为全量训练。`-CpuSmoke`只验证最小链路，不能导入为正式GPU候选。不在未实测吞吐前承诺训练小时数。

## 产物和恢复

- `backend_preflight.json`：依赖版本、设备与梯度检查。
- `training_settings.json`和两类`feature_selection.csv`：参数与训练侧字段筛选。
- `*_node_training/audit.json`：真实节点、窗口和不同节点标签单元数。
- `*_training/training.jsonl`：逐优化器步骤记录。
- `*_training/step_XXXXXX.pt`及同名JSON：训练参数、优化器、采样顺序/位置、随机状态和哈希；`latest.json`指向最新保存步骤。
- `validation_models.csv`、`validation_by_day.csv`、`*_validation.npz`：完整验证对照及预测。
- `*_CPU_restore.json`：保存权重到CPU推理的一致性检查。
- `deploy/`：带回数据机器的中间模型包，不含训练数据和优化器。

原机保留基座及节点领域检查点目录时，可恢复已保存步骤并创建新run，保留旧run：

```powershell
powershell -ExecutionPolicy Bypass -File gpu/train.ps1 -SkipInstall -ResumeCheckpoint results/gpu_runs/<旧run>/<阶段_training>/step_000100.pt
```

恢复集群阶段只继续对应模型/跨度；要求数据、设置、基座、阶段和设备一致。换机器或路径不能假定原绝对基座路径可用。硬杀进程只能回到最近保存步骤。PT、同名JSON及源领域检查点应一起保留。

把整个deploy带回本机，附manifest、验证表和训练日志，不发送虚拟环境/pip缓存：

```powershell
python -m scripts.power_engineering run --config configs/experiments/power_foundation_adapt.yaml --gpu-bundle <返回deploy目录>
```

此中间包不能直接传给HTTP `serve`；完成正常工程比较后使用新run的完整deploy。旧测试已经查看，后续属于开发回放；独立泛化结论需要新时段或其他中心。多时间折GPU验证仍待执行。

正常入口也支持`python -m scripts.run_experiment --config configs/experiments/power_foundation_adapt.yaml --gpu-bundle <返回deploy目录>`；查看完整GPU验证对照可用`python -m scripts.run_experiment --results <GPU训练run目录>`。

分跨度模型的离线及HTTP缓存以权重、字段、历史长度和冻结预测跨度区分，不能把1点模型按288点调用或复用另一个跨度的权重。公共比较窗口同时考虑返回模型所需的最大历史长度。

本机无NVIDIA。CPU梯度预检和最小训练只证明可执行性，不证明正式训练收益。目标仍为Seren reporting-server cluster-IT；单位换算未官方核验，不是设施总功率。

官方参考：[Chronos-2](https://github.com/amazon-science/chronos-forecasting/tree/v2.3.2/src/chronos/chronos2)、[TiRex梯度接口记录](https://nx-ai.github.io/tirex-2/changelog/)。
