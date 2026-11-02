# Chronos-2 / TiRex-2 NVIDIA训练交接（2026-11-01更新）

**新默认`foundation`，`all`同义，只运行Chronos-2和TiRex-2；TCN不再进入默认训练。** 旧包及下方历史命令保留用于复现，不会自动获得新流程。请从新配置重新导出包：

```powershell
python -m scripts.power_engineering export-gpu --config configs/experiments/power_foundation_adapt.yaml --output exports/gpu_foundation
```

原始盘未挂载时可加`--reuse-package exports/gpu_rich/20261030T145629Z_3f5b9f`，复用经过哈希核验的旧训练数据；时间划分、延迟和质量阈值必须一致，不覆盖旧包。

解压新包，运行`powershell -ExecutionPolicy Bypass -File gpu/train.ps1`；单独训练加`-Engine chronos2`或`-Engine tirex2`。Linux运行`bash gpu/train.sh`。新流程包含共享节点领域适配、按1/16/96/288点集群适配、训练侧字段筛选、验证MAPE最佳检查点/早停，以及相同输入零样本对照。详细设计及边界见项目`docs/FOUNDATION_ADAPTATION.md`。

Python3.11/3.12推荐。脚本安装Python依赖，不安装驱动、CUDA Toolkit或Windows MSVC；TiRex CUDA核需要这些编译工具。两个模型会先进行有限非零梯度预检，缺依赖则先失败，不在长训练后才发现。内部梯度接口固定`tirex-2==0.3.0`，不可随意升级。

逐步训练日志为`*_training/training.jsonl`；检查点PT带参数、优化器、采样器和随机状态，需保留配套同名JSON。原机保留领域检查点/基座时，可用`-SkipInstall -ResumeCheckpoint <阶段step_XXXXXX.pt>`继续，创建新run。恢复集群阶段只处理该模型/跨度。硬杀只能回到最近保存步骤。

默认遍历一轮全部符合历史覆盖条件的节点窗口，审计实际使用量；`node_max_steps`预算试跑会标明未遍历部分。`-CpuSmoke`仅核验最小链路，不能当作GPU训练结果。最终完整验证若微调劣于零样本则保留零样本，但不保证未来测试不会退步。

带回整个`results/gpu_runs/<id>/deploy`，附manifest、`validation_models.csv`、`validation_by_day.csv`和训练日志即可，不发送虚拟环境或pip缓存。本机整合命令：

```powershell
python -m scripts.power_engineering run --config configs/experiments/power_foundation_adapt.yaml --gpu-bundle <返回deploy目录>
```

这是训练中间包，不能直接作为完整HTTP服务包。CPU推理不需要GPU。旧测试已查看，只能作开发回放；目标仍为Seren cluster-IT功率，单位待核验。

---

## 历史TCN交接说明（新默认不执行）

设备增强的新包使用 `configs/experiments/power_rich.yaml` 导出。推荐 `-Engine node_tcn` / `ENGINE=node_tcn`，直接训练节点分钟序列和节点功率辅助任务；详细数据量、输入与边界见 [设备增强说明](../docs/ACMETRACE_RICH.md)。旧聚合包没有节点面板，不能运行 node_tcn。新包默认 all 也会加入该模型。

先在数据机器执行 `python -m scripts.power_engineering export-gpu`，将输出的 zip 发给 GPU 队友。它包含代码、固定接口及训练/验证数据，不包含测试标签。解压后：

Windows PowerShell：`powershell -ExecutionPolicy Bypass -File gpu/train.ps1`

Linux：`bash gpu/train.sh`

默认分别训练完整多变量 TCN 和 Chronos-2 LoRA，再按验证 MAPE 选择；首次安装需要网络并下载 Chronos-2 权重。使用独立 `.gpu-venv`，推荐 Python 3.11/3.12。默认 PyTorch 2.8 CUDA 12.8；老驱动可通过 `-TorchIndex` / `TORCH_INDEX_URL` 改为兼容官方 wheel，不能假定任意 NVIDIA 驱动支持默认版本。

仅训练 TCN：PowerShell 加 `-Engine tcn`；Linux `ENGINE=tcn bash gpu/train.sh`。只训练基础模型使用 chronos2。显式 `--cpu-smoke` / PowerShell `-CpuSmoke -Engine tcn` 仅验证流程，日志和产物标记 CPU，不能冒充正式 GPU 结果。CUDA 不可用时正式训练明确失败，不静默退到 CPU。

把最终打印的 `results/gpu_runs/<id>/deploy` 目录完整带回数据机器，然后执行：

`python -m scripts.power_engineering run --gpu-bundle <返回目录>`

本机核验数据/截止/模型哈希，在验证集比较候选并冻结，然后用本机保留的测试标签回测。GPU 队友不需要原始 80 GB 数据，也不接触测试标签。返回的 CPU 模型无需 NVIDIA GPU 即可推理。GPU 实际效果以队友真实运行后为准。
