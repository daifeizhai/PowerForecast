"""Write a reviewable engineering result note from immutable saved artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.pipeline import load_bundle_model, plan, actual_matrix
from src.forecasting.contracts import STEP_NS
from src.utils import read_json, resolve_path


def training_usage(root, record):
    """Reproduce the frozen lead sampler and count actual valid training pairs."""
    manifest = read_json(root/"manifest.json")
    frame = pd.read_parquet(resolve_path(manifest["data_cache"])/"frame.parquet")
    c = record["config"]; rows = []
    for horizon, h in record["horizons"].items():
        for family in ("lightgbm", "jump_expert", "power_fallback"):
            model_id = family+"_"+horizon
            state = read_json(root/"deploy/models"/(model_id+".json"))
            p = state["params"]; context = max(p["lags"]+p["rolling"])
            origins, _ = plan(c, frame, "train", h, context)
            y, valid, target_times = actual_matrix(frame, origins, h)
            n = len(origins); k = min(h, max(1, c.get("max_training_pairs", 180000)//n))
            rng = np.random.default_rng(p["seed"])
            leads = np.tile(np.arange(h), (n, 1)) if k == h else np.stack([
                np.sort(np.r_[0, rng.choice(np.arange(1, h), k-1, replace=False)]) for _ in range(n)])
            ids = np.repeat(np.arange(n), k); leads = leads.ravel()
            keep = valid[ids, leads] & (np.abs(y[ids, leads])>record["mape_threshold_kw"])
            if int(keep.sum()) != state["fit_audit"]["used_pairs"]:
                raise AssertionError("Training sampler audit differs from fitted state")
            past = origins.asi8[:, None]-np.arange(context, 0, -1)[None, :]*STEP_NS
            available = past+STEP_NS+c["protocol"]["latency_minutes"]*60_000_000_000 <= origins.asi8[:, None]
            history = frame.reindex(pd.to_datetime(np.unique(past[available])))
            for field in ("power_kw", *p["features"]):
                observed = history[field].notna()
                rows.append({"horizon": horizon, "model": model_id, "field": field,
                    "unique_observed_history_slots": int(observed.sum()),
                    "first_observed_history": str(history.index[observed][0]) if observed.any() else None,
                    "last_observed_history": str(history.index[observed][-1]) if observed.any() else None,
                    "candidate_origins": n, "origins_with_valid_sampled_target": len(np.unique(ids[keep])),
                    "valid_sampled_pairs": int(keep.sum()),
                    "unique_sampled_target_slots": len(np.unique(target_times[ids[keep], leads[keep]])),
                    "all_leads_enumerated": k == h})
    pd.DataFrame(rows).to_csv(root/"training_usage_audit.csv", index=False)


def report(run, rolling=None, gpu_package=None):
    root = resolve_path(run); record = read_json(root/"deploy/bundle.json")
    destination = resolve_path("docs/POWER_ENGINEERING_RESULTS.md")
    if destination.exists() or (root/"feature_importance_gain.csv").exists():
        raise FileExistsError("Report artifacts already exist; preserve them")
    metrics = pd.read_csv(root/"metrics.csv")
    training_usage(root, record)
    ramp = pd.read_csv(root/"ramp_metrics.csv")
    selection = pd.read_csv(root/"input_feature_selection.csv")
    text = ["# AcmeTrace 滚动功率预测交付报告", "", "## 已完成范围", "",
        "保留旧 A/B/C 结果，本轮实现 15 分钟滚动服务、4h/24h/3d 曲线、完整历史数据准备、验证选型和冻结测试。",
        "使用全部 87 天时间网格，27 个候选运行字段，按训练数据覆盖、常量和重复信息筛选。缺失值仍是缺失。",
        f"正式 run：`{root.relative_to(resolve_path('.')).as_posix()}`。", "",
        "## 同一最终测试窗口的结果", "",
        "下表模型由验证 MAPE 选定；未使用测试分数切换模型。MAPE 越低越好。",
        "", "|跨度|验证选定模型|测试 MAPE|persistence MAPE|相对降低|测试起点|",
        "|---|---|---:|---:|---:|---:|"]
    importance = []
    for horizon, entry in record["selected"].items():
        s = metrics[(metrics.horizon == horizon)&(metrics.model == entry["model_id"])].iloc[0]
        p = metrics[(metrics.horizon == horizon)&(metrics.model == "persistence_"+horizon)].iloc[0]
        gain = (p.MAPE-s.MAPE)/p.MAPE*100
        text.append(f"|{horizon}|{entry['model_id']}|{s.MAPE:.4f}%|{p.MAPE:.4f}%|{gain:.2f}%|{int(s.origins)}|")
        tree = load_bundle_model(root/"deploy", "models/lightgbm_"+horizon+".json")
        names = tree.base.booster.feature_name()
        values = tree.base.booster.feature_importance(importance_type="gain")
        for name, value in zip(names, values):
            importance.append({"horizon": horizon, "feature": name.split("__")[0], "gain": float(value)})
    gains = pd.DataFrame(importance).groupby(["horizon", "feature"], as_index=False).gain.sum()
    gains.to_csv(root/"feature_importance_gain.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen_mape, reference_mape = [], []
    for h, entry in record["selected"].items():
        chosen_mape.append(metrics[(metrics.horizon == h)&(metrics.model == entry["model_id"])].iloc[0].MAPE)
        reference_mape.append(metrics[(metrics.horizon == h)&(metrics.model == "persistence_"+h)].iloc[0].MAPE)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(record["selected"]), chosen_mape, "o-", label="Validation-selected")
    ax.plot(list(record["selected"]), reference_mape, "o--", label="Persistence")
    ax.set(xlabel="Forecast horizon", ylabel="MAPE (%)", title="Seren cluster-IT: final temporal test")
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(root/"figures/mape_by_horizon.png", dpi=150); plt.close(fig)
    text += ["", "特征重要性为训练模型的 split gain，不是因果贡献或新的消融证据；仅供解释候选使用情况。",
        "", "## 突变点诊断", "", "突变指训练期相邻功率绝对差的 90% 分位数以上；下表只比较这些标签位置。",
        "", "|跨度|选定模型 MAPE|突变专家 MAPE|persistence MAPE|", "|---|---:|---:|---:|"]
    for horizon, entry in record["selected"].items():
        def value(name): return float(ramp[(ramp.horizon == horizon)&(ramp.model == name)].iloc[0].MAPE)
        text.append(f"|{horizon}|{value(entry['model_id']):.4f}%|{value('jump_expert_'+horizon):.4f}%|{value('persistence_'+horizon):.4f}%|")
    text += ["", "突变专家并不保证获胜。排队、提交和启动信号可辅助识别已有先兆的变化；随机事件尚未进入观测时无法保证提前预测。",
        "", "## 数据利用与泛化边界", "",
        f"本轮保留 {int(selection.selected.sum())}/{len(selection)} 个候选字段。排除列表："]
    for row in selection[~selection.selected].itertuples(): text.append(f"- `{row.feature}`：{row.reason}。")
    text += ["", "去重同时要求已选字段覆盖被删除字段的全部训练观测，避免短覆盖字段代替早期长覆盖字段。",
        "未配套 cluster-IT 标签的 Kalos 和标签结束后的遥测没有混入更早的监督训练。完整使用不是强行把不可用未来或不同目标拼接进输入。"]
    if rolling:
        rr = resolve_path(rolling); complete = read_json(rr/"complete.json")
        rm = pd.read_csv(rr/"metrics.csv")
        text += ["", f"完成 {complete['folds']} 折扩展窗口回测，每折先验证选型再测试。轻量固定搜索空间与正式主运行不同。",
            "", "|跨度|滚动选型策略 MAPE|persistence MAPE|", "|---|---:|---:|"]
        for h in record["horizons"]:
            a = rm[(rm.horizon == h)&(rm.model == "validation_selected_policy")].iloc[0]
            b = rm[(rm.horizon == h)&(rm.model == "persistence")].iloc[0]
            text.append(f"|{h}|{a.MAPE:.4f}%|{b.MAPE:.4f}%|")
        text += ["", f"逐折结果：`{rr.relative_to(resolve_path('.')).as_posix()}/fold_metrics.csv`。",
            "同一集群跨时段测试不证明跨中心泛化；代码、输入和归一化可迁移，目标中心仍需独立实测或再训练。"]
    text += ["", "## 复现、部署与 GPU 交接", "",
        "运行命令和接口见 [工程说明](POWER_ENGINEERING.md)，独立训练见 [GPU 说明](../gpu/README.md)。",
        "真实 HTTP 请求/响应、独立 MAPE 复算和与回测一致性见 run 的 `deployment_audit/`。",
        "主图在 `figures/rolling_predictions.png`；每步、每日及突变 MAPE 均在 run 目录。"]
    if gpu_package: text.append(f"交接包：`{resolve_path(gpu_package).relative_to(resolve_path('.')).as_posix()}.zip`。")
    text += ["CPU 冒烟仅验证训练/导出链路，未在本机执行 NVIDIA 正式训练。队友返回模型后需通过既定验证和测试入口评估，不预先宣称重训练收益。",
        "", "Seren 标签为上报服务器求和的 **cluster-IT**，不含冷却等设施用电；功率 W→kW 仍为推断，`unit_verified=false`。",
        "", "## 后续优先事项", "",
        "1. 在 NVIDIA 主机执行交接包，返回 TCN/Chronos-2 LoRA 模型并评估 MAPE、推理时延与突变分层。",
        "2. 对新采集时段做真正未查看的前向测试，确认上线后的时延、缺失分布和误差漂移。",
        "3. 对目标部署中心核验功率单位、测量边界、调度事件接口，再收集目标中心验证数据。",
        "4. 前端直接接已有 JSON/HTTP 接口，展示预测、观测、质量和经验区间。"]
    destination.write_text("\n".join(text)+"\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--run", required=True)
    p.add_argument("--rolling"); p.add_argument("--gpu-package")
    args = p.parse_args(); report(args.run, args.rolling, args.gpu_package)
