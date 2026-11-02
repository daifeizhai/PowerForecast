"""Compare saved, aligned engineering runs without fitting or selecting on test."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import PROJECT_ROOT, read_json, resolve_path, write_json


def summarize(baseline, rich, foundation, panel, package, smoke):
    paths = {"baseline": resolve_path(baseline), "rich": resolve_path(rich), "foundation": resolve_path(foundation)}
    frames, bundles, metrics, ramps = {}, {}, {}, {}
    for name, path in paths.items():
        if read_json(path/"manifest.json")["status"] != "completed": raise ValueError("Only completed runs can be compared")
        frames[name] = pd.read_parquet(path/"predictions.parquet")
        bundles[name] = read_json(path/"deploy/bundle.json")
        metrics[name] = pd.read_csv(path/"metrics.csv")
        ramps[name] = pd.read_csv(path/"ramp_metrics.csv")
    output = paths["rich"]/"rich_comparison"
    output.mkdir(exist_ok=False)
    rows, maximum_difference = [], 0.
    for name, data in frames.items():
        for row in metrics[name].itertuples():
            p = data[(data.horizon==row.horizon)&(data.model==row.model)]
            valid = p.valid_label.to_numpy(bool)&np.isfinite(p.actual)&np.isfinite(p.predicted)&(np.abs(p.actual)>1.)
            value = float(np.mean(np.abs((p.actual.to_numpy()[valid]-p.predicted.to_numpy()[valid])/p.actual.to_numpy()[valid]))*100)
            maximum_difference = max(maximum_difference, abs(value-row.MAPE))
            rows.append({"experiment": name, **row._asdict(), "independent_MAPE": value})
    if maximum_difference>1e-10: raise AssertionError("Saved MAPE mismatch")
    pd.DataFrame(rows).to_csv(output/"all_models.csv", index=False)
    horizons = list(bundles["rich"]["horizons"])
    comparison, chosen = [], {}
    for h in horizons:
        original = frames["baseline"]
        original = original[(original.horizon==h)&(original.model==bundles["baseline"]["selected"][h]["model_id"])]
        keys = ["origin_timestamp", "timestamp", "lead"]
        reference = original.set_index(keys)[["actual", "valid_label"]].sort_index()
        for label, experiment, model in (("Original selected", "baseline", bundles["baseline"]["selected"][h]["model_id"]),
                ("Rich selected", "rich", bundles["rich"]["selected"][h]["model_id"]),
                ("Chronos-2", "foundation", "chronos2_"+h), ("TiRex-2", "foundation", "tirex2_"+h),
                ("Persistence", "baseline", "persistence_"+h)):
            data = frames[experiment]
            sub = data[(data.horizon==h)&(data.model==model)]
            pd.testing.assert_frame_equal(reference, sub.set_index(keys)[["actual", "valid_label"]].sort_index(), check_exact=True)
            score = metrics[experiment][(metrics[experiment].horizon==h)&(metrics[experiment].model==model)].iloc[0]
            comparison.append({"horizon": h, "label": label, "model": model, "MAPE": score.MAPE,
                "origins": int(score.origins), "mape_n": int(score.mape_n), "experiment": experiment})
            chosen[h, label] = sub
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(output/"comparison.csv", index=False)
    panel = resolve_path(panel); package = resolve_path(package)
    panel_record = read_json(panel/"complete.json")
    training = read_json(resolve_path(smoke)/"rich_training_audit.json")
    selection = pd.read_csv(paths["rich"]/"input_feature_selection.csv")
    node_powers = np.load(panel/"node_power.npy", mmap_mode="r", allow_pickle=False)
    audit = {"all_same_horizon_origins_labels_and_masks_exact": True, "independent_metric_groups": len(rows),
        "independent_MAPE_max_difference": maximum_difference,
        "source_monitor_bytes": panel_record["raw_source_bytes"],
        "node_minute_bytes": sum(p.stat().st_size for p in panel.glob("*_minute.npy")),
        "device_statistics_bytes": sum(p.stat().st_size for p in panel.glob("*_devices_15min.npy")),
        "valid_node_power_labels_in_full_cache": int(np.isfinite(node_powers).sum()),
        "nodes_with_any_IT_label": int(np.isfinite(node_powers).any(axis=0).sum()),
        "candidate_cluster_fields": len(selection), "selected_cluster_fields": int(selection.selected.sum()),
        "GPU_training_data_bytes": training["training_data_bytes"], "GPU_zip_bytes": package.with_suffix(".zip").stat().st_size,
        "CPU_smoke_unique_node_auxiliary_labels": training["fit_audit"]["valid_node_power_auxiliary_targets"],
        "CPU_smoke_finite_feature_values_fed": sum(training["fit_audit"]["finite_node_minute_feature_values_in_training_windows"]),
        "formal_NVIDIA_execution": False, "same_search_and_pair_budget_as_original": False,
        "no_new_model_selection_from_test": True}
    raw = resolve_path(bundles["rich"]["config"]["data"]["raw_root"])/"data/utilization/seren"
    for name, expected in panel_record["recipe"]["source"].items():
        stat = (raw/name).stat()
        if (stat.st_size, stat.st_mtime_ns)!=(expected["bytes"], expected["mtime_ns"]): raise AssertionError("Raw source changed")
    audit["raw_source_sizes_and_mtimes_unchanged"] = True
    audit["raw_full_content_hash_verified"] = False
    write_json(output/"audit.json", audit)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(13, 12))
    for ax, h in zip(axes, horizons):
        observed = chosen[h, "Original selected"]
        if h!="15min": observed=observed[observed.origin_timestamp==observed.origin_timestamp.min()]
        ax.plot(observed.timestamp, observed.actual, color="black", linewidth=1.2, label="Observed")
        for label in ("Original selected", "Rich selected", "Chronos-2", "TiRex-2"):
            p = chosen[h, label]
            if h!="15min": p=p[p.origin_timestamp==p.origin_timestamp.min()]
            ax.plot(p.timestamp, p.predicted, label=label, alpha=.8, linewidth=1.)
        ax.set(title=f"Seren cluster-IT | {h}", ylabel="kW (inferred)"); ax.grid(alpha=.2); ax.legend(ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(output/"curves.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    for label in comparison.label.unique():
        p = comparison[comparison.label==label].set_index("horizon").loc[horizons]
        ax.plot(horizons, p.MAPE, "o-", label=label)
    ax.set(ylabel="MAPE (%)", xlabel="Forecast horizon", title="Same origins, labels and MAPE mask within each horizon")
    ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(output/"mape.png", dpi=150); plt.close(fig)
    report = ["# AcmeTrace 设备与动态增强结果", "", "## 结论", "",
        "设备与分钟数据通路已经连到可训练模型；CPU 增强结果存在收益和退步，尚未证明一致改善。完整基础模型比较显示长跨度潜力，但验证到测试的排名反转仍明显。工程可作为可复现原型，尚不足以宣称稳定泛化的最终模型。",
        "", "## 同窗口 MAPE", "", "|跨度|原聚合选定策略|增强 CPU 选定策略|Chronos-2|TiRex-2|persistence|",
        "|---|---:|---:|---:|---:|---:|"]
    for h in horizons:
        values = comparison[comparison.horizon==h].set_index("label").MAPE
        report.append("|"+h+"|"+"|".join(f"{values[l]:.5f}%" for l in comparison.label.unique())+"|")
    report += ["", "原/增强策略均按各自验证 MAPE 在测试前选定；Chronos/TiRex 列为完整候选测试结果，不表示按测试更换部署模型。",
        "所有比较已逐行核对同跨度的起点、目标时间、lead、真实值和有效标签掩码完全一致。只用 MAPE，真实有效功率 abs(y)>1kW，排除计数见各 run。",
        "", "增强方案下一时刻和3d优于原选定策略，4h略退步，24h明显退步。原配置搜索96/288/672历史、最多180k lead对；增强配置搜索96/288、最多60k对。因此这是工程配置比较，不能把变化单独归因于设备字段，也没有重复A/B/C来做新的因果消融。",
        "", "3d完整验证：LightGBM 11.11606%、Chronos-2 11.21894%、TiRex-2 12.43640%；测试却为9.88902%、6.96375%、6.85564%。这暴露时段变化下的选型风险。不能根据已看的测试挑选最佳再将分数称为无偏上线效果。",
        "", "## 数据与实际训练", "",
        f"- 全部17类 Seren monitor 原文件：{audit['source_monitor_bytes']:,} bytes。原始大小和修改时间核对未变，未重新核验全量原始内容哈希。",
        f"- 节点分钟面板：{audit['node_minute_bytes']:,} bytes，125,280×249×35。",
        f"- 设备15min统计：{audit['device_statistics_bytes']:,} bytes，参与CPU动态特征；并未全部直接输入节点GPU模型。",
        f"- 完整缓存节点IT有效标签：{audit['valid_node_power_labels_in_full_cache']:,}，覆盖{audit['nodes_with_any_IT_label']}个节点。",
        f"- CPU候选字段：{len(selection)}，训练保留{int(selection.selected.sum())}。",
        f"- 队友包内训练/验证数据：{audit['GPU_training_data_bytes']:,} bytes；ZIP：{audit['GPU_zip_bytes']:,} bytes，不含测试数据。",
        f"- 已完成真实数据CPU一轮：6,465起点，97,065唯一分钟上下文位置，{audit['CPU_smoke_unique_node_auxiliary_labels']:,}有效节点辅助目标，{audit['CPU_smoke_finite_feature_values_fed']:,}有限节点分钟特征值。后两者不能当成独立集群标签数量。",
        "", "这次保留了设备差异和区间内动态，不再只有1MB集群表；原生15秒顺序仍经过统计汇总，未声称使用了原始文件的全部信息。未来遥测及无匹配标签的Kalos没有混入过去预测。",
        "", "## GPU执行边界与下一步", "",
        "节点TCN的一轮CPU验证MAPE为3.57472%，只证明真实大数据训练、辅助监督与导出链路可运行。NVIDIA正式训练和该模型的最终测试收益尚未验证。不能用CPU冒烟替代GPU效果。",
        f"交接包：`{package.relative_to(PROJECT_ROOT).as_posix()}.zip`。解压后 `powershell -ExecutionPolicy Bypass -File gpu/train.ps1 -Engine node_tcn`；Linux `ENGINE=node_tcn bash gpu/train.sh`。配置、输入与返回模型命令见 [实现说明](ACMETRACE_RICH.md)。",
        "", "下一步优先由队友执行节点训练并返回权重，再走既定验证/冻结/测试入口；之后使用新采集的未查看时段或独立中心检查泛化。24h字段冗余、漂移和训练窗口影响尚未完成归因，不继续对已看的测试反复调参。",
        "", "## 验证与产物", "",
        "完整测试329项通过。测试覆盖设备内动态、跨批次边界、未来信息污染、训练期normalizer、缓存篡改、节点顺序不变性、节点公开推理与缺失回退、以及带未来数据的有效哈希GPU包拒绝。",
        f"71组保存预测独立复算最大MAPE差{maximum_difference:.3g}；全部方法表、配对曲线与审计见下列目录。",
        "", f"- [所有模型与对齐审计](../{output.relative_to(PROJECT_ROOT).as_posix()}/audit.json)",
        f"- [全部模型表](../{output.relative_to(PROJECT_ROOT).as_posix()}/all_models.csv)",
        f"- [预测曲线](../{output.relative_to(PROJECT_ROOT).as_posix()}/curves.png)",
        f"- [MAPE随跨度变化](../{output.relative_to(PROJECT_ROOT).as_posix()}/mape.png)",
        "", "Seren标签仍是上报服务器求和的cluster-IT，不是设施总用电；原始功率单位和站点时区仍未官方核验。"]
    path = PROJECT_ROOT/"docs/ACMETRACE_RICH_RESULTS.md"
    if path.exists(): raise FileExistsError(path)
    path.write_text("\n".join(report)+"\n", encoding="utf-8")
    print(comparison.pivot(index="horizon", columns="label", values="MAPE").to_string())
    print(audit); print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "rich", "foundation", "panel", "package", "smoke"): p.add_argument("--"+name, required=True)
    a=p.parse_args(); summarize(**vars(a))
