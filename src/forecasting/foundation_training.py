"""AcmeTrace foundation adaptation: pooled nodes, MAPE checkpoints, frozen replay.

TiRex's differentiable path is intentionally pinned to tirex-2 0.3.0. No future
observed covariates are passed to either backbone. Test labels never enter here.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import time
from dataclasses import dataclass
from importlib import metadata as packages
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.forecasting.contracts import STEP, STEP_NS, build_inputs, timestamp
from src.forecasting.models import FoundationModel, finite_history
from src.forecasting.pipeline import actual_matrix, plan, predict_frame
from src.models.acmetrace_multivariate import mape_score
from src.utils import config_digest, read_json, resolve_path, sha256_file, write_json


@dataclass
class Example:
    power: np.ndarray
    covariates: np.ndarray
    target: np.ndarray
    threshold: float


def fill_power(values):
    x = np.asarray(values, dtype="float32").copy()
    valid = np.flatnonzero(np.isfinite(x))
    if not len(valid): raise ContractError("No available history")
    x[:valid[0]] = x[valid[0]]
    for i in range(valid[0] + 1, len(x)):
        if not np.isfinite(x[i]): x[i] = x[i - 1]
    return x


def rank_features(values, target, names, limit, *, required=()):
    """All callers supply training-side arrays only; NaNs remain missing."""
    rows = []
    y = np.asarray(target).reshape(-1)
    for j, name in enumerate(names):
        x = np.asarray(values[..., j]).reshape(-1)
        keep = np.isfinite(x) & np.isfinite(y)
        correlation = 0.
        if keep.sum() >= 16 and np.std(x[keep]) > 1e-8 and np.std(y[keep]) > 1e-8:
            correlation = float(np.corrcoef(x[keep], y[keep])[0, 1])
        rows.append({"field": name, "paired_training_values": int(keep.sum()), "correlation_available_forecast_power": correlation})
    eligible = [r for r in rows if r["paired_training_values"] >= 16]
    order = sorted(eligible, key=lambda r: (-abs(r["correlation_available_forecast_power"]), r["field"]))
    selected = [n for n in required if any(r["field"] == n for r in eligible)]
    selected += [r["field"] for r in order if r["field"] not in selected]
    selected = selected[:int(limit)]
    for r in rows: r["selected"] = r["field"] in selected
    return selected, rows


def cluster_features(frame, meta, config, limit):
    available = frame.index + STEP + pd.Timedelta(config["protocol"]["latency_minutes"], unit="min")
    train = frame.loc[available <= timestamp(config["protocol"]["train_end"])]
    names = list(meta.get("model_features", meta["feature_registry"]))
    lead = 1 + math.ceil(config["protocol"]["latency_minutes"] / 15)
    return rank_features(train[names].to_numpy(), train.power_kw.shift(-lead).to_numpy(), names, limit,
                         required=("gpu_utilization", "node_cpu_utilization", "node_memory_utilization"))


def cluster_example(frame, meta, config, origin, h, context, features):
    x = build_inputs(frame, [origin], h, context, features, config["protocol"]["latency_minutes"], meta)
    y, _, _ = actual_matrix(frame, [origin], h)
    return Example(finite_history(x)[0].astype("float32"), x.past_covariates[0].T.astype("float32"),
                   y[0].astype("float32"), float(config["mape_threshold_kw"]))


class ClusterSampler:
    def __init__(self, frame, meta, config, h, context, features, seed):
        self.frame, self.meta, self.config = frame, meta, config
        self.h, self.context, self.features = h, context, features
        self.origins, _ = plan(config, frame, "train", h, context)
        if not len(self.origins): raise ContractError("No cluster training origins")
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(self.origins)).tolist()
        self.cursor = 0; self.used = set()

    def next(self):
        if self.cursor == len(self.order):
            self.order = self.rng.permutation(len(self.origins)).tolist(); self.cursor = 0
        i = self.order[self.cursor]; self.cursor += 1; self.used.add(i)
        return cluster_example(self.frame, self.meta, self.config, self.origins[i], self.h, self.context, self.features)

    def state(self):
        return {"order": self.order, "cursor": self.cursor, "used": sorted(self.used), "rng": self.rng.bit_generator.state}

    def restore(self, s):
        self.order, self.cursor, self.used = s["order"], s["cursor"], set(s["used"])
        self.rng.bit_generator.state = s["rng"]

    def audit(self):
        return {"eligible_origins": len(self.origins), "unique_sampled_origins": len(self.used)}


class NodePool:
    """Reuses every packaged minute field to form per-bin node covariates.

    Aggregation is local to each finished 15-minute bin. Its exact minute order
    is not retained by these foundations; no minute IT labels are fabricated.
    """
    def __init__(self, panel, config, output, feature_limit=8):
        root = resolve_path(panel["cache_root"])
        self.power = np.load(root / panel["power_file"], mmap_mode="r", allow_pickle=False)
        self.start = int(panel["start_ns"])
        self.latency_ns = int(config["protocol"]["latency_minutes"] * 60_000_000_000)
        end = timestamp(config["protocol"]["train_end"]).value
        self.stop = min(len(self.power), int((end - self.latency_ns - self.start) // STEP_NS))
        names = [m["name"] + "__" + c for m in panel["metrics"] for c in m["channels"]]
        output = Path(output); output.mkdir(exist_ok=False)
        self.values = np.lib.format.open_memmap(output / "node_covariates.npy", mode="w+", dtype="float32",
                                              shape=(self.stop, self.power.shape[1], len(names)))
        j = 0
        for metric in panel["metrics"]:
            minute = np.load(root / metric["file"], mmap_mode="r", allow_pickle=False)
            n = len(metric["channels"])
            for offset in range(0, self.stop, 96):
                stop = min(offset + 96, self.stop)
                v = np.asarray(minute[offset * 15:stop * 15]).reshape(stop - offset, 15, self.power.shape[1], n)
                count = np.isfinite(v).sum(axis=1)
                self.values[offset:stop, :, j:j+n] = np.divide(np.nansum(v, axis=1), count,
                    out=np.full(count.shape, np.nan, dtype="float32"), where=count > 0)
            j += n
        self.values.flush()
        lead = 1 + math.ceil(config["protocol"]["latency_minutes"] / 15)
        future = np.full((self.stop, self.power.shape[1]), np.nan, dtype="float32")
        # Score the first target after this bin can actually be reported.
        if lead < self.stop: future[:-lead] = self.power[lead:self.stop]
        selected, rows = rank_features(self.values, future, names, feature_limit,
                                       required=("GPU_UTIL__mean",))
        self.names, self.indices = selected, [names.index(n) for n in selected]
        pd.DataFrame(rows).to_csv(output / "node_feature_selection.csv", index=False)

    def example(self, node, origin, h, context):
        pos = np.arange(origin-context, origin)
        permit = self.start + (pos + 1) * STEP_NS + self.latency_ns <= self.start + origin * STEP_NS
        power = np.where(permit, self.power[pos, node], np.nan)
        cov = np.asarray(self.values[pos, node])[:, self.indices].T.copy()
        cov[:, ~permit] = np.nan
        return Example(fill_power(power), cov.astype("float32"), np.array(self.power[origin:origin+h, node], dtype="float32"), .01)


class NodeSampler:
    def __init__(self, pool, h, context, seed, max_windows=None):
        self.pool, self.h, self.context = pool, h, context
        last = pool.stop - h
        self.windows = []
        if last < context: raise ContractError("Node history too short")
        origins = sorted(set([*range(context, last + 1, h), last]))
        for node in range(pool.power.shape[1]):
            for origin in origins:
                past = pool.power[origin-context:origin, node]
                future = pool.power[origin:origin+h, node]
                if np.isfinite(past).sum() >= int(.8*context) and (np.isfinite(future)&(future > .01)).any():
                    self.windows.append((node, origin))
                    if max_windows and len(self.windows) >= max_windows: break
            if max_windows and len(self.windows) >= max_windows: break
        if not self.windows: raise ContractError("No labelled node windows")
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(self.windows)).tolist(); self.cursor = 0
        self.used = set()

    def next(self):
        if self.cursor >= len(self.order): raise StopIteration
        i = self.order[self.cursor]; self.cursor += 1; self.used.add(i)
        return self.pool.example(*self.windows[i], self.h, self.context)

    def state(self):
        return {"order": self.order, "cursor": self.cursor, "used": sorted(self.used), "rng": self.rng.bit_generator.state}

    def restore(self, s):
        self.order, self.cursor, self.used = s["order"], s["cursor"], set(s["used"])
        self.rng.bit_generator.state = s["rng"]

    def audit(self):
        covered = np.zeros((self.pool.stop, self.pool.power.shape[1]), dtype=bool)
        nodes = set()
        for i in self.used:
            node, origin = self.windows[i]; nodes.add(node)
            covered[origin:origin+self.h, node] = True
        eligible = np.isfinite(self.pool.power[:self.pool.stop]) & (self.pool.power[:self.pool.stop] > .01)
        return {"eligible_windows": len(self.windows), "unique_sampled_windows": len(self.used), "nodes_sampled": len(nodes),
                "distinct_supervised_node_labels": int((covered & eligible).sum()),
                "node_features": self.pool.names, "all_planned_windows_consumed": self.cursor == len(self.order),
                "node_labels_are_not_independent_cluster_labels": True}


class Backend:
    def __init__(self, kind, source, device, *, adapt=True):
        import torch
        self.kind, self.source, self.device = kind, Path(source), device
        if kind == "chronos2":
            from chronos import Chronos2Pipeline
            self.wrapper = Chronos2Pipeline.from_pretrained(str(source), device_map=device, dtype=torch.float32, local_files_only=True)
            self.native = self.wrapper.model
            if adapt:
                from peft import LoraConfig, get_peft_model
                self.native = get_peft_model(self.native, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
                    target_modules=["self_attention.q", "self_attention.k", "self_attention.v", "self_attention.o", "output_patch_embedding.output_layer"]))
                self.wrapper = Chronos2Pipeline(model=self.native)
            self.quantiles = list(self.native.chronos_config.quantiles)
        elif kind == "tirex2":
            if packages.version("tirex-2") != "0.3.0":
                raise ContractError("Differentiable TiRex adapter requires tirex-2==0.3.0; do not silently change its internal API")
            import tirex2
            self.wrapper = tirex2.load_model(str(source), device=device, use_flex_attention=False, compile=False)
            self.native = self.wrapper.model
            self.native.requires_grad_(False)
            if adapt: self.native.output_patch_embedding.requires_grad_(True)
            self.quantiles = self.native.quantiles.detach().cpu().tolist()
            if not callable(getattr(self.native, "_predict_once", None)): raise ContractError("TiRex differentiable API unavailable")
        else: raise ContractError(f"Unsupported adaptation model {kind}")
        self.median = int(np.flatnonzero(np.isclose(self.quantiles, .5))[0])

    def point(self, examples):
        import torch
        if self.kind == "chronos2":
            context, groups, rows = [], [], []
            offset = 0
            for i, e in enumerate(examples):
                x = np.concatenate([e.power[None], e.covariates], axis=0)
                context.append(torch.tensor(x, device=self.device)); groups.extend([i]*len(x)); rows.append(offset); offset += len(x)
            h = len(examples[0].target)
            out = self.native(context=torch.cat(context), group_ids=torch.tensor(groups, device=self.device),
                num_output_patches=math.ceil(h/self.native.chronos_config.output_patch_size))
            return out.quantile_preds[rows, self.median, :h]
        from tirex2 import TimeseriesType
        h = len(examples[0].target)
        if h > self.native.future_len: raise ContractError("TiRex horizon exceeds native forecast length")
        series = [TimeseriesType(torch.tensor(e.power[None], device=self.device),
            torch.tensor(e.covariates, device=self.device) if len(e.covariates) else None, None) for e in examples]
        with torch.compiler.set_stance("force_eager"):
            values = self.native._predict_once(series, h, preserve_grad=True, pad_context=False, tta_diff=True)
        return torch.stack([v[0, self.median] for v in values])

    def save(self, destination):
        import torch
        destination = Path(destination); destination.mkdir(parents=True, exist_ok=False)
        if self.kind == "chronos2":
            from chronos import Chronos2Pipeline
            model = copy.deepcopy(self.native).to("cpu")
            if hasattr(model, "merge_and_unload"): model = model.merge_and_unload()
            Chronos2Pipeline(model=model).save_pretrained(destination)
        else:
            import shutil
            shutil.copyfile(self.source / "model-config.yaml", destination / "model-config.yaml")
            torch.save({k: v.detach().cpu() for k, v in self.native.state_dict().items()}, destination / "model.ckpt")
        return destination


def masked_mape(prediction, examples):
    import torch
    target = torch.tensor(np.stack([e.target for e in examples]), device=prediction.device)
    threshold = torch.tensor([e.threshold for e in examples], device=prediction.device)[:, None]
    valid = torch.isfinite(target) & (target.abs() > threshold)
    if not valid.any(): raise ContractError("No eligible MAPE targets")
    if not torch.isfinite(prediction[valid]).all(): raise ContractError("Nonfinite model predictions")
    return ((prediction[valid] - target[valid]).abs() / target[valid].abs()).mean()


def evaluate(backend, frame, meta, config, origins, h, context, features):
    import torch
    backend.native.eval(); values = []
    with torch.no_grad():
        for origin in origins:
            e = cluster_example(frame, meta, config, origin, h, context, features)
            values.append(backend.point([e]).detach().cpu().numpy()[0])
    prediction = np.maximum(np.asarray(values), 0)
    y, valid, _ = actual_matrix(frame, origins, h)
    return mape_score(y, prediction, valid, config["mape_threshold_kw"])["MAPE"], prediction


def train_stage(backend, sampler, directory, *, steps, identity, learning_rate=1e-5, evaluate_fn=None,
                eval_every=50, patience=4, batch_size=1, accumulation=1, resume=None):
    """Safe tensor/primitive checkpoints include optimizer, sampler and RNG state."""
    import torch
    identity = {**identity, "device": backend.device}
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    parameters = {n: p for n, p in backend.native.named_parameters() if p.requires_grad}
    if not parameters: raise ContractError("No trainable foundation parameters")
    optimizer = torch.optim.AdamW(parameters.values(), lr=learning_rate, weight_decay=.01)
    start, best, stale, best_weights = 0, float("inf"), 0, None
    if resume:
        receipt = read_json(Path(resume).with_suffix(".json"))
        if sha256_file(resume) != receipt["sha256"]: raise ContractError("Resume checkpoint hash mismatch")
        checkpoint = torch.load(resume, map_location=backend.device, weights_only=True)
        if checkpoint["identity"] != identity: raise ContractError("Resume data/model/settings identity differs")
        if set(checkpoint["weights"]) != set(parameters): raise ContractError("Resume parameter set differs")
        for n, p in parameters.items(): p.data.copy_(checkpoint["weights"][n])
        optimizer.load_state_dict(checkpoint["optimizer"])
        sampler.restore(json.loads(checkpoint["sampler_json"]))
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if backend.device == "cuda": torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint["cuda_rng"]])
        start, best, stale = checkpoint["step"], checkpoint["best"], checkpoint["stale"]
        best_weights = checkpoint["best_weights"]
    def snapshot(step):
        state = {"identity": identity, "step": step, "weights": {n: p.detach().cpu().clone() for n, p in parameters.items()},
            "optimizer": optimizer.state_dict(), "sampler_json": json.dumps(sampler.state()), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if backend.device == "cuda" else [],
            "best": best, "stale": stale, "best_weights": best_weights}
        path = directory / f"step_{step:06d}.pt"
        torch.save(state, path)
        receipt = {"checkpoint": str(path), "sha256": sha256_file(path), "step": step}
        write_json(path.with_suffix(".json"), receipt)
        write_json(directory / "latest.json", receipt)
    if evaluate_fn is not None and best_weights is None:
        best = float(evaluate_fn()); best_weights = {n: p.detach().cpu().clone() for n, p in parameters.items()}
        write_json(directory / "step_zero.json", {"validation_MAPE": best, "step": 0})
    snapshot(start)
    log = directory / "training.jsonl"
    completed = start
    started = time.perf_counter()
    for step in range(start+1, int(steps)+1):
        backend.native.train(); optimizer.zero_grad(); losses = []; exhausted = False
        for _ in range(accumulation):
            examples = []
            for _ in range(batch_size):
                try: examples.append(sampler.next())
                except StopIteration: exhausted = True; break
            if not examples: break
            loss = masked_mape(backend.point(examples), examples)
            (loss / accumulation).backward(); losses.append(float(loss.detach()))
            if exhausted: break
        if not losses: break
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1., error_if_nonfinite=True)
        optimizer.step(); completed = step
        elapsed = time.perf_counter()-started
        row = {"step": step, "training_MAPE": 100*float(np.mean(losses)), "phase": identity["phase"],
               "elapsed_seconds": elapsed, "estimated_remaining_seconds": elapsed/max(1, step-start)*(steps-step)}
        if evaluate_fn is not None and (step % eval_every == 0 or step == steps or exhausted):
            score = float(evaluate_fn()); row["validation_MAPE"] = score
            if score < best:
                best, stale = score, 0; best_weights = {n: p.detach().cpu().clone() for n, p in parameters.items()}
            else: stale += 1
        with log.open("a", encoding="utf-8") as f: f.write(json.dumps(row)+"\n")
        if step % eval_every == 0 or step == steps or exhausted:
            snapshot(step); print(json.dumps(row), flush=True)
        if exhausted or stale >= patience: break
    if completed > start and not (directory/f"step_{completed:06d}.pt").exists(): snapshot(completed)
    if best_weights is not None:
        for n, p in parameters.items(): p.data.copy_(best_weights[n].to(p.device))
    backend.native.eval()
    audit = {"steps_completed": completed, "trainable_parameters": sum(p.numel() for p in parameters.values()),
             "best_screen_validation_MAPE": best if np.isfinite(best) else None, "sampler": sampler.audit()}
    write_json(directory / "audit.json", audit)
    return audit


def resolve_base(kind, config):
    import os
    from src.models.foundation.offline import resolve_checkpoint
    ids = {"chronos2": ("amazon/chronos-2", ("config.json", "model.safetensors")),
           "tirex2": ("NX-AI/TiRex-2", ("model-config.yaml", "model.ckpt"))}
    name, files = ids[kind]
    explicit = os.environ.get(kind.upper()+"_CHECKPOINT")
    if explicit: return Path(explicit).resolve()
    cache = config.get("foundation", {}).get("weights_cache", "models/cache")
    try: return Path(resolve_checkpoint(name, cache, files, allow_download=False).snapshot_dir)
    except FileNotFoundError:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(name, allow_patterns=list(files)))


def preflight_backend(kind, source, device):
    """Fail before hours of fitting if kernels or the differentiable API fail."""
    import torch
    backend = Backend(kind, source, device)
    example = Example(np.linspace(600, 610, 96, dtype="float32"),
                      np.linspace(20, 60, 96, dtype="float32")[None], np.array([700.], dtype="float32"), 1.)
    point = backend.point([example])
    loss = masked_mape(point, [example]); loss.backward()
    gradients = [p.grad for p in backend.native.parameters() if p.requires_grad and p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise ContractError(f"{kind}: finite gradients unavailable")
    if not any(torch.count_nonzero(g) for g in gradients): raise ContractError(f"{kind}: no nonzero adaptation gradient")
    result = {"kind": kind, "device": device, "finite_predictions": True, "finite_nonzero_gradients": True,
              "synthetic_preflight_only": True, "optimizer_updates": 0}
    del backend; gc.collect()
    if device == "cuda": torch.cuda.empty_cache()
    return result


def train_foundations(run, bundle, handoff, config, frame, meta, *, engine="foundation", cpu_smoke=False, resume=None):
    import torch
    from src.forecasting.gpu import _entry
    settings = config.get("foundation_training", {})
    models = settings.get("models", ["chronos2", "tirex2"]) if engine in ("foundation", "all") else [engine]
    device = "cpu" if cpu_smoke else "cuda"
    torch.manual_seed(config["seed"]); torch.set_num_threads(4)
    if device == "cuda": torch.cuda.manual_seed_all(config["seed"])
    features, selection = cluster_features(frame, meta, config, settings.get("max_features", 16))
    pd.DataFrame(selection).to_csv(run.path / "foundation_feature_selection.csv", index=False)
    horizons = {"15min": 1} if cpu_smoke else config["horizons"]
    resume_phase = None; resume_source = None
    if resume:
        receipt = read_json(Path(resume).with_suffix(".json"))
        if sha256_file(resume) != receipt["sha256"]: raise ContractError("Resume checkpoint hash mismatch")
        saved = torch.load(resume, map_location="cpu", weights_only=True)["identity"]
        if saved["data"] != handoff["training_identity"] or saved["kind"] not in models:
            raise ContractError("Resume package/model differs")
        models = [saved["kind"]]; resume_phase = saved["phase"]
        resume_source = Path(saved["source_checkpoint"])
        if resume_phase != "node_pretrain":
            if resume_phase not in horizons: raise ContractError("Resume horizon differs")
            horizons = {resume_phase: horizons[resume_phase]}
    write_json(run.path / "training_settings.json", {"settings": settings, "models": models, "selected_features": features,
        "selection_metric": "MAPE", "cpu_smoke_only": cpu_smoke, "contains_test_labels": False})
    if settings.get("node_pretrain", False) and "node_panel" not in meta:
        raise ContractError("Node pretraining requires an exported rich node panel")
    selected, records, daily = {}, [], []
    sources = {kind: resolve_base(kind, config) for kind in models}
    checks = [preflight_backend(kind, source, device) for kind, source in sources.items()]
    write_json(run.path / "backend_preflight.json", {"checks": checks, "versions": {
        n: packages.version(n) for n in ("torch", "chronos-forecasting", "tirex-2", "peft", "numpy", "pandas")}})
    pool = None
    if settings.get("node_pretrain", True) and "node_panel" in meta and resume_phase in (None, "node_pretrain"):
        pool = NodePool(meta["node_panel"], config, run.path / "node_pool", settings.get("max_node_features", 8))
    for kind in models:
        source = sources[kind]
        source_hash = {p.name: sha256_file(p) for p in source.iterdir() if p.is_file() and p.suffix in (".json", ".yaml", ".ckpt", ".safetensors")}
        domain = resume_source if resume_phase not in (None, "node_pretrain") else source
        if pool is not None:
            backend = Backend(kind, source, device)
            node_h = 1 if cpu_smoke else settings.get("node_horizon", 96)
            node_context = 96 if cpu_smoke else settings.get("node_context", 288)
            sampler = NodeSampler(pool, node_h, node_context, config["seed"], max_windows=32 if cpu_smoke else None)
            batch_size = 1 if cpu_smoke else settings.get("batch_size", 1)
            accumulation = 1 if cpu_smoke else settings.get("gradient_accumulation", 4)
            steps = math.ceil(len(sampler.windows) / (batch_size*accumulation))
            cap = settings.get("node_max_steps")
            if cap is not None: steps = min(steps, int(cap))
            identity = {"data": handoff["training_identity"], "kind": kind, "phase": "node_pretrain", "base": source_hash,
                        "horizon": node_h, "context": node_context, "settings": config_digest(settings), "source_checkpoint": str(source.resolve())}
            print(f"[foundation nodes] {kind} windows={len(sampler.windows)} optimizer_steps={1 if cpu_smoke else steps}", flush=True)
            train_stage(backend, sampler, run.path / (kind+"_node_training"), steps=1 if cpu_smoke else steps, identity=identity,
                learning_rate=settings.get("learning_rate", 1e-5), batch_size=batch_size, accumulation=accumulation,
                eval_every=settings.get("eval_every", 50), resume=resume if resume_phase == "node_pretrain" else None)
            domain = backend.save(run.path / (kind+"_node_checkpoint"))
            del backend; gc.collect()
            if device == "cuda": torch.cuda.empty_cache()
        for horizon, h in horizons.items():
            context = 96 if cpu_smoke else settings.get("contexts", {}).get(horizon, 288 if h <= 16 else 672)
            origins, _ = plan(config, frame, "validation", h, context)
            if not len(origins): raise ContractError("No complete validation origins")
            count = 2 if cpu_smoke else settings.get("screen_origins", 32)
            screen = origins[np.unique(np.linspace(0, len(origins)-1, min(count, len(origins)), dtype=int))]
            if cpu_smoke: origins = screen
            backend = Backend(kind, domain, device)
            sampler = ClusterSampler(frame, meta, config, h, context, features, config["seed"])
            def assess(): return evaluate(backend, frame, meta, config, screen, h, context, features)[0]
            identity = {"data": handoff["training_identity"], "kind": kind, "phase": horizon, "base": source_hash,
                        "source_checkpoint": str(Path(domain).resolve()),
                        "domain_sha256": {p.name: sha256_file(p) for p in Path(domain).iterdir() if p.is_file() and p.suffix in (".json", ".yaml", ".ckpt", ".safetensors")},
                        "features": features, "context": context, "horizon": h, "settings": config_digest(settings)}
            train_stage(backend, sampler, run.path / f"{kind}_{horizon}_training", steps=1 if cpu_smoke else settings.get("cluster_steps", 500),
                identity=identity, learning_rate=settings.get("learning_rate", 1e-5), evaluate_fn=assess,
                eval_every=1 if cpu_smoke else settings.get("eval_every", 50), patience=settings.get("patience", 4),
                batch_size=1 if cpu_smoke else settings.get("batch_size", 1), accumulation=1 if cpu_smoke else settings.get("gradient_accumulation", 4), resume=resume if resume_phase == horizon else None)
            tuned_score, pred = evaluate(backend, frame, meta, config, origins, h, context, features)
            checkpoint = backend.save(run.path / f"{kind}_{horizon}_best")
            del backend; gc.collect()
            if device == "cuda": torch.cuda.empty_cache()
            options = {"pad_context": False, "tta_sign_flip": False, "tta_diff": True} if kind == "tirex2" else {}
            model = FoundationModel(kind, checkpoint=checkpoint, features=features, max_horizon=h, context_points=context, inference_options=options)
            y, mask, _ = actual_matrix(frame, origins, h)
            entry = _entry(bundle, model, f"{kind}_adapted_{horizon}", context, tuned_score, y, mask, pred)
            entry["adaptation_status"] = "adapted"
            probe, _ = predict_frame(model, config, frame, meta, origins[:1], h, context, chunk=1)
            np.testing.assert_allclose(probe, pred[:1], rtol=1e-4, atol=.01,
                                       err_msg="Exported CPU model differs from differentiable training forecast")
            write_json(run.path/f"{kind}_{horizon}_CPU_restore.json", {
                "max_absolute_difference_kw": float(np.max(np.abs(probe-pred[:1]))), "cpu_smoke_only": cpu_smoke})
            del model; gc.collect()
            records.append({"horizon": horizon, "variant": "adapted", **entry})
            # Equal features, history, horizon, inference options and origins.
            baseline = Backend(kind, source, device, adapt=False)
            base_score, base_pred = evaluate(baseline, frame, meta, config, origins, h, context, features)
            del baseline; gc.collect()
            if device == "cuda": torch.cuda.empty_cache()
            base_model = FoundationModel(kind, checkpoint=source, features=features, max_horizon=h, context_points=context, inference_options=options)
            base_entry = _entry(bundle, base_model, f"{kind}_zero_shot_{horizon}", context, base_score, y, mask, base_pred)
            base_entry["adaptation_status"] = "zero_shot"
            records.append({"horizon": horizon, "variant": "zero_shot", **base_entry})
            for variant, values in (("adapted", pred), ("zero_shot", base_pred)):
                for day in origins.normalize().unique():
                    ids = origins.normalize() == day
                    daily.append({"kind": kind, "horizon": horizon, "variant": variant, "origin_day_UTC": str(day.date()),
                        **mape_score(y[ids], values[ids], mask[ids], config["mape_threshold_kw"])})
            pd.DataFrame(daily).to_csv(run.path / "validation_by_day.csv", index=False)
            winner = entry if tuned_score < base_score else base_entry
            if horizon not in selected or winner["validation_MAPE"] < selected[horizon]["validation_MAPE"]: selected[horizon] = winner
            np.savez_compressed(run.path/f"{kind}_{horizon}_validation.npz", origins_ns=origins.asi8, actual=y, mask=mask, adapted=pred, zero_shot=base_pred)
            pd.DataFrame(records).to_csv(run.path / "validation_models.csv", index=False)
            print(f"[foundation validation] {kind} {horizon} adapted={tuned_score:.5f}% zero_shot={base_score:.5f}%", flush=True)
    return selected, records
