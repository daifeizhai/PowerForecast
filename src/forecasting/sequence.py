"""Small full-sequence TCN; identical inputs for CPU and NVIDIA training."""
from __future__ import annotations

import copy
import math

import numpy as np

from src.data.contracts import ContractError
from src.models.acmetrace_multivariate import last_observed, mape_score


def make_network(channels, width, context, horizon):
    import torch
    from torch import nn
    levels = max(1, math.ceil(math.log2((context-1)/4+1)))
    class Residual(nn.Module):
        def __init__(self, cin, dilation):
            super().__init__(); self.padding = 2*dilation
            self.a = nn.Conv1d(cin, width, 3, dilation=dilation, padding=self.padding)
            self.b = nn.Conv1d(width, width, 3, dilation=dilation, padding=self.padding)
            self.skip = nn.Conv1d(cin, width, 1) if cin != width else nn.Identity()
        def forward(self, x):
            a = torch.relu(self.a(x)[..., :-self.padding])
            b = self.b(a)[..., :-self.padding]
            return torch.relu(b + self.skip(x))
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.Sequential(*[Residual(channels if i == 0 else width, 2**i) for i in range(levels)])
            self.head = nn.Linear(2*width, horizon)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        def forward(self, x):
            hidden = self.blocks(x)
            return self.head(torch.cat([hidden[..., -1], hidden.mean(dim=-1)], dim=1))
    return Network()


class SequenceModel:
    kind = "tcn"
    def __init__(self, features, context=288, horizon=1, width=16, seed=20261030, threshold_kw=1.0):
        self.params = {"features": list(features), "context": int(context), "horizon": int(horizon),
                       "width": int(width), "seed": int(seed), "threshold_kw": float(threshold_kw)}
        self.center = None; self.scale = None; self.target_scale = None; self.network = None
        self.training_log = []; self.training_device = None

    def raw(self, inputs):
        values = [np.where(inputs.past_power_valid, inputs.past_power_kw, np.nan)]
        for name in self.params["features"]:
            j = inputs.covariate_names.index(name)
            values.append(np.where(inputs.past_covariate_mask[..., j], inputs.past_covariates[..., j], np.nan))
        return np.stack(values, axis=-1)

    def design(self, inputs):
        x = self.raw(inputs); mask = np.isfinite(x)
        normalized = np.where(mask, (x-self.center)/self.scale, 0.0)
        normalized = np.clip(normalized, -20, 20)
        # An explicit mask distinguishes a true normalized zero from missingness.
        positions = np.arange(x.shape[1])[None, :, None]
        last = np.maximum.accumulate(np.where(mask, positions, -x.shape[1]), axis=1)
        age = np.minimum((positions-last)/x.shape[1], 1.0)
        return np.concatenate([normalized, mask.astype(float), age], axis=-1).transpose(0, 2, 1).astype("float32")

    def fit(self, train, validation, *, epochs=40, batch_size=64, learning_rate=1e-3,
            device="cuda", patience=6, ramp_weight=1.0):
        import torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA training requested but NVIDIA CUDA is unavailable; use explicit cpu smoke mode only")
        torch.manual_seed(self.params["seed"]); np.random.seed(self.params["seed"])
        torch.set_num_threads(4)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(self.params["seed"])
            torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        raw = self.raw(train.inputs)
        with np.errstate(invalid="ignore"):
            center, scale = [], []
            for j in range(raw.shape[-1]):
                observed = raw[..., j][np.isfinite(raw[..., j])]
                center.append(float(np.median(observed)) if len(observed) else 0.0)
                scale.append(max(float(np.std(observed)), 1e-3) if len(observed) else 1.0)
        self.center, self.scale = np.asarray(center), np.asarray(scale)
        y = train.targets_kw
        valid = train.target_valid_mask & (np.abs(y) > self.params["threshold_kw"])
        if not valid.any(): raise ContractError("No valid training targets")
        self.target_scale = max(float(np.median(np.abs(y[valid]))), 1.0)
        anchor = last_observed(train.inputs)
        x = torch.tensor(self.design(train.inputs))
        target = torch.tensor(np.where(valid, (y-anchor[:, None])/self.target_scale, 0), dtype=torch.float32)
        weight = np.where(valid, self.target_scale/np.maximum(np.abs(y), self.params["threshold_kw"]), 0)
        if ramp_weight > 1:
            change = np.abs(y-anchor[:, None])
            limit = float(np.quantile(change[valid], 0.9))
            weight *= np.where(change >= limit, ramp_weight, 1.0)
        weight = torch.tensor(weight, dtype=torch.float32)
        self.network = make_network(x.shape[1], self.params["width"], self.params["context"], self.params["horizon"]).to(device)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=learning_rate, weight_decay=1e-4)
        best, best_state, stale = float("inf"), None, 0
        generator = torch.Generator().manual_seed(self.params["seed"])
        for epoch in range(int(epochs)):
            self.network.train()
            for ids in torch.randperm(len(x), generator=generator).split(batch_size):
                xb, yb, wb = x[ids].to(device), target[ids].to(device), weight[ids].to(device)
                if float(wb.sum()) == 0: continue
                prediction = self.network(xb)
                loss = (torch.abs(prediction-yb)*wb).sum()/wb.sum()
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0); optimizer.step()
            score = mape_score(validation.targets_kw, self.predict(validation.inputs), validation.target_valid_mask, self.params["threshold_kw"])["MAPE"]
            self.training_log.append({"epoch": epoch+1, "validation_MAPE": score})
            print(f"[TCN {self.params['horizon']} steps] epoch={epoch+1} validation_MAPE={score:.5f}%", flush=True)
            if score < best:
                best, stale = score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()}
            else: stale += 1
            if stale >= patience: break
        self.network.load_state_dict(best_state); self.network.to("cpu"); self.network.eval()
        self.training_device = device
        return self

    def fit_streaming(self, frame, metadata, config, train_origins, validation_origins, *,
                      epochs=60, batch_size=64, learning_rate=1e-3, device="cuda", patience=8,
                      feature_dropout=0.15):
        """Generate windows batch by batch: host RAM does not grow as N*L*F."""
        import torch
        from src.forecasting.contracts import STEP, build_inputs, labels, timestamp
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("NVIDIA CUDA required; no silent CPU fallback")
        torch.manual_seed(self.params["seed"]); torch.set_num_threads(4)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(self.params["seed"])
            torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        latency = config["protocol"]["latency_minutes"]
        available = frame.index + STEP + __import__("pandas").Timedelta(latency, unit="min")
        train_frame = frame.loc[available <= timestamp(config["protocol"]["train_end"])]
        columns = ["power_kw", *self.params["features"]]
        self.center = np.array([float(train_frame[c].median()) if train_frame[c].notna().any() else 0 for c in columns])
        self.scale = np.array([max(float(train_frame[c].std(ddof=0)), .001) if train_frame[c].notna().any() else 1 for c in columns])
        self.target_scale = max(float(train_frame.power_kw.abs().median()), 1)
        self.network = make_network(3*len(columns), self.params["width"], self.params["context"], self.params["horizon"]).to(device)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=learning_rate, weight_decay=1e-4)
        random = np.random.default_rng(self.params["seed"])
        best, best_state, stale = float("inf"), None, 0
        def inputs_for(origins):
            return build_inputs(frame, origins, self.params["horizon"], self.params["context"], self.params["features"], latency, metadata)
        for epoch in range(int(epochs)):
            order = random.permutation(len(train_origins))
            self.network.train()
            for offset in range(0, len(order), batch_size):
                inputs = inputs_for(train_origins[order[offset:offset+batch_size]])
                batch = labels(frame, inputs)
                valid = batch.target_valid_mask & (np.abs(batch.targets_kw)>self.params["threshold_kw"])
                if not valid.any(): continue
                design = self.design(inputs)
                # Optional field loss is seen during training, not invented as real zeros.
                if feature_dropout:
                    for sample in range(len(design)):
                        missing = np.flatnonzero(random.random(len(columns)-1) < feature_dropout)+1
                        design[sample, missing] = 0
                        design[sample, missing+len(columns)] = 0
                        design[sample, missing+2*len(columns)] = 1
                anchor = last_observed(inputs)[:, None]
                target = np.where(valid, (batch.targets_kw-anchor)/self.target_scale, 0).astype("float32")
                weights = np.where(valid, self.target_scale/np.maximum(np.abs(batch.targets_kw), self.params["threshold_kw"]), 0).astype("float32")
                xb = torch.tensor(design, device=device)
                yb, wb = torch.tensor(target, device=device), torch.tensor(weights, device=device)
                loss = (torch.abs(self.network(xb)-yb)*wb).sum()/wb.sum()
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0); optimizer.step()
            actual, predictions, masks = [], [], []
            for offset in range(0, len(validation_origins), batch_size):
                inputs = inputs_for(validation_origins[offset:offset+batch_size]); batch = labels(frame, inputs)
                actual.append(batch.targets_kw); masks.append(batch.target_valid_mask); predictions.append(self.predict(inputs))
            score = mape_score(np.concatenate(actual), np.concatenate(predictions), np.concatenate(masks), self.params["threshold_kw"])["MAPE"]
            self.training_log.append({"epoch": epoch+1, "validation_MAPE": score})
            print(f"[TCN streaming H={self.params['horizon']} L={self.params['context']}] epoch={epoch+1} validation_MAPE={score:.5f}%", flush=True)
            if score < best:
                best, stale = score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()}
            else: stale += 1
            if stale >= patience: break
        self.network.load_state_dict(best_state); self.network.to("cpu"); self.network.eval()
        self.training_device = device
        return self

    def predict(self, inputs):
        import torch
        if self.network is None: raise ContractError("Untrained sequence model")
        device = next(self.network.parameters()).device
        self.network.eval(); outputs = []
        with torch.inference_mode():
            x = self.design(inputs)
            for offset in range(0, len(x), 128):
                out = self.network(torch.tensor(x[offset:offset+128], device=device)).detach().cpu().numpy()
                outputs.append(out)
        delta = np.concatenate(outputs, axis=0)[:, :inputs.horizon]
        return delta*self.target_scale + last_observed(inputs)[:, None]

    def state_dict(self):
        if self.network is None: raise ContractError("Cannot save untrained TCN")
        return {"kind": self.kind, "params": self.params, "center": self.center.tolist(), "scale": self.scale.tolist(),
                "target_scale": self.target_scale, "training_device": self.training_device,
                "training_log": self.training_log,
                "weights": {k: v.detach().cpu().numpy().tolist() for k, v in self.network.state_dict().items()}}

    @classmethod
    def from_state(cls, state):
        import torch
        model = cls(**state["params"])
        model.center, model.scale = np.asarray(state["center"]), np.asarray(state["scale"])
        model.target_scale, model.training_device = state["target_scale"], state.get("training_device")
        model.training_log = state.get("training_log", [])
        model.network = make_network(3*len(model.center), model.params["width"], model.params["context"], model.params["horizon"])
        model.network.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in state["weights"].items()})
        model.network.eval()
        return model
