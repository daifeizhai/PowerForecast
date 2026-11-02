"""Shared node temporal encoder with cluster MAPE and node-power auxiliary MAPE."""
from __future__ import annotations

import numpy as np

from src.data.contracts import ContractError
from src.forecasting.sequence import SequenceModel, make_network
from src.forecasting.node_inputs import attach_panel, fields, node_targets, training_node_statistics
from src.forecasting.contracts import STEP, build_inputs, labels, timestamp
from src.models.acmetrace_multivariate import last_observed, mape_score


def network(slow_channels, fast_channels, width, context, fast_context, horizon):
    import torch
    from torch import nn
    class NodeNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.slow = make_network(slow_channels, width, context, width)
            self.fast = make_network(fast_channels, width, fast_context, width)
            # Embedding heads must have nonzero weights, otherwise zero outer
            # residual heads would prevent either encoder from receiving gradients.
            nn.init.xavier_uniform_(self.slow.head.weight); nn.init.xavier_uniform_(self.fast.head.weight)
            self.node_head = nn.Linear(width+2, 1)
            self.cluster_head = nn.Linear(3*width+4, horizon)
            for head in (self.node_head, self.cluster_head):
                nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
        def forward(self, slow, fast, power, power_mask):
            b, minutes, nodes, features = fast.shape
            encoded = self.fast(fast.permute(0, 2, 3, 1).reshape(b*nodes, features, minutes)).reshape(b, nodes, -1)
            node = torch.cat([encoded, power[..., None], power_mask[..., None]], dim=-1)
            known = (fast[..., features//2:].sum(dim=(1, 3))>0)|power_mask.bool()
            count = known.sum(dim=1, keepdim=True).clamp_min(1)
            mean = (node*known[..., None]).sum(dim=1)/count
            maximum = node.masked_fill(~known[..., None], -1e9).max(dim=1).values
            maximum = torch.where(known.any(dim=1, keepdim=True), maximum, 0)
            cluster = self.cluster_head(torch.cat([self.slow(slow), mean, maximum], dim=1))
            auxiliary = self.node_head(node)[..., 0]
            return cluster, auxiliary
    return NodeNetwork()


class NodeSequenceModel(SequenceModel):
    kind = "node_tcn"
    def __init__(self, features, fast_fields, context=96, fast_context=60, horizon=1, width=8,
                 seed=20261030, threshold_kw=1.0, auxiliary_weight=.1):
        super().__init__(features, context, horizon, width, seed, threshold_kw)
        self.params.update(fast_fields=list(fast_fields), fast_context=fast_context, auxiliary_weight=auxiliary_weight)
        self.fast_center = None; self.fast_scale = None; self.node_scale = None; self.node_observation_counts = None

    def _make(self):
        return network(3*(len(self.params["features"])+1), 2*len(self.params["fast_fields"]),
                       self.params["width"], self.params["context"], self.params["fast_context"], self.params["horizon"])

    def designs(self, inputs):
        node = inputs.metadata.get("node_history")
        if not node or not node.get("availability_checked") or node["fields"] != self.params["fast_fields"]:
            raise ContractError("node_tcn requires audited minute node histories with the trained field order")
        raw = node["values"]; mask = np.isfinite(raw)
        normalized = np.where(mask, np.clip((raw-self.fast_center)/self.fast_scale, -20, 20), 0)
        fast = np.concatenate([normalized, mask.astype("float32")], axis=-1).astype("float32")
        powers = node["last_power_kw"]; pmask = np.isfinite(powers)
        anchor = np.where(pmask, powers, self.node_scale).astype("float32")
        return self.design(inputs), fast, (anchor/self.node_scale).astype("float32"), pmask.astype("float32"), anchor

    def predict(self, inputs):
        import torch
        if self.network is None: raise ContractError("Untrained node model")
        self.network.eval(); device = next(self.network.parameters()).device
        slow, fast, power, mask, _ = self.designs(inputs)
        with torch.inference_mode():
            delta, _ = self.network(*[torch.tensor(v, device=device) for v in (slow, fast, power, mask)])
        return last_observed(inputs)[:, None]+delta.detach().cpu().numpy()[:, :inputs.horizon]*self.target_scale

    def fit_streaming(self, frame, metadata, config, train_origins, validation_origins, *,
                      epochs=40, batch_size=4, learning_rate=.001, device="cuda", patience=6, feature_dropout=.15):
        import torch
        import pandas as pd
        if device.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("NVIDIA CUDA required")
        torch.manual_seed(self.params["seed"]); torch.set_num_threads(4)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(self.params["seed"])
            torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
        panel = metadata["node_panel"]; latency = config["protocol"]["latency_minutes"]
        train_end = timestamp(config["protocol"]["train_end"])
        train = frame.loc[frame.index+STEP+pd.Timedelta(latency, unit="min")<=train_end]
        columns = ["power_kw", *self.params["features"]]
        self.center = np.array([float(train[n].median()) if train[n].notna().any() else 0 for n in columns])
        self.scale = np.array([max(float(train[n].std(ddof=0)), .001) if train[n].notna().any() else 1 for n in columns])
        self.target_scale = max(float(train.power_kw.abs().median()), 1)
        self.fast_center, self.fast_scale, self.node_observation_counts, self.fit_audit = training_node_statistics(panel, train_end, latency, origins=train_origins, fast_context=self.params["fast_context"])
        from src.forecasting.node_inputs import mapped
        from src.utils import resolve_path
        source_power = mapped(str(resolve_path(panel["cache_root"])/panel["power_file"]))
        limit = len(train)
        self.node_scale = max(float(np.nanmedian(source_power[:limit])), .01)
        from src.forecasting.contracts import STEP_NS
        import pandas as pd
        label_indices = (pd.DatetimeIndex(train_origins).asi8-panel["start_ns"])//STEP_NS
        supervised = np.asarray(source_power[label_indices])
        self.fit_audit.update(training_origins=len(train_origins), nodes=len(panel["nodes"]),
            valid_node_power_auxiliary_targets=int((np.isfinite(supervised)&(supervised>.01)).sum()),
            node_target_usage="next interval labels used in training loss only; never inference inputs")
        self.network = self._make().to(device)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=learning_rate, weight_decay=.001)
        random = np.random.default_rng(self.params["seed"])
        best, best_state, stale = np.inf, None, 0
        def inputs_for(origins):
            x = build_inputs(frame, origins, self.params["horizon"], self.params["context"], self.params["features"], latency, metadata)
            return attach_panel(x, panel, latency, self.params["fast_context"])
        for epoch in range(int(epochs)):
            order = random.permutation(len(train_origins)); self.network.train()
            for offset in range(0, len(order), batch_size):
                inputs = inputs_for(train_origins[order[offset:offset+batch_size]])
                batch = labels(frame, inputs)
                valid = batch.target_valid_mask&(np.abs(batch.targets_kw)>self.params["threshold_kw"])
                if not valid.any(): continue
                slow, fast, power, pmask, anchor_node = self.designs(inputs)
                # Train for missing metric families and absent node power at serving.
                if feature_dropout:
                    f = len(self.params["fast_fields"])
                    missing = random.random((len(fast), f))<feature_dropout
                    fast = np.where(np.concatenate([missing, missing], axis=1)[:, None, None, :], 0, fast)
                    drop = random.random(pmask.shape)<feature_dropout
                    pmask = np.where(drop, 0, pmask); power = np.where(drop, 1, power)
                target = np.where(valid, (batch.targets_kw-last_observed(inputs)[:, None])/self.target_scale, 0).astype("float32")
                weight = np.where(valid, self.target_scale/np.maximum(np.abs(batch.targets_kw), self.params["threshold_kw"]), 0).astype("float32")
                future_node = node_targets(inputs, panel)
                nvalid = np.isfinite(future_node)&(future_node>.01)
                ntarget = np.where(nvalid, (future_node-anchor_node)/self.node_scale, 0).astype("float32")
                nw = np.where(nvalid, self.node_scale/np.maximum(np.abs(future_node), .01), 0).astype("float32")
                delta, auxiliary = self.network(*[torch.tensor(v, device=device) for v in (slow, fast, power, pmask)])
                y, w, ny, node_w = [torch.tensor(v, device=device) for v in (target, weight, ntarget, nw)]
                loss = (torch.abs(delta-y)*w).sum()/w.sum()
                if nvalid.any(): loss += self.params["auxiliary_weight"]*(torch.abs(auxiliary-ny)*node_w).sum()/node_w.sum()
                optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1); optimizer.step()
            ys, ps, masks = [], [], []
            for offset in range(0, len(validation_origins), batch_size):
                inputs = inputs_for(validation_origins[offset:offset+batch_size]); batch = labels(frame, inputs)
                ys.append(batch.targets_kw); masks.append(batch.target_valid_mask); ps.append(np.maximum(self.predict(inputs), 0))
            score = mape_score(np.concatenate(ys), np.concatenate(ps), np.concatenate(masks), self.params["threshold_kw"])["MAPE"]
            self.training_log.append({"epoch": epoch+1, "validation_MAPE": score})
            print(f"[node TCN H={self.params['horizon']}] epoch={epoch+1} validation_MAPE={score:.5f}%", flush=True)
            if score<best:
                best, stale = score, 0; best_state = {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()}
            else: stale += 1
            if stale>=patience: break
        if best_state is None: raise ContractError("No valid node model checkpoint")
        self.network.load_state_dict(best_state); self.network.to("cpu"); self.network.eval(); self.training_device=device
        return self

    def state_dict(self):
        state = super().state_dict()
        state.update(fast_center=self.fast_center.tolist(), fast_scale=self.fast_scale.tolist(), node_scale=self.node_scale,
                     node_observation_counts=self.node_observation_counts.tolist() if self.node_observation_counts is not None else [],
                     fit_audit=getattr(self, "fit_audit", {}))
        return state

    @classmethod
    def from_state(cls, state):
        import torch
        model = cls(**state["params"])
        for n in ("center", "scale", "fast_center", "fast_scale", "node_observation_counts"):
            setattr(model, n, np.asarray(state[n]))
        model.target_scale=state["target_scale"]; model.node_scale=state["node_scale"]
        model.training_device=state.get("training_device"); model.training_log=state.get("training_log", [])
        model.fit_audit=state.get("fit_audit", {})
        model.network=model._make()
        model.network.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k,v in state["weights"].items()})
        model.network.eval(); return model
