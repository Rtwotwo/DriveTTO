"""Self-contained TTO followed by bounded, four-context correction."""

import numpy as np
import torch
from navsim.agents.drivetto_navhard_epdms.tto.pipeline.base import DriveTTOSharedAgent
from navsim.agents.drivetto_navhard_epdms.models.chainflow_provider import ChainFlowProvider
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import VARIANTS
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import eligibility
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import make_partials
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import score_bank
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import choose


class DriveTTOBoundedAgent(DriveTTOSharedAgent):
    def __init__(
        self, anchor, auxiliary, guard, device="cuda:0", variant="joint_bounded", cached_only=False
    ):
        super().__init__(anchor, auxiliary, guard, device, variant)
        self.cached_only = cached_only

    def name(self):
        return "DriveTTO-Bounded"

    def initialize(self):
        if self.provider is None:
            self.anchor.initialize()
            self.provider = ChainFlowProvider(
                self.auxiliary_config, self.device, online=not self.cached_only
            )
            self.eval().requires_grad_(False)

    @torch.inference_mode()
    def compute_batch(self, inputs, cached=None):
        if cached is None:
            assert not self.cached_only, "Full observation inference requires online VLM"
            super().compute_batch(inputs)
            cached = self.last_candidates
        assert len(inputs) == len(cached)
        self.last_source_candidates = cached
        enabled = [eligibility(s, self.guard) for s in cached]
        engine = self.anchor.engine
        if any(x[0] for x in enabled):
            features = [engine.builder.compute_features(ai) for ai in inputs]
            features = {
                k: torch.stack([v[k] for v in features]).to(self.device) for k in features[0]
            }
            ego, scene = engine.encode(features)
        rows, arrays = [], []
        for j, (ai, old, (eligible, raw_index, current_index)) in enumerate(
            zip(inputs, cached, enabled)
        ):
            incumbent = old["bank"][current_index].copy()
            if not eligible:
                bank = incumbent[None]
                gains = np.zeros((1, 2, 2))
                comps = np.zeros((1, 2, 2, 6))
                families = {n: [0] for n in VARIANTS}
                labels = [{"family": "baseline", "alpha": 0.0}]
                attempted = []
                parity = 0.0
            else:
                te = (ego[j : j + 1], scene[j : j + 1])
                ce = self.provider.encode_observation(ai)
                tn, cn = old["drivor_native"], old["cf_native"]
                check, _ = score_bank(engine, te, tn, self.provider.scorer, ce, cn, old["bank"])
                parity = float(np.max(np.abs(check - old["gains"])))
                assert parity <= 2e-7, ("Reference scoring drift", ai.token, parity)
                speed = float(features["ego_status"][j, -1, 3])
                bank, labels, families, attempted = make_partials(
                    engine.model, incumbent, old["bank"][raw_index], speed, self.device, self.guard
                )
                gains, comps = score_bank(engine, te, tn, self.provider.scorer, ce, cn, bank)
            selected = choose(bank, gains, families, self.guard)
            outputs = {n: bank[index].copy() for n, index in selected.items()}
            diag = dict(
                eligible=eligible,
                raw_index=raw_index,
                current_index=current_index,
                reference_gain_max_error=parity,
                selected=selected,
                labels=labels,
                families=families,
                attempted=attempted,
                gains=gains.tolist(),
            )
            rows.append((outputs, diag))
            arrays.append(dict(bank=bank, gains=gains, component_gains=comps, families=families))
        self.last_candidates = arrays
        return rows
