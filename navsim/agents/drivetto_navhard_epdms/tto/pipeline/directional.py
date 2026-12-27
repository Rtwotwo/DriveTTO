"""Independent full-observation TTO plus directional/temporal corrections."""

import numpy as np
import torch
from navsim.agents.drivetto_navhard_epdms.tto.pipeline.bounded import DriveTTOBoundedAgent
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import eligibility
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import score_bank
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import choose as bounded_choose
from navsim.agents.drivetto_navhard_epdms.tto.search.directional import VARIANTS
from navsim.agents.drivetto_navhard_epdms.tto.search.directional import make_directions
from navsim.agents.drivetto_navhard_epdms.tto.search.directional import choose


class DriveTTODirectionalAgent(DriveTTOBoundedAgent):
    def __init__(
        self, anchor, auxiliary, guard, device="cuda:0", variant="union_safety", cached_only=False
    ):
        super().__init__(anchor, auxiliary, guard, device, variant, cached_only)

    def name(self):
        return "DriveTTO-Directional"

    @torch.inference_mode()
    def compute_batch(self, inputs, cached=None):
        if cached is None:
            assert not self.cached_only
            super().compute_batch(inputs)
            cached = [
                dict(source=s, bounded=b)
                for s, b in zip(self.last_source_candidates, self.last_candidates)
            ]
        assert len(inputs) == len(cached)
        flags = [eligibility(c["source"], self.guard) for c in cached]
        engine = self.anchor.engine
        if any(f[0] for f in flags):
            features = [engine.builder.compute_features(ai) for ai in inputs]
            features = {
                k: torch.stack([f[k] for f in features]).to(self.device) for k in features[0]
            }
            ego, scene = engine.encode(features)
        rows, arrays = [], []
        for j, (ai, c, (eligible, raw_index, _)) in enumerate(zip(inputs, cached, flags)):
            source, bounded = c["source"], c["bounded"]
            old_selection = bounded_choose(
                bounded["bank"], bounded["gains"], bounded["families"], self.guard
            )
            incumbent = bounded["bank"][old_selection["pose_fixed"]].copy()
            if eligible:
                te = (ego[j : j + 1], scene[j : j + 1])
                ce = self.provider.encode_observation(ai)
                tn, cn = source["drivor_native"], source["cf_native"]
                reference, _ = score_bank(
                    engine, te, tn, self.provider.scorer, ce, cn, bounded["bank"]
                )
                parity = float(np.max(np.abs(reference - bounded["gains"])))
                assert parity <= 2e-7, ("Prior scoring drift", ai.token, parity)
                bank, labels, families, attempted, extra = make_directions(
                    source, raw_index, incumbent, self.guard
                )
                gains, components = score_bank(engine, te, tn, self.provider.scorer, ce, cn, bank)
            else:
                bank = incumbent[None]
                gains = np.zeros((1, 2, 2))
                components = np.zeros((1, 2, 2, 6))
                labels = [dict(family="baseline", source=-1, alpha=0.0)]
                families = {n: [0] for n in VARIANTS}
                attempted = []
                extra = []
                parity = 0.0
            selected = choose(bank, gains, components, families, self.guard)
            outputs = {n: bank[i].copy() for n, i in selected.items()}
            diag = dict(
                eligible=eligible,
                raw_index=raw_index,
                prior_selected=old_selection["pose_fixed"],
                reference_gain_max_error=parity,
                selected=selected,
                labels=labels,
                families=families,
                attempted=attempted,
                extra_sources=extra,
                gains=gains.tolist(),
            )
            rows.append((outputs, diag))
            arrays.append(
                dict(bank=bank, gains=gains, component_gains=components, families=families)
            )
        self.last_candidates = arrays
        return rows
