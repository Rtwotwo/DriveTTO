"""Frozen full-pipeline agent plus isolated terminal-constraint ablations."""

import numpy as np
import torch
from navsim.agents.drivetto_navhard_epdms.tto.pipeline.directional import DriveTTODirectionalAgent
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import score_bank
from navsim.agents.drivetto_navhard_epdms.tto.search.terminal import make_bank
from navsim.agents.drivetto_navhard_epdms.tto.search.terminal import choose
from navsim.agents.drivetto_navhard_epdms.tto.search.terminal import VARIANTS


class DriveTTONavhardEPDMSAgent(DriveTTODirectionalAgent):
    def __init__(
        self,
        anchor,
        auxiliary,
        guard,
        terminal,
        device="cuda:0",
        variant="fixed_xy",
        cached_only=False,
    ):
        super().__init__(anchor, auxiliary, guard, device, variant, cached_only)
        self.terminal = dict(terminal)

    def name(self):
        return "DriveTTO-Navhard-EPDMS"

    @torch.inference_mode()
    def compute_batch(self, inputs, cached=None):
        if cached is None:
            assert not self.cached_only
            prior = super().compute_batch(inputs)
            cached = [
                dict(incumbent=p[0]["union"], source=s)
                for p, s in zip(prior, self.last_source_candidates)
            ]
        engine = self.anchor.engine
        features = [engine.builder.compute_features(ai) for ai in inputs]
        features = {k: torch.stack([f[k] for f in features]).to(self.device) for k in features[0]}
        ego, scene = engine.encode(features)
        rows, arrays = [], []
        for j, (ai, saved) in enumerate(zip(inputs, cached)):
            incumbent = saved["incumbent"]
            source = saved["source"]
            speed = float(features["ego_status"][j, -1, 3])
            bank, info = make_bank(
                engine.model,
                incumbent,
                source["bank"][0],
                speed,
                ai.token,
                self.device,
                self.guard,
                self.terminal,
            )
            ce = self.provider.encode_observation(ai)
            gains, components = score_bank(
                engine,
                (ego[j : j + 1], scene[j : j + 1]),
                source["drivor_native"],
                self.provider.scorer,
                ce,
                source["cf_native"],
                bank,
            )
            selected, robust = choose(bank, gains, info, self.guard, self.terminal)
            outputs = {n: bank[i].copy() for n, i in selected.items()}
            diag = {
                "selected": selected,
                "valid_candidates": int(info["valid"].sum()),
                "projection_valid_xy": int(info["valid"][info["families"]["fixed_xy"][1:]].sum()),
                "projection_valid_pose": int(
                    info["valid"][info["families"]["fixed_pose"][1:]].sum()
                ),
                "max_xy_projection_error": float(info["projection_errors"]["xy"].max()),
                "score_queries": len(bank),
                "speed": speed,
                "gains": gains.tolist(),
            }
            arrays.append(
                dict(bank=bank, gains=gains, component_gains=components, info=info, robust=robust)
            )
            rows.append((outputs, diag))
        self.last_candidates = arrays
        return rows
