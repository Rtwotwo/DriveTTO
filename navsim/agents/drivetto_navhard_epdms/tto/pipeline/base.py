"""Independent two-model TTO ablations with an immutable NAV2 incumbent."""

import numpy as np
import torch
from pathlib import Path
from omegaconf import OmegaConf
from navsim.agents.drivetto_navhard_epdms.interfaces.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.agents.drivetto_navhard_epdms.tto.anchor.agent import DriveTTOAnchorAgent
from navsim.agents.drivetto_navhard_epdms.models.chainflow_provider import ChainFlowProvider
from navsim.agents.drivetto_navhard_epdms.tto.selection.cross_model import compare_and_select


class DriveTTOSharedAgent(AbstractAgent):
    def __init__(self, anchor, auxiliary, guard, device="cuda:0", variant="dual_context"):
        super().__init__(requires_scene=False)
        self.device, self.variant, self.guard = device, variant, dict(guard)
        self.anchor_config, self.auxiliary_config = dict(anchor), dict(auxiliary)
        self.anchor_config["device"] = device
        self.anchor = DriveTTOAnchorAgent(**self.anchor_config)
        self.provider = None

    def name(self):
        return "DriveTTO-CrossModel"

    def get_sensor_config(self):
        names = (
            "cam_f0",
            "cam_l0",
            "cam_l1",
            "cam_l2",
            "cam_r0",
            "cam_r1",
            "cam_r2",
            "cam_b0",
            "lidar_pc",
        )
        cf = OmegaConf.load(Path(__file__).resolve().parents[2] / "configs/chainflow.yaml")
        return SensorConfig(**{k: sorted(set(cf[k]) | set(self.anchor.config[k])) for k in names})

    def initialize(self):
        if self.provider is None:
            self.anchor.initialize()
            self.provider = ChainFlowProvider(self.auxiliary_config, self.device)
            self.eval().requires_grad_(False)

    @torch.inference_mode()
    def compute_batch(self, inputs, incumbents=None):
        if self.provider is None:
            raise RuntimeError("Initialize first")
        if incumbents is None:
            incumbents = [row[0]["raw_partial"] for row in self.anchor.compute_batch(inputs)]
        assert len(incumbents) == len(inputs)
        engine = self.anchor.engine
        values = [engine.builder.compute_features(ai) for ai in inputs]
        features = {k: torch.stack([v[k] for v in values]).to(self.device) for k in values[0]}
        ego, scene = engine.encode(features)
        native = engine.native((ego, scene)).cpu().numpy()
        rows, saved = [], []
        for j, ai in enumerate(inputs):
            endpoint, original, cn, ce, parity_error = self.provider.compute(ai)
            outputs, diagnostics, arrays = compare_and_select(
                engine,
                (ego[j : j + 1], scene[j : j + 1]),
                native[j],
                self.provider.scorer,
                ce,
                cn,
                original,
                endpoint,
                np.asarray(incumbents[j], np.float32),
                self.guard,
            )
            diagnostics["chainflow_forward_score_max_error"] = parity_error
            rows.append((outputs, diagnostics))
            saved.append(arrays)
        self.last_candidates = saved
        return rows

    def compute_trajectory(self, agent_input):
        return Trajectory(self.compute_batch([agent_input])[0][0][self.variant])

    def get_feature_builders(self):
        return self.anchor.get_feature_builders()

    def get_target_builders(self):
        return []
