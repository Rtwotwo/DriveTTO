"""DriveTTO Navhard anchor with shooting adapted from ToAD."""

from pathlib import Path
import random
import numpy as np
import torch
import time
from omegaconf import OmegaConf
from navsim.agents.drivetto_navhard_epdms.interfaces.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.agents.drivetto_navhard_epdms.tto.anchor.scorer import FrozenDrivoR
from navsim.agents.drivetto_navhard_epdms.tto.anchor.endpoint import endpoint_refine
from navsim.agents.drivetto_navhard_epdms.tto.anchor.control_search import cem_with_controls
from navsim.agents.drivetto_navhard_epdms.tto.anchor.selection import select_refinements
from navsim.agents.drivetto_navhard_epdms.tto.anchor.extra_selection import rescue_rejected
from navsim.agents.drivetto_navhard_epdms.tto.anchor.extra_selection import score_individual


class DriveTTOAnchorAgent(AbstractAgent):
    def __init__(
        self,
        checkpoint,
        backbone_checkpoint,
        device="cuda:0",
        seed=2,
        variant="raw_partial",
        cem=None,
        endpoint=None,
    ):
        super().__init__(requires_scene=False)
        self.checkpoint, self.backbone_checkpoint = str(checkpoint), str(backbone_checkpoint)
        self.device, self.seed, self.variant = device, int(seed), variant
        self.config = OmegaConf.load(
            Path(__file__).resolve().parents[2] / "configs/drivor/drivor.yaml"
        )
        self.config.image_backbone.model_weights = self.backbone_checkpoint
        self.config.lidar_backbone.model_weights = self.backbone_checkpoint
        if cem:
            for name, value in cem.items():
                self.config[name] = value
        self.engine = None
        self.endpoint = OmegaConf.to_container(
            OmegaConf.create(endpoint)
            if endpoint is not None
            else OmegaConf.load(
                Path(__file__).resolve().parents[2] / "configs/drivor/endpoint.yaml"
            ),
            resolve=True,
        )

    def name(self):
        return "DriveTTO-Anchor"

    def get_sensor_config(self):
        return SensorConfig(
            **{
                k: list(self.config[k])
                for k in (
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
            }
        )

    def initialize(self):
        if self.engine is not None:
            return
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        self.engine = FrozenDrivoR(self.config, self.checkpoint, self.device)
        self.eval().requires_grad_(False)
        assert not any(p.requires_grad for p in self.engine.model.parameters())

    @torch.inference_mode()
    def compute_batch(self, agent_inputs):
        if self.engine is None:
            raise RuntimeError("Initialize the agent first")
        per_scene = [self.engine.builder.compute_features(ai) for ai in agent_inputs]
        features = {k: torch.stack([f[k] for f in per_scene]).to(self.device) for k in per_scene[0]}
        model = self.engine.model
        captured = {}

        def capture_ego(module, args, output):
            captured["ego"] = output[:, None]

        def capture_scene(module, args, output):
            captured["scene"] = output

        hooks = [
            model.hist_encoding.register_forward_hook(capture_ego),
            model.image_backbone.register_forward_hook(capture_scene),
        ]
        original_cem = model.cem_refine

        def record_cem(*args, **kwargs):
            trajectory, score, controls = cem_with_controls(model, *args, **kwargs)
            captured["official_controls"] = controls
            return trajectory, score

        model.cem_refine = record_cem
        cuda_rng = torch.cuda.get_rng_state(self.device)
        try:
            output = model(features)
        finally:
            model.cem_refine = original_cem
            for hook in hooks:
                hook.remove()
        rows = torch.arange(len(agent_inputs), device=self.device)
        indices = output["pdm_score"].argmax(dim=1)
        native = output["proposals"][rows, indices]
        native_controls = model._proposals_to_controls(
            native[:, None], features["ego_status"][:, -1, 3], self.endpoint["dt"]
        )[:, 0]
        official = output["trajectory"]
        official_controls = torch.where(
            output["use_cem"][:, None, None], captured["official_controls"], native_controls
        )
        native_score = output["argmax_full_score"]
        official_score = torch.where(output["use_cem"], output["cem_score"], native_score)
        variants = {"native": native, "official": official}
        gains = {"official": output["cem_score"] - native_score}
        accepted = {"official": output["use_cem"]}
        branch_details, timing = {}, {}

        def run_branch(singleton):
            settings = dict(self.endpoint, singleton_search=singleton)
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            with torch.random.fork_rng(devices=[torch.device(self.device).index]):
                torch.cuda.set_rng_state(cuda_rng, self.device)
                raw, score, details = endpoint_refine(
                    model,
                    output["proposals"],
                    captured["scene"],
                    captured["ego"],
                    features["ego_status"],
                    official,
                    official_controls,
                    settings,
                )
            raw_controls = details.pop("final_controls")
            accept = score > official_score
            endpoint = torch.where(accept[:, None, None], raw, official)
            controls = torch.where(accept[:, None, None], raw_controls, official_controls)
            torch.cuda.synchronize(self.device)
            search_seconds = time.perf_counter() - started
            refinements, selection = select_refinements(
                model,
                output["proposals"],
                captured["scene"],
                captured["ego"],
                features["ego_status"],
                official,
                endpoint,
                official_controls,
                controls,
                output["use_cem"],
                accept,
                settings,
            )
            baseline = refinements["individual_amplitude"]
            rescued, rescue = rescue_rejected(
                model,
                baseline,
                official,
                official_controls,
                raw_controls,
                output["use_cem"],
                accept,
                captured["scene"],
                captured["ego"],
                features["ego_status"],
                settings["dt"],
            )
            torch.cuda.synchronize(self.device)
            total_seconds = time.perf_counter() - started
            return (
                endpoint,
                baseline,
                rescued,
                accept,
                score,
                {
                    "endpoint": details,
                    "selection": selection,
                    "rescue": rescue,
                },
                {"search_seconds": search_seconds, "branch_seconds": total_seconds},
            )

        for singleton, name in [(False, "original"), (True, "singleton")]:
            endpoint, baseline, rescued, accept, score, details, elapsed = run_branch(singleton)
            if singleton:
                variants.update(
                    singleton_endpoint=endpoint,
                    singleton_search=baseline,
                    singleton_raw_partial=rescued,
                )
            else:
                variants.update(
                    drivetto_endpoint=endpoint, baseline_amplitude=baseline, raw_partial=rescued
                )
            gains[name] = score - official_score
            accepted[name] = accept
            branch_details[name], timing[name] = details, elapsed
        if not hasattr(self, "singleton_score_max_difference"):
            probe = output["proposals"][:2, :4]
            batched = score_individual(model, probe, captured["scene"][:2], captured["ego"][:2])
            reference = torch.stack(
                [
                    model._score_trajectories(
                        probe[:, k : k + 1], captured["scene"][:2], captured["ego"][:2]
                    )[:, 0]
                    for k in range(4)
                ],
                1,
            )
            self.singleton_score_max_difference = float((batched - reference).abs().max())
            self.singleton_score_tolerance_ratio = float(
                ((batched - reference).abs() / (2e-5 + 1e-5 * reference.abs())).max()
            )
            assert self.singleton_score_tolerance_ratio <= 1

        def row_value(value, row):
            if isinstance(value, torch.Tensor):
                return value[row].cpu().tolist()
            if isinstance(value, dict):
                return {k: row_value(v, row) for k, v in value.items()}
            if isinstance(value, list):
                return [row_value(v, row) for v in value]
            return value

        results = []
        for row in range(len(agent_inputs)):
            poses = {name: value[row].cpu().numpy().copy() for name, value in variants.items()}
            for value in poses.values():
                if value.shape != (8, 3) or not np.isfinite(value).all():
                    raise ValueError("Invalid trajectory")
            diagnostic = {
                "native_index": int(indices[row]),
                "gains": {name: float(value[row]) for name, value in gains.items()},
                "accepted": {name: bool(value[row]) for name, value in accepted.items()},
                "branches": row_value(branch_details, row),
                "batch_timing": timing,
                "singleton_score_probe_max_difference": self.singleton_score_max_difference,
                "singleton_score_tolerance_ratio": self.singleton_score_tolerance_ratio,
            }
            results.append((poses, diagnostic))
        return results

    def compute_variants(self, agent_input):
        return self.compute_batch([agent_input])[0]

    def compute_trajectory(self, agent_input):
        variants, _ = self.compute_variants(agent_input)
        return Trajectory(variants[self.variant])

    def get_feature_builders(self):
        return [] if self.engine is None else [self.engine.builder]

    def get_target_builders(self):
        return []
