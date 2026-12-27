"""NAVSIM agent for the deployed frozen-model DriveTTO pipeline."""

import gzip
import pickle
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from navsim.agents.drivetto_navtest_epdms.interfaces.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory
from navsim.agents.drivetto.endpoint import DriveTTOEndpointOptimizer
from navsim.agents.drivetto.chainflow.builders.feature_builder import ChainFlowVLAFeatureBuilder
from navsim.agents.drivetto.chainflow.chainflow_vla_model import ChainFlowVLAModel
from navsim.agents.drivetto_navtest_epdms.tto.scoring.frozen import FrozenChainFlowScorer
from navsim.agents.drivetto_navtest_epdms.tto.scoring.frozen import FrozenDrivoR
from navsim.agents.drivetto_navtest_epdms.tto.scoring.frozen import forward_capture
from navsim.agents.drivetto_navtest_epdms.tto.search.refine import (
    initial_refinement,
    candidate_pool,
    control_search,
    temporal_fusion,
)


class _FrozenChainFlow(torch.nn.Module):
    """Keep checkpoint module names and Endpoint hook targets unchanged."""

    def __init__(self, config, checkpoint):
        super().__init__()
        self._chainflow_vla_model = ChainFlowVLAModel(config)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        prefix = "agent._chainflow_vla_model."
        state = {
            key[len(prefix) :]: value
            for key, value in payload["state_dict"].items()
            if key.startswith(prefix)
        }
        self._chainflow_vla_model.load_state_dict(state, strict=True)
        self.eval().requires_grad_(False)

    def forward(self, features):
        return self._chainflow_vla_model(features)


class DriveTTONavtestEPDMSAgent(AbstractAgent):
    """Endpoint baseline → bounded geometry → observed-state ego tracking-consistent choice.

    Model weights stay frozen. Inference consumes current/history sensors and
    cached VLM features; no metric cache, future labels, or saved trajectories.
    """

    def __init__(
        self,
        chainflow_checkpoint,
        drivor_checkpoint,
        backbone_checkpoint,
        vlm_cache_path,
        endpoint,
        search,
        repair,
        policy="tracking_consensus",
        active_policies=None,
        seed=0,
        device="cuda:0",
    ):
        super().__init__(requires_scene=False)
        self.device = device
        self.seed = int(seed)
        self.chainflow_checkpoint = str(chainflow_checkpoint)
        self.drivor_checkpoint = str(drivor_checkpoint)
        self.backbone_checkpoint = str(backbone_checkpoint)
        self.endpoint_config = endpoint
        self.search_config = search
        self.repair_config = repair
        self.policy = policy
        self.active_policies = list(
            active_policies
            or ["nav2_center", "tracking_consensus", "tracking_neutral", "tracking_compensate"]
        )
        config_root = Path(__file__).resolve().parent / "configs"
        self.cf_config = OmegaConf.load(config_root / "chainflow.yaml")
        self.dr_config = OmegaConf.load(config_root / "drivor.yaml")
        # All sixteen official settings are explicit and checked before load.
        mandatory = dict(
            proposal_num=64,
            refiner_ls_values=0.0,
            one_token_per_traj=True,
            refiner_num_heads=1,
            tf_d_model=256,
            tf_d_ffn=1024,
            area_pred=False,
            agent_pred=False,
            ref_num=4,
            noc=10,
            dac=13,
            ddc=6,
            ttc=14,
            ep=15,
            comfort=2,
        )
        for key, value in mandatory.items():
            self.dr_config[key] = value
        self.dr_config.image_backbone.focus_front_cam = False
        self.effective_drivor_parameters = {**mandatory, "image_backbone.focus_front_cam": False}
        assert len(self.effective_drivor_parameters) == 16
        for config in [self.cf_config, self.dr_config]:
            config.image_backbone.model_weights = self.backbone_checkpoint
            if "lidar_backbone" in config:
                config.lidar_backbone.model_weights = self.backbone_checkpoint
        self.cf_config.vlm_feature_cache_path = str(vlm_cache_path)
        self.feature_builder = ChainFlowVLAFeatureBuilder(self.cf_config)
        self._initialized = False

    def name(self):
        return "DriveTTO-Navtest-EPDMS"

    def get_sensor_config(self):
        names = [
            "cam_f0",
            "cam_l0",
            "cam_l1",
            "cam_l2",
            "cam_r0",
            "cam_r1",
            "cam_r2",
            "cam_b0",
            "lidar_pc",
        ]
        return SensorConfig(
            **{
                name: sorted(set(self.cf_config[name]) | set(self.dr_config[name]))
                for name in names
            }
        )

    def get_feature_builders(self):
        return [self.feature_builder]

    def get_target_builders(self):
        return []

    def initialize(self):
        if self._initialized:
            return
        for checkpoint in [
            self.chainflow_checkpoint,
            self.drivor_checkpoint,
            self.backbone_checkpoint,
        ]:
            if not Path(checkpoint).is_file():
                raise FileNotFoundError(checkpoint)
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        self.chainflow = _FrozenChainFlow(self.cf_config, self.chainflow_checkpoint).to(self.device)
        self.cf_scorer = FrozenChainFlowScorer(self.chainflow, self.device)
        self.endpoint = DriveTTOEndpointOptimizer.from_mapping(self.endpoint_config)
        self.drivor = FrozenDrivoR(self.dr_config, self.drivor_checkpoint, self.device)
        self.eval().requires_grad_(False)
        self._initialized = True

    def _features(self, agent_input):
        features = self.feature_builder.compute_features(agent_input)
        config = self.cf_config
        cache = (
            Path(config.vlm_feature_cache_path)
            / agent_input.log_name
            / agent_input.token
            / (config.vlm_feature_cache_name + ".gz")
        )
        with gzip.open(cache, "rb") as handle:
            hidden = pickle.load(handle)[config.vlm_hidden_key]
        hidden = torch.as_tensor(hidden).detach().float()
        features["vlm_hidden_state"] = hidden.unsqueeze(0) if hidden.ndim == 1 else hidden
        features = {key: value.unsqueeze(0).to(self.device) for key, value in features.items()}
        features["scenario_token"] = [agent_input.token]
        return features

    @torch.inference_mode()
    def compute_variants(self, agent_input: AgentInput):
        if not self._initialized:
            raise RuntimeError("Call initialize() first")
        if not agent_input.token or not agent_input.log_name:
            raise ValueError("Current observation metadata required")
        previous_tf32 = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = True
            fallback, original, cn, ce, error = forward_capture(
                self.chainflow, self.endpoint, self._features(agent_input), [agent_input.token]
            )
            torch.backends.cudnn.allow_tf32 = False
            te = self.drivor.encode(self.drivor.features(agent_input))
            tn = self.drivor.native(te)[0].cpu().numpy()
            history = np.stack(
                [
                    np.concatenate(
                        [ego.ego_pose, ego.ego_velocity, ego.ego_acceleration, ego.driving_command]
                    )
                    for ego in agent_input.ego_statuses
                    if ego is not None
                ]
            ).astype(np.float32)
            initial, center = initial_refinement(
                self.drivor, te, fallback, tn, agent_input.token, self.search_config
            )
            dr_scores = self.drivor.score(tn, te)[0][0].cpu().numpy()
            dr_native = tn[int(dr_scores.argmax())].copy()
            from .tracking_selection import choose

            selected, risk_diag = choose(
                self.drivor,
                te,
                self.cf_scorer,
                ce,
                tn,
                cn,
                center,
                initial,
                fallback,
                original,
                dr_native,
                history,
            )
            result = dict(nav2_center=center, **selected)
            for name, poses in result.items():
                if poses.shape != (8, 3) or not np.isfinite(poses).all():
                    raise ValueError("Invalid trajectory: " + name)
            return {k: result[k] for k in self.active_policies}, dict(
                native_score_parity_error=error,
                effective_drivor_parameters=self.effective_drivor_parameters,
                strict_state_dict_load=True,
                tracking_selection=risk_diag,
                cross_token_state=False,
            )
        finally:
            torch.backends.cudnn.allow_tf32 = previous_tf32

    @torch.inference_mode()
    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        variants, _ = self.compute_variants(agent_input)
        return Trajectory(poses=variants[self.policy])
