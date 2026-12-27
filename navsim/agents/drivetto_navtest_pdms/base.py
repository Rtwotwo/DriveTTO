"""NAVSIM agent for the deployed frozen-model DriveTTO pipeline."""

import gzip
import pickle
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory
from navsim.agents.drivetto.endpoint import DriveTTOEndpointOptimizer
from navsim.agents.drivetto.chainflow.builders.feature_builder import ChainFlowVLAFeatureBuilder
from navsim.agents.drivetto.chainflow.chainflow_vla_model import ChainFlowVLAModel
from .scorers import FrozenChainFlowScorer, FrozenDrivoR, forward_capture
from .search import refine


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


class DriveTTOAgent(AbstractAgent):
    """Endpoint baseline → bounded search → parallel searches → temporal fusion.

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
        config_root = Path(__file__).parent / "configs"
        self.cf_config = OmegaConf.load(config_root / "chainflow.yaml")
        self.dr_config = OmegaConf.load(config_root / "drivor.yaml")
        for config in [self.cf_config, self.dr_config]:
            config.image_backbone.model_weights = self.backbone_checkpoint
            if "lidar_backbone" in config:
                config.lidar_backbone.model_weights = self.backbone_checkpoint
        self.cf_config.vlm_feature_cache_path = str(vlm_cache_path)
        self.feature_builder = ChainFlowVLAFeatureBuilder(self.cf_config)
        self._initialized = False

    def name(self):
        return "DriveTTO-Navtest-PDMS"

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
    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        if not self._initialized:
            raise RuntimeError("Call initialize() before compute_trajectory()")
        if not agent_input.token or not agent_input.log_name:
            raise ValueError(
                "AgentInput needs current-frame token and log_name for deterministic search and VLM cache"
            )
        previous_tf32 = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = True
            fallback, _, cn, ce, _ = forward_capture(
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
            poses = refine(
                self.drivor,
                te,
                self.cf_scorer,
                ce,
                fallback,
                tn,
                cn,
                history,
                agent_input.token,
                self.search_config,
            )
        finally:
            torch.backends.cudnn.allow_tf32 = previous_tf32
        if poses.shape != (8, 3) or not np.isfinite(poses).all():
            raise ValueError("Invalid DriveTTO trajectory")
        return Trajectory(poses=poses)
