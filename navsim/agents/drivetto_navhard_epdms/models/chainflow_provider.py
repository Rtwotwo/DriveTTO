"""DriveTTO online ChainFlow adapter for Navhard."""

from pathlib import Path
import hashlib
import numpy as np
import torch
from omegaconf import OmegaConf
from navsim.agents.drivetto.endpoint import DriveTTOEndpointOptimizer
from navsim.agents.drivetto.chainflow.builders.feature_builder import ChainFlowVLAFeatureBuilder
from navsim.agents.drivetto.chainflow.chainflow_vla_model import ChainFlowVLAModel
from navsim.agents.drivetto_navhard_epdms.tto.scoring.chainflow import FrozenChainFlowScorer
from navsim.agents.drivetto_navhard_epdms.tto.scoring.chainflow import forward_capture


class FrozenChainFlow(torch.nn.Module):
    def __init__(self, config, checkpoint):
        super().__init__()
        self._chainflow_vla_model = ChainFlowVLAModel(config)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        prefix = "agent._chainflow_vla_model."
        state = {
            k[len(prefix) :]: v for k, v in payload["state_dict"].items() if k.startswith(prefix)
        }
        self._chainflow_vla_model.load_state_dict(state, strict=True)
        self.eval().requires_grad_(False)

    def forward(self, features):
        return self._chainflow_vla_model(features)


class ChainFlowProvider:
    def __init__(self, config, device, online=True):
        self.device, self.config = device, config
        self.cf_config = OmegaConf.load(
            Path(__file__).resolve().parents[1] / "configs/chainflow.yaml"
        )
        self.cf_config.image_backbone.model_weights = config["backbone_checkpoint"]
        self.cf_config.vlm_feature_cache_path = ""
        self.builder = ChainFlowVLAFeatureBuilder(self.cf_config)
        index = torch.device(device).index or 0
        with torch.random.fork_rng(devices=[index]):
            torch.manual_seed(0)
            self.model = FrozenChainFlow(self.cf_config, config["chainflow_checkpoint"]).to(device)
            self.scorer = FrozenChainFlowScorer(self.model, device)
            self.endpoint = DriveTTOEndpointOptimizer.from_mapping(config["endpoint"])
            from navsim.agents.drivetto_navhard_epdms.models.vlm.online_vlm_encoder import (
                OnlineVLMEncoder,
            )

            self.vlm = OnlineVLMEncoder(config["vlm_checkpoint"], device=device) if online else None
        assert not any(p.requires_grad for p in self.model.parameters())

    def encode_observation(self, agent_input):
        features = self.builder.compute_features(agent_input)
        features = {k: v.unsqueeze(0).to(self.device) for k, v in features.items()}
        return self.scorer.encode(features)

    def compute(self, agent_input):
        assert self.vlm is not None

        from navsim.agents.drivetto_navhard_epdms.models.vlm.online_vlm_encoder import (
            build_vlm_pixel_values,
        )

        index = torch.device(self.device).index or 0
        seed = int(
            hashlib.sha256(("cf-nav2-tto:" + agent_input.token).encode()).hexdigest()[:8], 16
        )
        with torch.random.fork_rng(devices=[index]):
            torch.manual_seed(seed)
            features = self.builder.compute_features(agent_input)
            pixels = build_vlm_pixel_values(agent_input.cameras[-1].cam_f0.image)
            history = torch.tensor(
                np.stack([e.ego_pose for e in agent_input.ego_statuses]), dtype=torch.float32
            )
            command = torch.tensor(
                agent_input.ego_statuses[-1].driving_command, dtype=torch.float32
            )
            features["vlm_hidden_state"] = self.vlm.encode(pixels, history, command)
            features = {k: v.unsqueeze(0).to(self.device) for k, v in features.items()}
            features["scenario_token"] = [agent_input.token]
            return forward_capture(self.model, self.endpoint, features, [agent_input.token])
