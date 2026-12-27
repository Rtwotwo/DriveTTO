"""Frozen inference adapters; no optimizer or training data."""

import torch

FIELDS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
)


class FrozenDrivoR:
    def __init__(self, config, checkpoint, device="cuda:0"):
        self.config = config
        from navsim.agents.drivetto_navtest_epdms.models.drivor.drivor_model import DrivoRModel
        from navsim.agents.drivetto_navtest_epdms.models.drivor.drivor_features import (
            DrivoRFeatureBuilder,
        )

        self.model = DrivoRModel(self.config)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload)
        clean = {}
        for key, value in state.items():
            for prefix in ("module.", "agent._drivor_model.", "_drivor_model."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
            clean[key] = value
        self.model.load_state_dict(clean, strict=True)
        self.model.requires_grad_(False).eval().to(device)
        self.builder = DrivoRFeatureBuilder(self.config)
        self.device = device

    def features(self, agent_input):
        return {
            k: v.unsqueeze(0).to(self.device)
            for k, v in self.builder.compute_features(agent_input).items()
        }

    def encode(self, features):
        m = self.model
        status = (
            features["ego_status"].flatten(-2)
            if m._config.full_history_status
            else features["ego_status"][:, -1]
        )
        ego = m.hist_encoding(status)[:, None]
        if m.num_lidar or not m.num_cams:
            raise ValueError("This pinned reconstruction is camera-only")
        scene = m.image_backbone(features["image"], m.scene_embeds.repeat(len(status), 1, 1, 1))
        return (ego, scene)

    def native(self, encoded):
        m = self.model
        ego, scene = encoded
        tokens = m.trajectory_decoder(ego + m.init_feature.weight[None], scene)[-1]
        return m.traj_head[-1](tokens).reshape(len(ego), -1, m.poses_num, m.state_size)

    def score(self, proposals, encoded):
        m = self.model
        ego, scene = encoded
        p = torch.as_tensor(proposals, device=self.device, dtype=torch.float32)
        if p.ndim == 3:
            p = p[None]
        b, n, _, _ = p.shape
        emb = m.pos_embed(p.reshape(b, n, -1))
        features = m.scorer_attention(emb, scene) + ego
        logits = m.scorer(p, features)[0]
        c = self.config
        score = (
            c.noc * logits[FIELDS[0]].sigmoid().log()
            + c.dac * logits[FIELDS[1]].sigmoid().log()
            + c.ddc * logits[FIELDS[5]].sigmoid().log()
            + (
                c.ttc * logits[FIELDS[3]].sigmoid()
                + c.ep * logits[FIELDS[2]].sigmoid()
                + c.comfort * logits[FIELDS[4]].sigmoid()
            ).log()
        )
        components = torch.stack([logits[k].sigmoid() for k in FIELDS], dim=-1)
        if not torch.isfinite(score).all():
            raise ValueError("Nonfinite learned score")
        return (score, components)


class FrozenChainFlowScorer:
    def __init__(self, agent, device="cuda:0"):
        self.model = agent._chainflow_vla_model
        self.decoder = self.model.score_decoder
        self.device = device
        assert not self.decoder.scorer_use_serial_vlm_context
        assert not self.model.training
        assert all((not p.requires_grad for p in self.model.parameters()))

    def encode(self, features):
        result = self.model.scene_encoder(features)
        return (result["ego_token"], result["scene_features"])

    def score(self, proposals, encoded):
        p = torch.as_tensor(proposals, device=self.device, dtype=torch.float32)
        if p.ndim == 3:
            p = p[None]
        ego, scene = encoded
        out = self.decoder(proposals=p, scene_features=scene, ego_token=ego)
        score = out["pdm_score"]
        components = torch.stack([out["pred_logit"][k].sigmoid() for k in FIELDS], dim=-1)
        assert torch.isfinite(score).all()
        return (score, components)


def forward_capture(agent, optimizer, features, tokens):
    """Capture the exact encoder tensors used by the original forward call."""
    model = agent._chainflow_vla_model
    captured = []
    original = model.scene_encoder

    def encode_once(inputs):
        value = original(inputs)
        captured.append((value["ego_token"], value["scene_features"]))
        return value

    model.scene_encoder = encode_once
    try:
        with optimizer.capture_scorer(agent):
            pred = agent.forward(features)
    finally:
        model.scene_encoder = original
    assert len(captured) == 1
    scorer = FrozenChainFlowScorer(agent)
    score, _ = scorer.score(pred["proposals"], captured[0])
    error = float((score - pred["pdm_score"]).abs().max())
    assert error < 2e-05, error
    original_trajectory = pred["trajectory"][0].cpu().numpy().copy()
    native = pred["proposals"][0].cpu().numpy().copy()
    fallback = (
        optimizer.refine_predictions(pred, features, sample_ids=tokens)["trajectory"][0]
        .cpu()
        .numpy()
        .copy()
    )
    return (fallback, original_trajectory, native, captured[0], error)
