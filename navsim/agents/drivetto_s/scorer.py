"""Frozen DrivoR adapter for externally initialized camera-only modules."""

from types import SimpleNamespace
import torch

FIELDS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
)


# The NAV1 and NAV2 checkpoints use distinct learned-score weights.
WEIGHTS = {
    "navtest": SimpleNamespace(noc=1.0, dac=1.0, ddc=0.0, ttc=5.0, ep=5.0, comfort=2.0),
    "navhard": SimpleNamespace(noc=10, dac=13, ddc=6, ttc=14, ep=15, comfort=2),
}


class FrozenDrivoR:
    """Wrap the supplied DrivoR model and its feature builder, already on device."""

    def __init__(self, *, split, model, builder):
        if split not in WEIGHTS:
            raise ValueError("Select navtest (NAV1) or navhard (NAV2)")
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze the DrivoR model and switch to eval mode first")
        self.model = model
        self.builder = builder
        self.split = split
        self.config = WEIGHTS[split]
        self.device = next(model.parameters()).device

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
