import torch

FIELDS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
)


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
