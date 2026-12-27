"""DriveTTO-S. One target proposal bank and one frozen DrivoR scorer per scene."""

import hashlib
import numpy as np
import torch

from .config import ENDPOINT, SEARCH
from .endpoint import optimize_goal_particle_surface
from .memo import SceneScorer
from .native import PLANNERS, native_pool
from .search import refine
from .trajectory import paired_metrics


def _endpoint_search(anchor, native, encoded, head, token, history, device):
    def gains(bank):
        result = [paired_metrics(head, encoded, bank, native)]
        return np.minimum.reduce([r[0] for r in result]), result

    original_gain, _ = gains(np.concatenate((anchor[None], native)))

    def score_fn(complete, valid):
        shape = complete.shape[:-2]
        bank = np.concatenate((anchor[None], complete.reshape(-1, 8, 3).cpu().numpy()))
        value, _ = gains(bank)
        out = torch.as_tensor(value[1:].reshape(shape), device=complete.device, dtype=torch.float32)
        return torch.where(valid, out, torch.full_like(out, -torch.inf))

    generator = torch.Generator(device=device)
    generator.manual_seed(
        int(hashlib.sha256(("endpoint-portable:" + token).encode()).hexdigest()[:15], 16)
    )
    config = ENDPOINT
    result = optimize_goal_particle_surface(
        torch.as_tensor(native[None], device=device),
        torch.as_tensor(original_gain[None, 1:], device=device),
        torch.as_tensor(anchor[None], device=device),
        score_fn,
        config=config,
        generators=[generator],
        ego_history=torch.as_tensor(history[None], device=device),
    )
    candidates = result.candidates[0].cpu().numpy()
    available = result.available[0].cpu().numpy().astype(bool)
    bank = np.concatenate((anchor[None], candidates))
    objective, parts = gains(bank)
    # Final acceptance uses actual full paths and all selected scorer safety heads.
    allowed = available & (objective[1:] >= config.goal_particle_score_margin)
    for _, components in parts:
        allowed &= (components[1:][:, [0, 1, 3, 5]] >= -config.goal_particle_safety_tolerance).all(
            1
        )
    objective[1:][~allowed] = -np.inf
    objective[0] = 0.0
    index = int(objective.argmax())
    output = bank[index].copy()
    return output, dict(
        accepted=index > 0,
        available=int(available.sum()),
        eligible=int(allowed.sum()),
        selected_index=index,
        selected_predicted_gain=float(objective[index]),
        decoder_called=False,
        generic_geometry_endpoint=True,
    )


@torch.inference_mode()
def optimize(*, token, native, anchor, history, scorer, encoded):
    """Run DriveTTO-S on a single observation. Return [8, 3] poses and diagnostics."""
    if not isinstance(token, str) or not token:
        raise ValueError("A non-empty scene token is required to seed endpoint and branch sampling")
    native, anchor, history = [np.asarray(v, np.float32) for v in (native, anchor, history)]
    if native.shape != (64, 8, 3) or anchor.shape != (8, 3):
        raise ValueError("Expected a [64,8,3] pool and [8,3] native winner")
    if history.ndim != 2 or history.shape[0] < 3 or history.shape[1] < 7:
        raise ValueError(
            "Provide at least three ego history rows with pose, velocity and acceleration"
        )
    if not all(np.isfinite(v).all() for v in (native, anchor, history)):
        raise ValueError("Invalid native proposals, winner or history")
    if not (native == anchor[None]).all((1, 2)).any():
        raise ValueError("The native winner must be present in the native bank")
    if len(encoded) != 2 or any(x.shape[0] != 1 or x.device != encoded[0].device for x in encoded):
        raise ValueError("Use one ego and scene encoding on the same device")
    head = SceneScorer(scorer, True)
    seed, details = _endpoint_search(
        anchor, native, encoded, head, token, history, encoded[0].device
    )
    # The two roles share the same frozen scorer, cache and proposal bank.
    poses = refine(head, encoded, head, encoded, seed, native, native, history, token, SEARCH)
    poses = np.array(poses, np.float32, copy=True)
    if poses.shape != (8, 3) or not np.isfinite(poses).all():
        raise ValueError("Invalid DriveTTO-S result")
    return poses, dict(endpoint=details, scorer_calls=head.calls, scored_slots=head.slots)


def move_batch(value, device):
    import torch

    if torch.is_tensor(value):
        return value.unsqueeze(0).to(device)
    if isinstance(value, dict):
        return {key: move_batch(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_batch(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_batch(item, device) for item in value)
    return value


@torch.inference_mode()
def plan(*, token, planner_name, planner, planner_input, scorer, scorer_input):
    """Run one synchronized pair of NAVSIM inputs, with sensors chosen by each model."""
    if planner_name not in PLANNERS:
        raise ValueError(f"Unknown native planner {planner_name!r}")
    for data in (planner_input, scorer_input):
        if getattr(data, "token", token) not in (None, token):
            raise ValueError("The native and scorer inputs must refer to the same token")
    history = np.stack(
        [
            np.concatenate((e.ego_pose, e.ego_velocity, e.ego_acceleration, e.driving_command))
            for e in planner_input.ego_statuses
            if e is not None
        ]
    ).astype(np.float32)
    if planner_name == "DrivoR":
        if planner is not None:
            raise ValueError("DrivoR decodes its own proposals. Pass planner=None")
        encoded = scorer.encode(scorer.features(scorer_input))
        native = scorer.native(encoded)[0].cpu().numpy().astype(np.float32, copy=True)
        values = scorer.score(native, encoded)[0][0].cpu().numpy()
        anchor = native[int(values.argmax())].copy()
    else:
        if (
            planner is None
            or getattr(planner, "training", False)
            or any(p.requires_grad for p in planner.parameters())
        ):
            raise ValueError("Provide a frozen evaluation-mode native planner")
        features = {}
        for builder in planner.get_feature_builders():
            features.update(builder.compute_features(planner_input))
        prediction = planner.forward(move_batch(features, next(planner.parameters()).device))
        native, anchor, *_ = native_pool(planner_name, prediction, planner)
        encoded = scorer.encode(scorer.features(scorer_input))
    result, info = optimize(
        token=token, native=native, anchor=anchor, history=history, scorer=scorer, encoded=encoded
    )
    return anchor, result, info
