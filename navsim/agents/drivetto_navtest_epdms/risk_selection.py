"""Stateless, frozen dual-scorer candidate risk selection; no evaluation input."""

import numpy as np

from .tto.search.trajectory import mix, repeat

SAFETY = [0, 1, 3, 5]  # learned NC, DAC, TTC, DDC probabilities


def _paired(model, encoded, bank, context):
    gains, changes, absolute = [], [], []
    for start in range(0, len(bank), 8):
        part = bank[start : start + 8]
        proposals = np.repeat(context[None], len(part), axis=0)
        proposals[:, 0] = bank[0]
        proposals[:, 1] = part
        scores, components = model.score(proposals, repeat(encoded, len(part)))
        scores = scores.cpu().numpy().astype(np.float64)
        components = components.cpu().numpy().astype(np.float64)
        gains.extend(scores[:, 1] - scores[:, 0])
        changes.extend(components[:, 1] - components[:, 0])
        absolute.extend(components[:, [0, 1]])
    gain = np.asarray(gains)
    change = np.asarray(changes)
    absolute = np.asarray(absolute)
    gain[0] = 0.0
    change[0] = 0.0
    return gain, change, absolute


def choose(drivor, te, cf, ce, tn, cn, center, initial, endpoint, original, dr_native):
    # Bank construction is fixed before inspecting any predicted or true score.
    bank, labels = [center.copy()], ["center"]
    for name, draft in [
        ("initial", initial),
        ("endpoint", endpoint),
        ("cf_native", original),
        ("nav2_native", dr_native),
    ]:
        for alpha, candidate in zip(
            [0.25, 0.5, 0.75, 1.0], mix(center, draft, [0.25, 0.5, 0.75, 1.0])
        ):
            if all(np.max(np.abs(candidate - previous)) > 1e-6 for previous in bank):
                bank.append(candidate)
                labels.append(name + ":" + str(alpha))
    # Small endpoint-preserving temporal perturbations use only the prediction.
    t = np.arange(1, 9, dtype=np.float64) * 0.5
    points = np.concatenate([np.zeros((1, 3)), center.astype(np.float64)])
    points[:, 2] = np.unwrap(points[:, 2])
    for factor in [-0.02, 0.02]:
        target = t + factor * t * (4.0 - t) / 4.0
        candidate = np.stack(
            [np.interp(target, np.r_[0.0, t], points[:, k]) for k in range(3)], axis=-1
        )
        candidate[:, 2] = np.arctan2(np.sin(candidate[:, 2]), np.cos(candidate[:, 2]))
        candidate = candidate.astype(np.float32)
        candidate[-1] = center[-1]
        if all(np.max(np.abs(candidate - previous)) > 1e-6 for previous in bank):
            bank.append(candidate)
            labels.append("timing:" + str(factor))
    bank = np.asarray(bank, np.float32)
    shared = np.concatenate([cn[::2], tn[::2]])
    assert shared.shape == (64, 8, 3)
    views = [
        _paired(drivor, te, bank, tn),
        _paired(drivor, te, bank, shared),
        _paired(cf, ce, bank, cn),
        _paired(cf, ce, bank, shared),
    ]
    gains = np.stack([v[0] for v in views])
    changes = np.stack([v[1] for v in views])
    absolute = np.stack([v[2] for v in views])
    assert np.isfinite(gains).all() and np.isfinite(changes).all()
    probability = np.clip(absolute[..., SAFETY], 1e-8, 1.0)
    risk_gain = np.log(probability[:, :, 1]).sum(-1) - np.log(probability[:, :, 0]).sum(-1)
    risk_gain[:, 0] = 0.0
    worst_risk_gain = risk_gain.min(0)
    min_gain = gains.min(0)
    safety_drop = changes[..., SAFETY].min(axis=(0, 2))
    progress_drop = changes[..., 2].min(0)
    initial_risk_floor = float(probability[:, 0, 0].min())
    shift = np.linalg.norm(bank[..., :2] - center[None, :, :2], axis=-1).max(1)
    yaw = bank[..., 2] - center[None, :, 2]
    yaw = np.abs(np.arctan2(np.sin(yaw), np.cos(yaw))).max(1)
    selections, diagnostics = {}, {}
    for name, max_shift, max_yaw in [
        ("risk_local", 0.8, 0.06),
        ("risk_wide", 2.0, 0.12),
        ("strict_consensus", 0.8, 0.06),
    ]:
        allowed = (shift <= max_shift) & (yaw <= max_yaw) & (safety_drop >= -1e-4)
        if name == "strict_consensus":
            allowed &= (min_gain >= 0.001) & (progress_drop >= -0.02)
            objective = min_gain.copy()
        else:
            # Fixed confidence trigger and robust safety improvement, not a GT risk label.
            allowed &= (
                (initial_risk_floor < 0.98) & (worst_risk_gain >= 0.002) & (progress_drop >= -0.02)
            )
            objective = worst_risk_gain.copy()
        objective[~allowed] = -np.inf
        objective[0] = 0.0
        index = int(objective.argmax())
        selections[name] = bank[index].copy()
        diagnostics[name] = dict(
            index=index,
            label=labels[index],
            accepted=index != 0,
            max_shift_m=float(shift[index]),
            max_yaw_rad=float(yaw[index]),
            four_score_gains=gains[:, index].tolist(),
            four_risk_gains=risk_gain[:, index].tolist(),
            min_safety_change=float(safety_drop[index]),
            min_progress_change=float(progress_drop[index]),
        )
    return selections, dict(
        candidates=len(bank),
        initial_risk_floor=initial_risk_floor,
        policies=diagnostics,
        stateless=True,
    )
