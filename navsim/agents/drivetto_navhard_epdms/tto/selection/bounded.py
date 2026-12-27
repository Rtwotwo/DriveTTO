"""Bounded corrections; model predictions only, never simulator labels."""

import numpy as np
import torch
from navsim.agents.drivetto_navhard_epdms.tto.selection.cross_model import select as parent_select
from navsim.agents.drivetto_navhard_epdms.tto.selection.cross_model import compare

VARIANTS = ("baseline", "pose_fixed", "pose_capped", "control_residual", "joint_bounded")


def geometry(bank, incumbent):
    xy = np.linalg.norm(bank[..., :2] - incumbent[..., :2], axis=-1).max(axis=-1)
    angle = bank[..., 2] - incumbent[..., 2]
    yaw = np.abs(np.arctan2(np.sin(angle), np.cos(angle))).max(axis=-1)
    return xy, yaw


def eligibility(saved, guard):
    chosen, proposed, xy, yaw = parent_select(
        saved["bank"], saved["gains"], int(saved["native_count"]), **guard
    )
    index = proposed["dual_context"]
    eligible = (
        chosen["dual_context"] == 0
        and index != 0
        and saved["gains"][index].min() >= guard["margin"]
        and (xy[index] > guard["max_xy"] or yaw[index] > guard["max_yaw"])
    )
    return bool(eligible), index, chosen["dual_context"]


def pose_blend(incumbent, source, alpha):
    if alpha == 0:
        return incumbent.copy()
    out = (incumbent + alpha * (source - incumbent)).astype(np.float32)
    out[:, 2] = np.arctan2(
        (1 - alpha) * np.sin(incumbent[:, 2]) + alpha * np.sin(source[:, 2]),
        (1 - alpha) * np.cos(incumbent[:, 2]) + alpha * np.cos(source[:, 2]),
    )
    return out


def control_blend(model, incumbent, source, alpha, speed, device):
    if alpha == 0:
        return incumbent.copy()
    trajectories = torch.as_tensor(np.stack([incumbent, source])[None], device=device)
    init_speed = torch.as_tensor([speed], dtype=torch.float32, device=device)
    controls = model._proposals_to_controls(trajectories, init_speed, 0.5)
    original = controls[:, :1]
    modified = original + alpha * (controls[:, 1:2] - original)
    base_rollout = model._bicycle_rollout(model._clamp_controls(original), init_speed, 0.5)[0]
    new_rollout = model._bicycle_rollout(model._clamp_controls(modified), init_speed, 0.5)[0]
    delta = (new_rollout - base_rollout)[0, 0].cpu().numpy()
    delta[:, 2] = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
    return (incumbent + delta).astype(np.float32)


def make_partials(model, incumbent, source, speed, device, guard):
    bank, labels = [incumbent.copy()], [{"family": "baseline", "alpha": 0.0}]
    families = {n: [0] for n in VARIANTS}
    attempted = []

    def add(value, family, alpha):
        xy, yaw = geometry(value[None], incumbent)
        valid = bool(xy[0] <= guard["max_xy"] and yaw[0] <= guard["max_yaw"])
        attempted.append(
            dict(
                family=family,
                alpha=float(alpha),
                valid=valid,
                max_xy=float(xy[0]),
                max_yaw=float(yaw[0]),
            )
        )
        if not valid:
            return
        matches = [i for i, b in enumerate(bank) if np.max(np.abs(value - b)) <= 1e-6]
        if matches:
            index = matches[0]
        else:
            index = len(bank)
            bank.append(value)
            labels.append(dict(family=family, alpha=float(alpha)))
        families[family].append(index)
        families["joint_bounded"].append(index)

    assert np.array_equal(pose_blend(incumbent, source, 0), incumbent)
    assert np.array_equal(control_blend(model, incumbent, source, 0, speed, device), incumbent)
    for alpha in (0.25, 0.5, 0.75):
        add(pose_blend(incumbent, source, alpha), "pose_fixed", alpha)
    # Conservatively bisect the first safe interval; all results are rechecked.
    lo, hi = 0.0, 0.75
    for _ in range(24):
        mid = (lo + hi) / 2
        xy, yaw = geometry(pose_blend(incumbent, source, mid)[None], incumbent)
        if xy[0] <= guard["max_xy"] and yaw[0] <= guard["max_yaw"]:
            lo = mid
        else:
            hi = mid
    cap = lo * (1 - 1e-4)
    for fraction in (1 / 3, 2 / 3, 1):
        alpha = cap * fraction
        add(pose_blend(incumbent, source, alpha), "pose_capped", alpha)
    for alpha in (0.25, 0.5, 0.75):
        add(
            control_blend(model, incumbent, source, alpha, speed, device), "control_residual", alpha
        )
    return np.stack(bank), labels, {n: sorted(set(v)) for n, v in families.items()}, attempted


def score_bank(dr, te, tn, cf, ce, cn, bank):
    ts = dr.score(tn, te)[0][0].cpu().numpy()
    cs = cf.score(cn, ce)[0][0].cpu().numpy()
    shared = np.concatenate(
        [tn[np.argsort(-ts, kind="stable")[:32]], cn[np.argsort(-cs, kind="stable")[:32]]]
    )
    columns, components = [], []
    for model, encoded, native in ((dr, te, tn), (cf, ce, cn)):
        values = [compare(model, encoded, bank, context) for context in (native, shared)]
        columns.append(np.stack([v[0] for v in values], axis=1))
        components.append(np.stack([v[1] for v in values], axis=1))
    return np.stack(columns, axis=1), np.stack(components, axis=1)


def choose(bank, gains, families, guard):
    xy, yaw = geometry(bank, bank[0])
    objective = gains.reshape(len(bank), 4).min(axis=1)
    valid = (objective >= guard["margin"]) & (xy <= guard["max_xy"]) & (yaw <= guard["max_yaw"])
    selected = {}
    for name in VARIANTS:
        values = np.full(len(bank), -np.inf)
        for i in families[name]:
            if valid[i]:
                values[i] = objective[i]
        values[0] = 0.0
        selected[name] = int(np.argmax(values))
    return selected
