"""Observed-state boundary repair: no simulation, GT or temporal pairing."""

import numpy as np
from .tto.search.trajectory import paired_metrics
from .history_anchor import roughness


def polynomial(initial_velocity, initial_accel, end_position, end_velocity, end_accel):
    # p(0)=0; p'(0),p''(0) from observed state; p(4),p'(4),p''(4)
    # from the current model's trajectory. No actual future state is used.
    c1 = np.asarray(initial_velocity, np.float64)
    c2 = 0.5 * np.asarray(initial_accel, np.float64)
    h = 4.0
    a = np.array(
        [[h**3, h**4, h**5], [3 * h * h, 4 * h**3, 5 * h**4], [6 * h, 12 * h * h, 20 * h**3]]
    )
    rhs = np.stack(
        [end_position - c1 * h - c2 * h * h, end_velocity - c1 - 2 * c2 * h, end_accel - 2 * c2]
    )
    high = np.linalg.solve(a, rhs)
    t = np.arange(1, 9, dtype=np.float64)[:, None] * 0.5
    return c1 * t + c2 * t * t + high[0] * t**3 + high[1] * t**4 + high[2] * t**5


def candidates(incumbent, history):
    base = np.asarray(incumbent, np.float64)
    h = np.asarray(history, np.float64)
    vel = np.r_[h[-1, 3:5], np.clip(np.diff(np.unwrap(h[-3:, 2])).mean() / 0.5, -1, 1)]
    accel = np.r_[
        np.clip(h[-2:, 5:7].mean(0), -4, 4),
        np.clip(np.diff(np.unwrap(h[-3:, 2]), n=2)[0] / 0.25, -2, 2),
    ]
    target = base.copy()
    target[:, 2] = np.unwrap(np.r_[0.0, base[:, 2]])[1:]
    end_velocity = (target[-1] - target[-2]) / 0.5
    end_accel = (target[-1] - 2 * target[-2] + target[-3]) / 0.25
    smooth = polynomial(vel, accel, target[-1], end_velocity, end_accel)
    delta_xy = smooth[:, :2] - target[:, :2]
    delta_yaw = np.angle(np.exp(1j * (smooth[:, 2] - target[:, 2])))
    scale = min(
        1.0,
        0.8 / max(np.linalg.norm(delta_xy, axis=1).max(), 1e-12),
        0.06 / max(np.abs(delta_yaw).max(), 1e-12),
    )
    bank = [incumbent.copy()]
    for alpha in [0.25, 0.5, 0.75, 1.0]:
        t = base.copy()
        t[:, :2] += alpha * scale * delta_xy
        t[:, 2] = np.angle(np.exp(1j * (base[:, 2] + alpha * scale * delta_yaw)))
        t = t.astype(np.float32)
        t[-1] = incumbent[-1]
        bank.append(t)
    return np.stack(bank)


def choose_boundary(dr, te, cf, ce, tn, cn, incumbent, history):
    bank = candidates(incumbent, history)
    dg, dc = paired_metrics(dr, te, bank, tn)
    cg, cc = paired_metrics(cf, ce, bank, cn)
    proxy = np.array([roughness(p, history) for p in bank])
    reduction = (proxy[0] - proxy) / max(proxy[0], 1e-9)
    safe = (dc[:, [0, 1, 3, 5]] >= -0.0001).all(1) & (cc[:, [0, 1, 3, 5]] >= -0.0001).all(1)
    minimum_gain = np.minimum(dg, cg)
    eligible = safe & (minimum_gain >= 0.001) & (reduction >= 0.1)
    objective = np.where(eligible, minimum_gain, -np.inf)
    objective[0] = 0.0
    index = int(objective.argmax())
    return bank[index].copy(), dict(
        selected=index,
        minimum_gain=minimum_gain.tolist(),
        roughness_reduction=reduction.tolist(),
        safety_gate=safe.tolist(),
        exact_endpoint=True,
        history_used_only_for_initial_derivatives=True,
    )
