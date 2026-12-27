"""Stateless history-anchored proximal smoothing; no simulator or metric inputs."""

import numpy as np
from .tto.search.trajectory import paired_metrics


def roughness(poses, history):
    xy = np.vstack([np.asarray(history[-4:, :2], np.float64), poses[:, :2]])
    yaw = np.unwrap(np.r_[history[-4:, 2], poses[:, 2]])
    # Position third differences approximate jerk. Yaw second differences
    # approximate yaw acceleration. These are proxies, never predicted EC.
    return float(np.mean(np.diff(xy, n=3, axis=0) ** 2) + 4.0 * np.mean(np.diff(yaw, n=2) ** 2))


def candidates(incumbent, history, config):
    base = np.asarray(incumbent, np.float64)
    history = np.asarray(history, np.float64)
    if history.shape[0] != 4 or base.shape != (8, 3):
        raise ValueError("Exactly four observed poses and eight future poses are required")
    if not np.isfinite(history).all() or not np.isfinite(base).all():
        raise ValueError("Nonfinite history or baseline")
    bank = [incumbent.copy()]
    # Only future poses 1..7 are variables. History, current pose and endpoint
    # are fixed. For lambda=0 the analytic solution is exactly the original.
    variable = np.arange(4, 11)
    fixed = np.array([0, 1, 2, 3, 11])
    target = np.vstack([history[:, :3], base])
    target[:, 2] = np.unwrap(target[:, 2])
    for strength in config["strengths"]:
        full = target.copy()
        for axes, order in [([0, 1], 3), ([2], 2)]:
            d = np.diff(np.eye(12), n=order, axis=0)
            a, b = d[:, variable], d[:, fixed]
            rhs = target[np.ix_(variable, axes)] - strength * a.T @ b @ target[np.ix_(fixed, axes)]
            full[np.ix_(variable, axes)] = np.linalg.solve(np.eye(7) + strength * a.T @ a, rhs)
        delta_xy = full[4:, :2] - base[:, :2]
        delta_yaw = np.angle(np.exp(1j * (full[4:, 2] - base[:, 2])))
        factor = min(
            1.0,
            config["max_shift_m"] / max(np.linalg.norm(delta_xy, axis=1).max(), 1e-12),
            config["max_yaw_rad"] / max(np.abs(delta_yaw).max(), 1e-12),
        )
        t = base.copy()
        t[:, :2] += factor * delta_xy
        t[:, 2] = np.angle(np.exp(1j * (base[:, 2] + factor * delta_yaw)))
        t = t.astype(np.float32)
        t[-1] = incumbent[-1]  # exact endpoint XY and yaw, even after float casts
        bank.append(t)
    bank = np.stack(bank)
    if not np.array_equal(bank[:, -1], np.repeat(bank[:1, -1], len(bank), axis=0)):
        raise AssertionError("Endpoint changed")
    return bank


def choose(dr, te, cf, ce, tn, cn, incumbent, history, config):
    bank = candidates(incumbent, history, config)
    dg, dc = paired_metrics(dr, te, bank, tn)
    cg, cc = paired_metrics(cf, ce, bank, cn)
    proxy = np.array([roughness(t, history) for t in bank])
    reduction = (proxy[0] - proxy) / max(proxy[0], 1e-9)
    minimum_gain = np.minimum(dg, cg)
    # FIELDS: NC, DAC, progress, TTC, comfort, DDC. A global gate is applied
    # to both networks' safety predictions. No true PDM/EPDMS is consulted.
    safe = (dc[:, [0, 1, 3, 5]] >= -config["safety_tolerance"]).all(1) & (
        cc[:, [0, 1, 3, 5]] >= -config["safety_tolerance"]
    ).all(1)
    usable = safe & (reduction >= config["min_proxy_reduction"])
    indices = {"baseline": 0}
    positive = usable & (minimum_gain >= 0.0)
    objective = np.where(positive, minimum_gain, -np.inf)
    objective[0] = 0.0
    indices["dual_positive"] = int(np.argmax(objective))
    tolerant = usable & (minimum_gain >= -config["score_tolerance"])
    objective = np.where(tolerant, minimum_gain + config["proxy_weight"] * reduction, -np.inf)
    objective[0] = 0.0
    indices["dual_proxy_guard"] = int(np.argmax(objective))
    diag = dict(
        selected=indices,
        minimum_gain=minimum_gain.tolist(),
        drivor_gain=dg.tolist(),
        chainflow_gain=cg.tolist(),
        roughness=proxy.tolist(),
        roughness_reduction=reduction.tolist(),
        safety_gate=safe.tolist(),
        endpoint_preserved=True,
    )
    return {name: bank[i].copy() for name, i in indices.items()}, diag
