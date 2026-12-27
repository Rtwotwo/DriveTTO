"""Globally fixed, frozen-score ablations around one control-search round."""

from copy import deepcopy
import time
import numpy as np
import torch
from .memo import SceneScorer
from .search import (
    initial_refinement,
    candidate_pool,
    control_search,
    temporal_fusion,
    _rng,
    _scores,
)
from .trajectory import control_residual, paired_gain, mix, unique_bank, blend_profile, repeat

VARIANTS = (
    "baseline",
    "geometry_one",
    "controls16",
    "feasible_arms",
    "maximin_control",
    "robust_final",
    "full_control3",
    "cf_native",
    "dr_native",
)


def control_revised(dr, de, cf, ce, fallback, dn, cn, incumbent, history, token, cfg, policy):
    draft_dr = dn[int(_scores(dr, de, dn).argmax())]
    draft_cf = cn[int(_scores(cf, ce, cn).argmax())]

    def gains(bank):
        return (
            paired_gain(dr, de, bank, incumbent, fallback, draft_dr, dn),
            paired_gain(cf, ce, bank, incumbent, fallback, draft_cf, cn),
        )

    rng = _rng("dsr16-control:", token)
    coefficients = np.clip(rng.standard_normal((cfg.control_samples // 2, 8)), -2, 2)
    coefficients = np.vstack([coefficients, -coefficients])
    generated = control_residual(incumbent, coefficients, history)
    a, b = gains(np.concatenate([incumbent[None], generated]))
    weight = cfg.chainflow_weight
    gain = (np.minimum(a, b) if policy == "maximin_control" else (1 - weight) * a + weight * b)[1:]
    objective = gain - 0.001 * np.mean(coefficients * coefficients, axis=1)
    elite = coefficients[np.argsort(-objective, kind="stable")[: cfg.elites]]
    mean = 0.5 * elite.mean(axis=0)
    bank = np.concatenate(
        [incumbent[None], generated, control_residual(incumbent, [mean], history)]
    )
    a, b = gains(bank)
    objective = np.minimum(a, b) if policy == "maximin_control" else (1 - weight) * a + weight * b
    # Preserve the original candidate choice in feasible_arms; change ONLY
    # whether arm feasibility is checked before or after ranking.
    if policy == "maximin_control":
        objective = np.where((a > 0) & (b > 0), objective, -np.inf)
        objective[0] = 0
    candidate = bank[int(objective.argmax())]
    arms = mix(incumbent, candidate, [0, 0.25, 0.5, 0.75, 1])
    arms[0] = incumbent
    if np.array_equal(candidate, incumbent):
        arms[:] = incumbent
    ja = _scores(dr, de, arms).astype(np.float64)
    ja -= ja[0]
    jb = _scores(cf, ce, arms).astype(np.float64)
    jb -= jb[0]
    va, vb = gains(arms)
    raw = np.minimum(ja, jb) if policy == "maximin_control" else (1 - weight) * ja + weight * jb
    valid = (va > 0) & (vb > 0) & (np.arange(len(arms)) <= cfg.control_max_arm)
    raw[~valid] = -np.inf
    raw[0] = 0
    index = int(raw.argmax())
    return arms[index] if index else incumbent, np.array([va[index], vb[index]])


def robust_select(dr, de, cf, ce, dn, cn, baseline, sources):
    bank = unique_bank(
        baseline, [p for source in sources for p in mix(baseline, source, [0.25, 0.5])]
    )
    shared = np.concatenate([cn[:32], dn[:32]])
    all_gains = []
    for model, encoded, native in ((dr, de, dn), (cf, ce, cn)):
        for context in (native, shared):
            all_gains.append(
                paired_gain(model, encoded, bank, baseline, baseline, baseline, context)
            )
    gain = np.min(np.stack(all_gains), axis=0)
    displacement = np.linalg.norm(bank[:, :, :2] - baseline[None, :, :2], axis=-1).max(axis=1)
    yaw = np.abs(np.angle(np.exp(1j * (bank[:, :, 2] - baseline[None, :, 2])))).max(axis=1)
    valid = (gain >= 0.00025) & (displacement <= 0.8) & (yaw <= 0.06)
    objective = np.where(valid, gain, -np.inf)
    objective[0] = 0
    return bank[int(objective.argmax())]


def run_policy(dr, de, cf, ce, fallback, dn, cn, history, token, config, policy):
    a, b = SceneScorer(dr, True), SceneScorer(cf, True)
    cfg = deepcopy(config)
    cfg.control_iterations = 1
    if policy == "geometry_one":
        cfg.local_iterations = 1
    if policy == "controls16":
        cfg.control_samples = 16
    if policy == "full_control3":
        cfg.control_iterations = 3
    torch.cuda.synchronize()
    start = time.perf_counter()
    initial, center = initial_refinement(a, de, fallback, dn, token, cfg)
    pool = candidate_pool(a, de, b, ce, fallback, dn, cn, center, initial, cfg)
    control = (
        control_revised(a, de, b, ce, fallback, dn, cn, center, history, token, cfg, policy)
        if policy in ("feasible_arms", "maximin_control")
        else control_search(a, de, b, ce, fallback, dn, cn, center, history, token, cfg)
    )
    poses = temporal_fusion(a, de, b, ce, dn, cn, center, pool, control)
    if policy == "robust_final":
        poses = robust_select(
            a, de, b, ce, dn, cn, poses, [fallback, initial, center, pool[0], control[0]]
        )
    torch.cuda.synchronize()
    return poses, dict(
        search_s=time.perf_counter() - start,
        score_calls=a.calls + b.calls,
        score_slots=a.slots + b.slots,
        cache_hits=a.hits + b.hits,
        cf_calls=b.calls,
        dr_calls=a.calls,
    )
