"""Bounded draft refinement, parallel searches, and dual-scorer temporal fusion."""

import hashlib
import numpy as np

from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import blend_profile
from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import control_residual
from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import diverse_top
from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import mix
from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import paired_gain
from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import paired_metrics
from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import progressive
from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import unique_bank
from navsim.agents.drivetto_navtest_epdms.tto.search.trajectory import warp


# The string prefixes used for token seeds are part of the replay protocol.
def _rng(salt, token):
    # Keep the deployed salts: changing them changes each scene's search samples.
    return np.random.default_rng(int(hashlib.sha256((salt + token).encode()).hexdigest()[:16], 16))


def _scores(model, encoded, bank):
    return model.score(bank, encoded)[0][0].cpu().numpy()


def initial_refinement(model, encoded, fallback, native, token, config):
    draft = native[int(_scores(model, encoded, native).argmax())]
    arms = progressive(fallback, draft)
    initial = arms[int(_scores(model, encoded, arms)[:3].argmax())].copy()
    rng = _rng("dsr-round9:", token)
    mean, std, archive = np.zeros(3), np.ones(3), []
    for _ in range(config.local_iterations):
        noise = rng.standard_normal((config.local_samples // 2, 3))
        coefficients = np.clip(mean + np.vstack([noise, -noise]) * std, -2, 2)
        generated = warp(initial, coefficients)
        bank = np.concatenate([initial[None], generated])
        gain = paired_gain(model, encoded, bank, initial, fallback, draft)[1:]
        elite = coefficients[np.argsort(-gain, kind="stable")[: config.elites]]
        mean = 0.5 * mean + 0.5 * elite.mean(axis=0)
        std = np.maximum(0.2, 0.5 * std + 0.5 * elite.std(axis=0))
        archive.extend(generated)
    archive.extend(warp(initial, [mean]))
    bank = unique_bank(initial, archive)
    gain = paired_gain(model, encoded, bank, initial, fallback, draft)
    index = int(gain.argmax())
    if (
        index
        and paired_gain(
            model, encoded, np.stack([initial, bank[index]]), initial, fallback, draft, native
        )[1]
        <= 0
    ):
        index = 0
    candidate = bank[index]
    arms = mix(initial, candidate, [0, 0.25, 0.5, 0.75, 1])
    arms[0], arms[-1] = initial, candidate
    if np.array_equal(initial, candidate):
        arms[:] = initial
    gain = _scores(model, encoded, arms).astype(np.float64)
    gain -= gain[0]
    gain[config.local_max_arm + 1 :] = -np.inf
    index = int(gain.argmax())
    if (
        index
        and paired_gain(
            model, encoded, np.stack([initial, arms[index]]), initial, fallback, draft, native
        )[1]
        <= 0
    ):
        index = 0
    return initial, arms[index]


def candidate_pool(drivor, te, cf, ce, fallback, tn, cn, incumbent, initial, config):
    ts, cs = _scores(drivor, te, tn), _scores(cf, ce, cn)
    tc, ct = _scores(drivor, te, cn), _scores(cf, ce, tn)
    drafts = []
    for pool, orders in [
        (cn, [diverse_top(cn, cs), diverse_top(cn, tc)]),
        (tn, [diverse_top(tn, ts), diverse_top(tn, ct)]),
    ]:
        used = set()
        for order in orders:
            for index in order:
                if index not in used:
                    used.add(index)
                    drafts.append(pool[index])
    bank = [incumbent.copy(), np.asarray(fallback, np.float32), np.asarray(initial, np.float32)]
    alphas = [0.0, 0.0, 0.0]
    for draft in drafts:
        for alpha, candidate in zip(
            [0.25, 0.5, 0.75, 1.0], mix(incumbent, draft, [0.25, 0.5, 0.75, 1.0])
        ):
            if all(np.max(np.abs(candidate - p)) > 1e-6 for p in bank):
                bank.append(candidate)
                alphas.append(alpha)
    bank = np.stack(bank)
    tg = paired_gain(drivor, te, bank, incumbent, fallback, tn[int(ts.argmax())], tn)
    cg = paired_gain(cf, ce, bank, incumbent, fallback, cn[int(cs.argmax())], cn)
    allowed = (tg > 0) & (cg > 0) & (np.asarray(alphas) <= config.pool_alpha_cap)
    objective = np.minimum(tg, cg)
    objective[~allowed] = -np.inf
    objective[0] = 0.0
    index = int(objective.argmax())
    return bank[index], np.array([tg[index], cg[index]])


def control_search(drivor, te, cf, ce, fallback, tn, cn, incumbent, history, token, config):
    td = tn[int(_scores(drivor, te, tn).argmax())]
    cd = cn[int(_scores(cf, ce, cn).argmax())]

    def gains(bank):
        return (
            paired_gain(drivor, te, bank, incumbent, fallback, td, tn),
            paired_gain(cf, ce, bank, incumbent, fallback, cd, cn),
        )

    rng = _rng("dsr16-control:", token)
    mean, std, archive = np.zeros(8), np.ones(8), []
    weight = config.chainflow_weight
    for _ in range(config.control_iterations):
        noise = rng.standard_normal((config.control_samples // 2, 8))
        coefficients = np.clip(mean + np.vstack([noise, -noise]) * std, -2, 2)
        generated = control_residual(incumbent, coefficients, history)
        a, b = gains(np.concatenate([incumbent[None], generated]))
        objective = ((1 - weight) * a + weight * b)[1:] - 0.001 * np.mean(
            coefficients * coefficients, axis=1
        )
        elite = coefficients[np.argsort(-objective, kind="stable")[: config.elites]]
        mean = 0.5 * mean + 0.5 * elite.mean(axis=0)
        std = np.maximum(0.2, 0.5 * std + 0.5 * elite.std(axis=0))
        archive.extend(generated)
    archive.extend(control_residual(incumbent, [mean], history))
    bank = np.concatenate([incumbent[None], np.asarray(archive, np.float32)])
    a, b = gains(bank)
    candidate = bank[int(((1 - weight) * a + weight * b).argmax())]
    arms = mix(incumbent, candidate, [0, 0.25, 0.5, 0.75, 1])
    arms[0] = incumbent
    if np.array_equal(candidate, incumbent):
        arms[:] = incumbent
    ja = _scores(drivor, te, arms).astype(np.float64)
    ja -= ja[0]
    jb = _scores(cf, ce, arms).astype(np.float64)
    jb -= jb[0]
    va, vb = gains(arms)
    objective = (1 - weight) * ja + weight * jb
    objective[config.control_max_arm + 1 :] = -np.inf
    objective[0] = 0.0
    index = int(objective.argmax())
    if index and (va[index] <= 0 or vb[index] <= 0):
        index = 0
    return arms[index] if index else incumbent, np.array([va[index], vb[index]])


def temporal_fusion(drivor, te, cf, ce, tn, cn, original, pool, control):
    a, ga = pool
    b, gb = control
    incumbent = b if np.all(gb > ga) else a
    bank, labels = [incumbent.copy()], ["incumbent"]

    def add(candidate, label):
        if all(not np.array_equal(candidate, p) for p in bank):
            bank.append(candidate)
            labels.append(label)

    for candidate in mix(a, b, [0, 0.25, 0.5, 0.75, 1.0]):
        add(candidate, "bridge")
    s = np.linspace(0, 1, 8)
    s = s * s * (3 - 2 * s)
    for weights in [s, 1 - s]:
        add(blend_profile(a, b, weights), "temporal")
    # Keep the historical comparison batch shapes for numerical parity.
    for candidate in mix(original, incumbent, [0, 0.5, 0.75]):
        add(candidate, "rollback")
    bank = np.asarray(bank, np.float32)
    tg, _ = paired_metrics(drivor, te, bank, tn)
    cg, _ = paired_metrics(cf, ce, bank, cn)
    allowed = (tg > 0) & (cg > 0) & np.isin(labels, ["bridge", "temporal"])
    objective = np.minimum(tg, cg)
    if not np.isfinite(objective).all():
        raise ValueError("Nonfinite dual-scorer gain")
    objective[~allowed] = -np.inf
    objective[0] = 0.0
    return bank[int(objective.argmax())]


def refine(drivor, te, cf, ce, fallback, tn, cn, history, token, config):
    initial, incumbent = initial_refinement(drivor, te, fallback, tn, token, config)
    pool = candidate_pool(drivor, te, cf, ce, fallback, tn, cn, incumbent, initial, config)
    control = control_search(
        drivor, te, cf, ce, fallback, tn, cn, incumbent, history, token, config
    )
    return temporal_fusion(drivor, te, cf, ce, tn, cn, incumbent, pool, control)
