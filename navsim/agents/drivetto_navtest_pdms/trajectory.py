"""Numerically preserved trajectory and paired-comparison primitives."""

import numpy as np


def progressive(fallback, draft):
    f, d = (np.asarray(fallback, dtype=np.float64), np.asarray(draft, dtype=np.float64))
    assert f.shape == d.shape == (8, 3)
    out = np.empty((5, 8, 3), dtype=np.float64)
    for i, a in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        out[i, :, :2] = (1 - a) * f[:, :2] + a * d[:, :2]
        out[i, :, 2] = np.angle((1 - a) * np.exp(1j * f[:, 2]) + a * np.exp(1j * d[:, 2]))
    out = out.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite interpolated candidates")
    return out


def mix(f, d, alphas):
    w = np.asarray(alphas, np.float64)[:, None]
    out = np.empty((len(w), 8, 3), np.float64)
    out[:, :, :2] = (1 - w[:, :, None]) * np.asarray(f, np.float64)[None, :, :2] + w[
        :, :, None
    ] * np.asarray(d, np.float64)[None, :, :2]
    out[:, :, 2] = np.angle(
        (1 - w) * np.exp(1j * np.asarray(f, np.float64)[None, :, 2])
        + w * np.exp(1j * np.asarray(d, np.float64)[None, :, 2])
    )
    return out.astype(np.float32)


def unique_bank(incumbent, values):
    bank = [np.asarray(incumbent, np.float32)]
    for trajectory in values:
        trajectory = np.asarray(trajectory, np.float32)
        if np.isfinite(trajectory).all() and all(
            (np.max(np.abs(trajectory - p)) > 1e-06 for p in bank)
        ):
            bank.append(trajectory)
    return np.stack(bank)


def repeat(encoded, n):
    return tuple((x.repeat((n,) + (1,) * (x.ndim - 1)) for x in encoded))


def paired_gain(model, encoded, bank, incumbent, fallback, draft, native=None):
    values = []
    for start in range(0, len(bank), 8):
        part = bank[start : start + 8]
        if native is None:
            contexts = np.stack(
                [
                    np.stack([incumbent, c, fallback, mix(fallback, draft, [0.5])[0], draft])
                    for c in part
                ]
            )
        else:
            contexts = np.repeat(native[None], len(part), axis=0)
            contexts[:, 0] = incumbent
            contexts[:, 1] = part
        s = model.score(contexts, repeat(encoded, len(part)))[0].cpu().numpy().astype(np.float64)
        values.extend(s[:, 1] - s[:, 0])
    values = np.asarray(values)
    values[0] = 0
    return values


def warp(incumbent, coefficients):
    """Bounded time/terminal displacement, with yaw correction from changed XY tangents."""
    p = np.vstack([np.zeros((1, 3)), np.asarray(incumbent, np.float64)])
    p[:, 2] = np.unwrap(p[:, 2])
    heading = p[-1, 2]
    forward = np.array([np.cos(heading), np.sin(heading)])
    left = np.array([-np.sin(heading), np.cos(heading)])
    u = np.arange(1, 9) / 8.0
    result = []
    motion = min(1.0, float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()) / 2.0)
    for x, y, timing in coefficients:
        time = np.arange(1, 9) * (1 + 0.01 * timing)
        extended = np.vstack([p, p[-1] + (p[-1] - p[-2])])
        base = np.stack([np.interp(time, np.arange(10), extended[:, k]) for k in range(2)], axis=-1)
        yaw = np.interp(time, np.arange(10), np.unwrap(extended[:, 2]))
        delta = (0.3 * x * forward + 0.1 * y * left) * motion
        xy = base + (u * u)[:, None] * delta
        old_delta = np.diff(np.vstack([np.zeros((1, 2)), base]), axis=0)
        new_delta = np.diff(np.vstack([np.zeros((1, 2)), xy]), axis=0)
        correction = np.arctan2(
            np.sin(
                np.arctan2(new_delta[:, 1], new_delta[:, 0])
                - np.arctan2(old_delta[:, 1], old_delta[:, 0])
            ),
            np.cos(
                np.arctan2(new_delta[:, 1], new_delta[:, 0])
                - np.arctan2(old_delta[:, 1], old_delta[:, 0])
            ),
        )
        correction = np.where(
            np.linalg.norm(old_delta, axis=1) > 0.1, np.clip(correction, -0.05, 0.05), 0.0
        )
        yaw = np.arctan2(np.sin(yaw + correction), np.cos(yaw + correction))
        result.append(np.column_stack([xy, yaw]).astype(np.float32))
    return np.stack(result)


def diverse_top(proposals, scores, count=4):
    order = np.argsort(-np.asarray(scores), kind="stable")
    selected = []
    for idx in order:
        p = proposals[idx]
        if not selected or all(
            (
                np.linalg.norm(p[:, :2] - proposals[j, :, :2], axis=-1).mean() > 0.25
                for j in selected
            )
        ):
            selected.append(int(idx))
            if len(selected) == count:
                break
    return selected


def rollout(controls, v0):
    a = controls[:, :, 0]
    w = controls[:, :, 1]
    v = np.maximum(0, v0 + np.cumsum(a * 0.5, axis=1))
    vs = np.concatenate([np.full((len(v), 1), v0), v[:, :-1]], axis=1)
    h = np.cumsum(w * 0.5, axis=1)
    hs = np.concatenate([np.zeros((len(h), 1)), h[:, :-1]], axis=1)
    speed = 0.5 * (vs + v)
    yaw = 0.5 * (hs + h)
    return np.stack(
        [
            np.cumsum(0.5 * speed * np.cos(yaw), axis=1),
            np.cumsum(0.5 * speed * np.sin(yaw), axis=1),
            h,
        ],
        axis=-1,
    )


def control_residual(incumbent, coefficients, history):
    """Bicycle rollouts supply smooth *changes*; zero change exactly preserves the incumbent."""
    i = np.asarray(incumbent, np.float64)
    p = np.vstack([np.zeros(3), i])
    speed = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) / 0.5
    v0 = max(0.0, float(history[-1, 3]))
    acc = np.diff(np.r_[v0, speed]) / 0.5
    yaw = np.arctan2(np.sin(np.diff(p[:, 2])), np.cos(np.diff(p[:, 2]))) / 0.5
    base = np.stack([acc, yaw], axis=-1)
    ref = rollout(base[None], v0)[0]
    coeff = np.asarray(coefficients, np.float64).reshape(-1, 4, 2)
    times = np.arange(1, 9) * 0.5
    delta = np.stack(
        [
            np.stack(
                [np.interp(times, [0, 1, 2, 3, 4], np.r_[0, c[:, k]]) for k in range(2)], axis=-1
            )
            for c in coeff
        ]
    )
    motion = min(1.0, float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()) / 2.0)
    delta *= np.array([0.1, 0.006]) * motion
    controls = base[None] + delta
    candidate = rollout(controls, v0)
    xy = candidate[:, :, :2] - ref[None, :, :2]
    dh = np.arctan2(
        np.sin(candidate[:, :, 2] - ref[None, :, 2]), np.cos(candidate[:, :, 2] - ref[None, :, 2])
    )
    factor = np.minimum(1.0, 0.8 / np.maximum(np.linalg.norm(xy, axis=-1).max(axis=1), 1e-12))
    factor = np.minimum(factor, 0.06 / np.maximum(np.abs(dh).max(axis=1), 1e-12))
    result = np.repeat(i[None], len(coeff), axis=0)
    result[:, :, :2] += xy * factor[:, None, None]
    result[:, :, 2] = np.arctan2(
        np.sin(i[None, :, 2] + dh * factor[:, None]), np.cos(i[None, :, 2] + dh * factor[:, None])
    )
    zero = np.all(coeff == 0, axis=(1, 2))
    result[zero] = i
    return result.astype(np.float32)


def blend_profile(a, b, weight):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    w = np.asarray(weight, np.float64)
    assert a.shape == b.shape == (8, 3) and w.shape == (8,) and np.all((w >= 0) & (w <= 1))
    result = np.empty_like(a)
    result[:, :2] = (1 - w[:, None]) * a[:, :2] + w[:, None] * b[:, :2]
    result[:, 2] = np.angle((1 - w) * np.exp(1j * a[:, 2]) + w * np.exp(1j * b[:, 2]))
    return result.astype(np.float32)


def paired_metrics(model, encoded, bank, native):
    gains = []
    components = []
    for start in range(0, len(bank), 8):
        part = bank[start : start + 8]
        contexts = np.repeat(native[None], len(part), axis=0)
        contexts[:, 0] = bank[0]
        contexts[:, 1] = part
        s, c = model.score(contexts, repeat(encoded, len(part)))
        s = s.cpu().numpy().astype(np.float64)
        c = c.cpu().numpy().astype(np.float64)
        gains.extend(s[:, 1] - s[:, 0])
        components.extend(c[:, 1] - c[:, 0])
    gains = np.asarray(gains)
    components = np.asarray(components)
    gains[0] = 0.0
    components[0] = 0.0
    return (gains, components)
