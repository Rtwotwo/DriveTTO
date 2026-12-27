"""Frozen two-model/context selection, preserving the NAV1 post-ranking guard."""

import numpy as np

VARIANTS = ("baseline", "cf_native", "cf_endpoint", "dual_native", "dual_context")


def common_score(components):
    """NAV2 six-head proxy in [0,1]; NOT the official full EPDMS metric."""
    c = np.asarray(components, np.float64)
    return (
        c[..., 0] ** 10
        * c[..., 1] ** 13
        * c[..., 5] ** 6
        * (15 * c[..., 2] + 14 * c[..., 3] + 2 * c[..., 4])
        / 31
    )


def diverse_indices(proposals, scores, count=3):
    chosen = []
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if all(
            np.linalg.norm(proposals[i, :, :2] - proposals[j, :, :2], axis=-1).mean() > 0.25
            for j in chosen
        ):
            chosen.append(int(i))
            if len(chosen) == count:
                break
    return chosen


def make_bank(anchor, cf_native, cf_original, cf_endpoint, cf_scores, cross_scores):
    bank, labels = [np.asarray(anchor, np.float32)], ["baseline"]

    def add(value, label):
        value = np.asarray(value, np.float32)
        assert value.shape == (8, 3) and np.isfinite(value).all()
        if all(np.max(np.abs(value - p)) > 1e-6 for p in bank):
            bank.append(value.copy())
            labels.append(label)

    add(cf_original, "cf_native_output")
    for name, scores in [("cf_rank", cf_scores), ("nav2_rank", cross_scores)]:
        for i in diverse_indices(cf_native, scores):
            add(cf_native[i], f"cf_native:{name}:{i}")
    native_count = len(bank)
    add(cf_endpoint, "cf_endpoint")
    return np.stack(bank), labels, native_count


def repeat(encoded, n):
    return tuple(x.repeat((n,) + (1,) * (x.ndim - 1)) for x in encoded)


def compare(model, encoded, bank, context, chunk=8):
    gains, components = [], []
    for start in range(0, len(bank), chunk):
        part = bank[start : start + chunk]
        pool = np.repeat(np.asarray(context, np.float32)[None], len(part), axis=0)
        pool[:, 0], pool[:, 1] = bank[0], part
        _, c = model.score(pool, repeat(encoded, len(part)))
        c = c.cpu().numpy().astype(np.float64)
        score = common_score(c)
        gains.extend(score[:, 1] - score[:, 0])
        components.extend(c[:, 1] - c[:, 0])
    gains, components = np.asarray(gains), np.asarray(components)
    gains[0], components[0] = 0.0, 0.0
    assert np.isfinite(gains).all() and np.isfinite(components).all()
    return gains, components


def select(bank, gains, native_count, margin=0.001, max_xy=0.8, max_yaw=0.06):
    """Same rank-then-geometry sequence as NAV1 dual_margin001; no truth inputs."""
    chosen, proposed = {}, {}
    shifts = np.linalg.norm(bank[:, :, :2] - bank[0, :, :2], axis=-1).max(axis=1)
    angles = bank[:, :, 2] - bank[0, :, 2]
    yaw = np.abs(np.arctan2(np.sin(angles), np.cos(angles))).max(axis=1)
    for name in VARIANTS:
        if name == "baseline":
            proposed[name] = chosen[name] = 0
            continue
        if name in ("cf_native", "cf_endpoint"):
            evidence = gains[:, 0, 0:1]
        elif name == "dual_native":
            evidence = gains[:, :, 0]
        else:
            evidence = gains.reshape(len(bank), 4)
        objective = evidence.min(axis=1)
        allowed = (evidence > 0).all(axis=1)
        if name == "cf_native":
            allowed[native_count:] = False
        values = np.where(allowed, objective, -np.inf)
        values[0] = 0
        index = int(np.argmax(values))
        proposed[name] = index
        accept = objective[index] >= margin and shifts[index] <= max_xy and yaw[index] <= max_yaw
        chosen[name] = index if accept else 0
    return chosen, proposed, shifts, yaw


def compare_and_select(dr, te, tn, cf, ce, cn, cf_original, cf_endpoint, anchor, guard):
    ts = dr.score(tn, te)[0][0].cpu().numpy()
    cs = cf.score(cn, ce)[0][0].cpu().numpy()
    cross = dr.score(cn, te)[0][0].cpu().numpy()
    bank, labels, native_count = make_bank(anchor, cn, cf_original, cf_endpoint, cs, cross)
    shared = np.concatenate(
        [tn[np.argsort(-ts, kind="stable")[:32]], cn[np.argsort(-cs, kind="stable")[:32]]]
    )
    columns, component_columns = [], []
    for model, encoded, native in [(dr, te, tn), (cf, ce, cn)]:
        values = [compare(model, encoded, bank, context) for context in (native, shared)]
        columns.append(np.stack([v[0] for v in values], axis=1))
        component_columns.append(np.stack([v[1] for v in values], axis=1))
    gains = np.stack(columns, axis=1)
    components = np.stack(component_columns, axis=1)
    chosen, proposed, shifts, yaw = select(bank, gains, native_count, **guard)
    outputs = {name: bank[index].copy() for name, index in chosen.items()}
    assert np.array_equal(outputs["baseline"], anchor)
    diagnostics = {
        "labels": labels,
        "native_count": native_count,
        "selected": chosen,
        "proposed_before_guard": proposed,
        "gains": gains.tolist(),
        "max_xy": shifts.tolist(),
        "max_yaw": yaw.tolist(),
    }
    saved = {
        "bank": bank,
        "gains": gains,
        "component_gains": components,
        "cf_native": cn,
        "drivor_native": tn,
        "cf_endpoint": cf_endpoint,
        "cf_original": cf_original,
        "native_count": np.asarray(native_count),
    }
    return outputs, diagnostics, saved
