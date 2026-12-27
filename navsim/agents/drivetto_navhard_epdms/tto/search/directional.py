"""Additional correction directions and temporal profiles, with exact fallback."""

import numpy as np
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import geometry
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import pose_blend

VARIANTS = ("baseline", "alternate_sources", "temporal", "union", "union_safety")
SAFETY_HEADS = (0, 1, 3, 5)  # NC, DAC, TTC, DDC; fixed order of both adapters.


def temporal_blend(anchor, source, weights):
    weights = np.asarray(weights, np.float32)
    assert weights.shape == (8,)
    if not weights.any():
        return anchor.copy()
    result = anchor + weights[:, None] * (source - anchor)
    result[:, 2] = np.arctan2(
        (1 - weights) * np.sin(anchor[:, 2]) + weights * np.sin(source[:, 2]),
        (1 - weights) * np.cos(anchor[:, 2]) + weights * np.cos(source[:, 2]),
    )
    return result.astype(np.float32)


def make_directions(source, raw_index, incumbent, guard):
    root = source["bank"][0]
    bank, labels = [incumbent.copy()], [dict(family="baseline", source=-1, alpha=0.0)]
    families = {name: [0] for name in VARIANTS}
    attempted = []

    def add(value, family, source_index, alpha, profile):
        xy, yaw = geometry(value[None], incumbent)
        root_xy, root_yaw = geometry(value[None], root)
        valid = bool(
            xy[0] <= guard["max_xy"]
            and yaw[0] <= guard["max_yaw"]
            and root_xy[0] <= guard["max_xy"]
            and root_yaw[0] <= guard["max_yaw"]
        )
        info = dict(family=family, source=int(source_index), alpha=float(alpha), profile=profile)
        attempted.append(
            dict(
                **info,
                valid=valid,
                max_xy=float(xy[0]),
                max_yaw=float(yaw[0]),
                root_max_xy=float(root_xy[0]),
                root_max_yaw=float(root_yaw[0]),
            )
        )
        if not valid:
            return
        matches = [i for i, p in enumerate(bank) if np.max(np.abs(value - p)) <= 1e-6]
        if matches:
            index = matches[0]
        else:
            index = len(bank)
            bank.append(value)
            labels.append(info)
        for name in (family, "union", "union_safety"):
            families[name].append(index)

    objective = source["gains"].reshape(len(source["bank"]), 4).min(axis=1)
    extra = [
        int(i)
        for i in np.argsort(-objective, kind="stable")
        if i != 0 and i != raw_index and objective[i] >= guard["margin"]
    ][:2]
    for index in extra:
        for alpha in (0.25, 0.5, 0.75):
            add(
                pose_blend(root, source["bank"][index], alpha),
                "alternate_sources",
                index,
                alpha,
                "uniform",
            )
    t = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    smooth = t * t * (3 - 2 * t)
    profiles = {"late": 0.5 + 0.5 * smooth, "early": 1.0 - 0.5 * smooth}
    for alpha in (0.25, 0.5, 0.75):
        for name, scale in profiles.items():
            value = temporal_blend(root, source["bank"][raw_index], alpha * scale)
            add(value, "temporal", raw_index, alpha, name)
    return (
        np.stack(bank),
        labels,
        {n: sorted(set(v)) for n, v in families.items()},
        attempted,
        extra,
    )


def choose(bank, gains, components, families, guard):
    xy, yaw = geometry(bank, bank[0])
    objective = gains.reshape(len(bank), 4).min(axis=1)
    valid = (objective >= guard["margin"]) & (xy <= guard["max_xy"]) & (yaw <= guard["max_yaw"])
    # Numerical tolerance only; no fitted calibrator, labels or changed weights.
    safety = (components[..., list(SAFETY_HEADS)] >= -1e-7).reshape(len(bank), -1).all(axis=1)
    selected = {}
    for name in VARIANTS:
        scores = np.full(len(bank), -np.inf)
        for i in families[name]:
            if valid[i] and (name != "union_safety" or safety[i]):
                scores[i] = objective[i]
        scores[0] = 0.0
        selected[name] = int(np.argmax(scores))
    return selected
