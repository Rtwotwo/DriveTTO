"""Rescue partial raw Endpoint corrections using only frozen predicted scores."""

import torch


def score_individual(model, trajectories, scene, ego, chunk=128):
    """Vectorize independent N=1 contexts on the batch axis; reuse encoded images."""
    b, n, poses, channels = trajectories.shape
    flat = trajectories.reshape(b * n, 1, poses, channels)
    scores = []
    for start in range(0, b * n, chunk):
        stop = min(start + chunk, b * n)
        rows = torch.arange(start, stop, device=flat.device) // n
        scores.append(
            model._score_trajectories(
                flat[start:stop], scene.index_select(0, rows), ego.index_select(0, rows)
            )[:, 0]
        )
    return torch.cat(scores).reshape(b, n)


def rescue_rejected(
    model,
    baseline,
    official,
    official_controls,
    raw_controls,
    exact_official,
    endpoint_accepted,
    scene,
    ego,
    ego_status,
    dt,
):
    """Use this branch when ToAD shooting controls are available and the endpoint update was rejected.

    Other scenes return the already selected baseline byte-for-byte. No observed
    simulation scores, stage identity, scene token lists or future inputs enter.
    """
    eligible = exact_official & ~endpoint_accepted
    result = baseline.clone()
    all_gain = baseline.new_zeros(len(baseline), 4)
    selected = torch.zeros(len(baseline), dtype=torch.long, device=baseline.device)
    ids = torch.where(eligible)[0]
    if len(ids):
        assert torch.equal(baseline[ids], official[ids])
        anchor = official_controls[ids]
        alpha = anchor.new_tensor([0.25, 0.5, 0.75])[None, :, None, None]
        controls = model._clamp_controls(
            anchor[:, None] + alpha * (raw_controls[ids] - anchor)[:, None]
        )
        speed0 = ego_status[ids, -1, 3]
        trajectory, speeds = model._bicycle_rollout(controls, speed0, dt)
        _, anchor_speeds = model._bicycle_rollout(anchor[:, None], speed0, dt)
        pa, po = model._past_boundary(ego_status[ids], dt)
        costs = model._direct_comfort_cost(controls, speeds, pa, po, dt)
        anchor_cost = model._direct_comfort_cost(anchor[:, None], anchor_speeds, pa, po, dt)
        bank = torch.cat([baseline[ids, None], trajectory], 1)
        raw_score = torch.stack(
            [
                model._score_trajectories(bank[:, k : k + 1], scene[ids], ego[ids])[:, 0]
                for k in range(4)
            ],
            1,
        )
        gain = raw_score - raw_score[:, :1]
        gain[:, 1:] -= model._config.cem_comfort_weight * (costs - anchor_cost)
        gain[:, 0] = 0
        same = (bank - bank[:, :1]).abs().amax((-1, -2)) <= 1e-6
        objective = gain.masked_fill(same, -torch.inf)
        objective[:, 0] = 0
        index = objective.argmax(1)
        result[ids] = bank[torch.arange(len(ids), device=ids.device), index]
        selected[ids], all_gain[ids] = index, gain
    assert torch.isfinite(result).all() and torch.isfinite(all_gain).all()
    return result, {"eligible": eligible, "selected": selected, "gain": all_gain}
