"""Training-free execution-strength selection and fixed-goal path variants."""

import torch
from navsim.agents.drivetto_navhard_epdms.tto.anchor.endpoint import basis_matrix
from navsim.agents.drivetto_navhard_epdms.tto.anchor.endpoint import terminal
from navsim.agents.drivetto_navhard_epdms.tto.anchor.endpoint import state_error
from navsim.agents.drivetto_navhard_epdms.tto.anchor.endpoint import shoot


def comfort(model, controls, speed, ego_status, dt):
    past_a, past_omega = model._past_boundary(ego_status, dt)
    return model._direct_comfort_cost(controls, speed, past_a, past_omega, dt)


def fixed_goal_paths(model, anchor, init_speed, proposals, settings):
    """Four local near-null-space perturbations, projected back to the endpoint.

    This is a local numerical construction, not a proof of exact endpoint
    preservation or obstacle avoidance. Achieved-state errors gate availability.
    """
    b, poses, _ = anchor.shape
    knots, dt = settings["knots"], settings["dt"]
    dims, count = knots * 2, 4
    basis = basis_matrix(poses, knots, anchor)
    controls = model._proposals_to_controls(proposals, init_speed, dt)
    scale = controls.std(1, unbiased=False).mean(1) * settings["initial_std_scale"]
    scale = torch.maximum(scale, anchor.new_tensor(settings["control_scale_floor"])[None])
    base, speeds = model._bicycle_rollout(anchor[:, None], init_speed, dt)
    goal = terminal(base, speeds)[:, 0]
    goal_scale = anchor.new_tensor([1.0, 1.0, 1.0, 0.35]).expand(b, -1)
    eye = torch.eye(dims, device=anchor.device, dtype=anchor.dtype)
    delta = torch.einsum("pk,nkc->npc", basis, eye.reshape(dims, knots, 2))
    perturbed = model._clamp_controls(anchor[:, None] + 0.01 * delta[None] * scale[:, None, None])
    tp, sp = model._bicycle_rollout(perturbed, init_speed, dt)
    jac = (state_error(terminal(tp, sp), goal[:, None]) / 0.01 / goal_scale[:, None]).transpose(
        1, 2
    )
    g = torch.Generator(device=anchor.device).manual_seed(20260920)
    noise = torch.randn(2, dims, generator=g, device=anchor.device, dtype=anchor.dtype)
    noise = torch.cat((noise, -noise), 0)[None].expand(b, -1, -1)
    system = jac @ jac.transpose(1, 2) + 0.02 * torch.eye(4, device=anchor.device)[None]
    projected = noise - (
        jac.transpose(1, 2) @ torch.linalg.solve(system, jac @ noise.transpose(1, 2))
    ).transpose(1, 2)
    projected = projected / projected.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    offsets = torch.einsum("pk,bnkc->bnpc", basis, projected.reshape(b, count, knots, 2))
    perturbed = model._clamp_controls(anchor[:, None] + offsets * scale[:, None, None])
    # Shoot around each perturbed path, regularizing corrections to that path.
    c, t, s, reached, _, _ = shoot(
        model,
        perturbed.reshape(b * count, poses, 2),
        goal[:, None].expand(-1, count, -1).reshape(b * count, 1, 4),
        init_speed[:, None].expand(-1, count).reshape(-1),
        scale[:, None].expand(-1, count, -1).reshape(-1, 2),
        goal_scale[:, None].expand(-1, count, -1).reshape(-1, 4),
        settings,
    )
    c, t, s, reached = (x.reshape(b, count, *x.shape[2:]) for x in (c, t, s, reached))
    err = state_error(goal[:, None], reached)
    ade = (t[..., :2] - base[..., :2]).norm(dim=-1).mean(-1)
    available = (
        (err[..., :2].norm(dim=-1) <= 0.25)
        & (err[..., 2].abs() <= 0.2)
        & (err[..., 3].abs() <= 0.03)
        & (ade > 0.01)
    )
    return c, t, s, available, err


def native_pair_gains(model, bank, proposals, scene, ego):
    b, count = bank.shape[:2]
    values = []
    for k in range(1, count):
        pool = proposals.clone()
        pool[:, 0], pool[:, 1] = bank[:, 0], bank[:, k]
        scores = model._score_trajectories(pool, scene, ego)
        values.append(scores[:, 1] - scores[:, 0])
    return torch.cat((bank.new_zeros(b, 1), torch.stack(values, 1)), 1)


def select_refinements(
    model,
    proposals,
    scene,
    ego,
    ego_status,
    official,
    endpoint,
    official_controls,
    endpoint_controls,
    exact_official,
    endpoint_accepted,
    settings,
):
    """All policies share a bank, immutable endpoints, and one score definition."""
    dt = settings["dt"]
    b, poses, _ = official.shape
    init_speed = ego_status[:, -1, 3]
    time = torch.linspace(0, 1, poses, device=official.device, dtype=official.dtype)
    smooth = time.square() * (3 - 2 * time)
    weights = torch.stack(
        [time.new_full((poses,), a) for a in [0.25, 0.5, 0.75]] + [smooth, 1 - smooth]
    )
    mixed_control = model._clamp_controls(
        official_controls[:, None]
        + weights[None, :, :, None] * (endpoint_controls - official_controls)[:, None]
    )
    mixed, mixed_speed = model._bicycle_rollout(mixed_control, init_speed, dt)
    path_controls, paths, path_speed, path_available, path_error = fixed_goal_paths(
        model, endpoint_controls, init_speed, proposals, settings
    )
    path_available &= endpoint_accepted[:, None]
    # Index 0 keeps the DriveTTO endpoint anchor before refinement.
    bank = torch.cat((endpoint[:, None], official[:, None], mixed, paths), 1)
    costs = torch.cat(
        (
            model._comfort_cost_from_traj(endpoint[:, None], ego_status, dt),
            model._comfort_cost_from_traj(official[:, None], ego_status, dt),
            comfort(model, mixed_control, mixed_speed, ego_status, dt),
            comfort(model, path_controls, path_speed, ego_status, dt),
        ),
        1,
    )
    # Exact controls avoid reinversion for generated incumbents as well.
    _, e_speed = model._bicycle_rollout(endpoint_controls[:, None], init_speed, dt)
    _, o_speed = model._bicycle_rollout(official_controls[:, None], init_speed, dt)
    e_cost = comfort(model, endpoint_controls[:, None], e_speed, ego_status, dt)[:, 0]
    o_cost = comfort(model, official_controls[:, None], o_speed, ego_status, dt)[:, 0]
    costs[:, 0] = torch.where(endpoint_accepted | exact_official, e_cost, costs[:, 0])
    costs[:, 1] = torch.where(exact_official, o_cost, costs[:, 1])
    cost_gain = model._config.cem_comfort_weight * (costs - costs[:, :1])
    raw = torch.stack(
        [
            model._score_trajectories(bank[:, k : k + 1], scene, ego)[:, 0]
            for k in range(bank.shape[1])
        ],
        1,
    )
    gain = raw - raw[:, :1] - cost_gain
    gain[:, 0] = 0
    local_gain = gain[:, :7].clone()
    available = torch.ones(b, bank.shape[1], dtype=torch.bool, device=bank.device)
    eligible = exact_official & endpoint_accepted
    available[:, 2:7] = eligible[:, None]
    available[:, 7:] = path_available
    different = (bank - bank[:, :1]).abs().amax((-1, -2)) > 1e-6
    available &= different
    available[:, 0] = True
    assert torch.isfinite(bank).all() and torch.isfinite(gain).all()
    outputs, selected = {}, {}
    limits = {
        "individual_paired": 2,
        "individual_amplitude": 5,
        "individual_temporal": 7,
        "individual_multipath": 11,
    }
    for name, limit in limits.items():
        objective = gain[:, :limit].clone()
        if name == "temporal_verified":
            objective = torch.minimum(objective, local_gain)
        objective = objective.masked_fill(~available[:, :limit], -torch.inf)
        objective[:, 0] = 0
        index = objective.argmax(1)
        outputs[name] = bank[torch.arange(b, device=bank.device), index]
        selected[name] = index
    return outputs, {
        "selected": selected,
        "individual_gain": gain,
        "local_gain": local_gain,
        "available": available,
        "exact_control_blend_eligible": eligible,
        "path_terminal_error": path_error,
        "path_available": path_available,
    }
