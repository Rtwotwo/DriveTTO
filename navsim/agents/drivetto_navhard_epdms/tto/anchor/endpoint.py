"""Goal-state search with control shooting and achieved-endpoint feedback.

No trainable parameters, model gradients, simulator labels, maps or future
observations are used. Each goal is scored only through a complete rollout.
"""

import torch
from navsim.agents.drivetto_navhard_epdms.tto.anchor.extra_selection import score_individual


def wrap(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def terminal(trajectory, speeds):
    return torch.cat((trajectory[..., -1, :2], speeds[..., -1, None], trajectory[..., -1, 2:3]), -1)


def basis_matrix(poses, knots, reference):
    time = torch.linspace(0, knots - 1, poses, device=reference.device, dtype=reference.dtype)
    return (
        1 - (time[:, None] - torch.arange(knots, device=reference.device)[None]).abs()
    ).clamp_min(0)


def state_error(target, achieved):
    error = target - achieved
    return torch.cat((error[..., :3], wrap(error[..., 3:4])), -1)


def shoot(model, anchor, targets, init_speed, control_scale, goal_scale, settings):
    """Damped finite-difference shooting in eight smooth control coordinates.

    Network weights are never differentiated. Every accepted solver step lowers
    normalized goal error plus coefficient regularization, with a half-step
    safeguard. Unreachable goals remain measured by their achieved state.
    """
    batch, count, _ = targets.shape
    poses = anchor.shape[1]
    knots = settings["knots"]
    dims = knots * 2
    basis = basis_matrix(poses, knots, anchor)
    eye = torch.eye(dims, device=anchor.device, dtype=anchor.dtype)
    eye_goal = torch.eye(4, device=anchor.device, dtype=anchor.dtype)
    z = anchor.new_zeros(batch, count, dims)
    scale = goal_scale[:, None]

    def decode(coefficients):
        delta = torch.einsum("pk,bnkc->bnpc", basis, coefficients.reshape(batch, -1, knots, 2))
        controls = model._clamp_controls(anchor[:, None] + delta * control_scale[:, None, None])
        trajectory, speed = model._bicycle_rollout(controls, init_speed, settings["dt"])
        return controls, trajectory, speed, terminal(trajectory, speed)

    initial = decode(z)
    initial_error = (state_error(targets, initial[3]) / scale).square().sum(-1)
    ridge = settings["shooting_ridge"]
    for _ in range(settings["shooting_iterations"]):
        current = decode(z)
        residual = state_error(targets, current[3]) / scale
        perturbed = z[:, :, None] + settings["finite_difference"] * eye[None, None]
        state_fd = decode(perturbed.reshape(batch, count * dims, dims))[3].reshape(
            batch, count, dims, 4
        )
        jacobian = state_error(state_fd, current[3][:, :, None]) / settings["finite_difference"]
        jacobian = (jacobian / scale[:, :, None]).transpose(-1, -2)
        system = jacobian @ jacobian.transpose(-1, -2) + ridge * eye_goal
        rhs = residual + (jacobian @ z[..., None]).squeeze(-1)
        new_z = (jacobian.transpose(-1, -2) @ torch.linalg.solve(system, rhs[..., None])).squeeze(
            -1
        )
        step = (new_z - z).clamp(-settings["max_step"], settings["max_step"])
        old_cost = residual.square().sum(-1) + ridge * z.square().sum(-1)
        best_z, best_cost = z, old_cost
        for fraction in (1.0, 0.5):
            trial = (z + fraction * step).clamp(
                -settings["coefficient_limit"], settings["coefficient_limit"]
            )
            state = decode(trial)[3]
            cost = (state_error(targets, state) / scale).square().sum(
                -1
            ) + ridge * trial.square().sum(-1)
            improve = cost < best_cost
            best_z = torch.where(improve[..., None], trial, best_z)
            best_cost = torch.minimum(best_cost, cost)
        z = best_z
    controls, trajectory, speeds, achieved = decode(z)
    final_error = (state_error(targets, achieved) / scale).square().sum(-1)
    return controls, trajectory, speeds, achieved, initial_error, final_error


def endpoint_refine(
    model, proposals, scene_features, ego_token, ego_status, incumbent, anchor_controls, settings
):
    batch, proposal_count, poses, _ = proposals.shape
    samples, elites = settings["samples"], settings["elites"]
    dt = settings["dt"]
    init_speed = ego_status[:, -1, 3]
    past_a, past_omega = model._past_boundary(ego_status, dt)
    origin = proposals.new_zeros(batch, proposal_count, 1, 2)
    lengths = torch.linalg.vector_norm(
        torch.diff(torch.cat((origin, proposals[..., :2]), 2), dim=2), dim=-1
    )
    proposal_goals = torch.cat(
        (proposals[..., -1, :2], lengths[..., -1, None] / dt, proposals[..., -1, 2:3]), -1
    )
    _, incumbent_speeds = model._bicycle_rollout(
        model._clamp_controls(anchor_controls[:, None]), init_speed, dt
    )
    center = terminal(incumbent[:, None], incumbent_speeds).squeeze(1)
    proposal_goals[..., 3] = center[:, None, 3] + wrap(proposal_goals[..., 3] - center[:, None, 3])
    centered = proposal_goals - proposal_goals.mean(1, keepdim=True)
    initial_floor = proposals.new_tensor(settings["initial_goal_floor"])
    covariance = (
        (centered.transpose(1, 2) @ centered) / proposal_count * settings["initial_std_scale"] ** 2
    )
    covariance = covariance + torch.diag(initial_floor.square())[None]
    goal_scale = covariance.diagonal(dim1=-2, dim2=-1).sqrt()
    floor = proposals.new_tensor(settings["goal_std_floor"])
    control_init = model._proposals_to_controls(proposals, init_speed, dt)
    control_scale = control_init.std(1, unbiased=False).mean(1) * settings["initial_std_scale"]
    control_scale = torch.maximum(
        control_scale, proposals.new_tensor(settings["control_scale_floor"])[None]
    )
    mean = center.clone()
    trace = []
    for _ in range(settings["iterations"]):
        lower = torch.linalg.cholesky(covariance)
        noise = torch.randn(batch, samples, 4, device=proposals.device, dtype=proposals.dtype)
        targets = mean[:, None] + noise @ lower.transpose(1, 2)
        targets[:, 0] = mean  # Include current goal without changing query budget.
        targets[..., 2].clamp_(min=0)
        controls, trajectory, speeds, achieved, initial_error, final_error = shoot(
            model, anchor_controls, targets, init_speed, control_scale, goal_scale, settings
        )
        learned = (
            score_individual(
                model, trajectory, scene_features, ego_token, settings.get("singleton_chunk", 128)
            )
            if settings.get("singleton_search", False)
            else model._score_trajectories(trajectory, scene_features, ego_token)
        )
        comfort = model._direct_comfort_cost(controls, speeds, past_a, past_omega, dt)
        anchor_cost = (controls - anchor_controls[:, None]).square().mean((-1, -2))
        scores = (
            learned
            - model._config.cem_comfort_weight * comfort
            - model._config.cem_anchor_weight * anchor_cost
        )
        elite_ids = scores.topk(elites, dim=1).indices
        # Essential feedback: fit to states actually attained, NOT requested goals.
        reached = achieved.gather(1, elite_ids[..., None].expand(-1, -1, 4)).clone()
        reached[..., 3] = center[:, None, 3] + wrap(reached[..., 3] - center[:, None, 3])
        next_mean = reached.mean(1)
        spread = reached - next_mean[:, None]
        next_covariance = (
            spread.transpose(1, 2) @ spread / elites + torch.diag(floor.square())[None]
        )
        trace.append(
            {
                "requested_center": mean,
                "achieved_elite_center": next_mean,
                "requested_achieved_xy_error": torch.linalg.vector_norm(
                    targets[..., :2] - achieved[..., :2], dim=-1
                ).mean(1),
                "initial_normalized_error": initial_error.mean(1),
                "final_normalized_error": final_error.mean(1),
                "best_search_score": scores.max(1).values,
            }
        )
        mean, covariance = next_mean, next_covariance
    controls, trajectory, speeds, achieved, _, _ = shoot(
        model, anchor_controls, mean[:, None], init_speed, control_scale, goal_scale, settings
    )
    final = model._score_trajectories(trajectory, scene_features, ego_token).squeeze(1)
    final -= model._config.cem_comfort_weight * model._direct_comfort_cost(
        controls, speeds, past_a, past_omega, dt
    ).squeeze(1)
    info = {
        "final_controls": controls[:, 0],
        "initial_state": center,
        "requested_final_state": mean,
        "achieved_final_state": achieved[:, 0],
        "final_xy_error": torch.linalg.vector_norm(mean[:, :2] - achieved[:, 0, :2], dim=-1),
        "rounds": trace,
    }
    return trajectory[:, 0], final, info
