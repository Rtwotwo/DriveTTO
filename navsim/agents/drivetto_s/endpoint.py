"""DriveTTO-S goal sampling, path completion and feasibility checks."""

from __future__ import annotations
from dataclasses import dataclass
import math
from types import SimpleNamespace as TTOConfig
from typing import Sequence, Callable
import torch


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _quintic_progress(steps: int, *, device: torch.device) -> torch.Tensor:
    """Minimum-jerk boundary blend with zero first/second derivative at ends."""
    time = torch.linspace(0.0, 1.0, steps, device=device, dtype=torch.float32)
    return 10 * time.pow(3) - 15 * time.pow(4) + 6 * time.pow(5)


def _history_summary(history: torch.Tensor, history_dt: float) -> dict[str, torch.Tensor]:
    """Extract the deployed boundary and three-frame finite-difference audit."""
    if history.ndim != 2 or history.shape[0] < 3 or history.shape[1] < 7:
        raise ValueError("ego_history must have shape [H>=3,F>=7]")
    if not torch.isfinite(history[:, :7]).all():
        raise ValueError("ego_history pose/velocity/acceleration must be finite")
    pose = history[-3:, :3].float()
    velocity = history[-1, 3:5].float()
    acceleration = history[-1, 5:7].float()
    pose_velocity = (pose[-1, :2] - pose[-2, :2]) / history_dt
    pose_acceleration = (pose[-1, :2] - 2 * pose[-2, :2] + pose[-3, :2]) / history_dt**2
    yaw_rates = _wrap(pose[1:, 2] - pose[:-1, 2]) / history_dt
    return {
        "velocity": velocity,
        "acceleration": acceleration,
        "pose_velocity": pose_velocity,
        "pose_acceleration": pose_acceleration,
        "past_yaw_rate": yaw_rates[-1],
        "past_yaw_acceleration": (yaw_rates[-1] - yaw_rates[-2]) / history_dt,
    }


def _parent_variants(
    proposals: torch.Tensor,
    support: torch.Tensor,
    local_weights: torch.Tensor,
    count: int,
    min_ade: float,
) -> list[int]:
    """Choose high-weight, full-path-distinct parents for one requested goal."""
    order = torch.argsort(local_weights, descending=True, stable=True).tolist()
    selected: list[int] = []
    for local in order:
        candidate = int(support[local])
        if selected:
            ade = torch.linalg.vector_norm(
                proposals[selected, :, :2] - proposals[candidate, :, :2], dim=-1
            ).mean(-1)
            if bool((ade < min_ade).any()):
                continue
        selected.append(candidate)
        if len(selected) == count:
            break
    return selected


def _build_warp(
    proposals: torch.Tensor,
    weights: torch.Tensor,
    parents: torch.Tensor,
    requested_goals: torch.Tensor,
    factors: torch.Tensor,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct a proposal-manifold path with endpoint/history null residual.

    ``weights`` supplies a convex seed trajectory.  A parent-minus-seed residual
    supplies a distinct full-path mode.  Removing the residual's quintic
    boundary interpolation projects it into the null space of first-position
    and endpoint constraints.  Different parents therefore give different
    middle paths with exactly the same achieved terminal point.
    """
    parent = proposals[parents].float()
    parent_goals = parent[:, -1, :2]
    parent_one_hot = torch.zeros_like(weights)
    parent_one_hot[torch.arange(weights.shape[0], device=weights.device), parents] = 1.0
    achieved_weights = factors[:, None] * weights + (1.0 - factors[:, None]) * parent_one_hot
    seed_xy = torch.einsum("qn,ntd->qtd", achieved_weights, proposals[..., :2])
    achieved_goals = parent_goals + factors[:, None] * (requested_goals - parent_goals)
    seed_xy[:, -1] = achieved_goals
    blend = _quintic_progress(parent.shape[1], device=parent.device)
    residual = parent[..., :2] - seed_xy
    boundary = (1.0 - blend)[None, :, None] * residual[:, :1] + blend[None, :, None] * residual[
        :, -1:, :
    ]
    xy = seed_xy + residual - boundary
    xy[:, 0] = seed_xy[:, 0]
    xy[:, -1] = achieved_goals
    reference_heading = torch.atan2(
        torch.einsum("qn,nt->qt", achieved_weights, torch.sin(proposals[..., 2])),
        torch.einsum("qn,nt->qt", achieved_weights, torch.cos(proposals[..., 2])),
    )
    full = torch.cat((torch.zeros_like(xy[:, :1]), xy), dim=1)
    tangent = torch.cat((full[:, 2:] - full[:, :-2], full[:, -1:] - full[:, -2:-1]), dim=1)
    heading = torch.atan2(tangent[..., 1], tangent[..., 0])
    heading = torch.where(
        torch.linalg.vector_norm(tangent, dim=-1) > 0.02, heading, reference_heading
    )
    trajectory = torch.cat((xy, _wrap(heading)[..., None]), dim=-1).to(output_dtype)
    trajectory[:, -1, :2] = achieved_goals.to(output_dtype)
    return (trajectory, achieved_goals, achieved_weights)


def _path_metrics(
    trajectory: torch.Tensor,
    parent: torch.Tensor,
    requested_goal: torch.Tensor,
    achieved_goal: torch.Tensor,
    history: dict[str, torch.Tensor],
    config: TTOConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return hard validity, rejection bits, metrics, and soft dynamics cost.

    Metric columns are max speed, vector acceleration, vector jerk, yaw rate,
    lateral acceleration, yaw acceleration, parent XY deviation, parent heading
    deviation, output endpoint error, request/achievement consensus error,
    FP32-to-output endpoint quantization, and first-interval velocity mismatch.
    """
    actual = trajectory.float()
    parent = parent.float()
    zero_xy = torch.zeros_like(actual[:, :1, :2])
    full_xy = torch.cat((zero_xy, actual[..., :2]), dim=1)
    dt = config.trajectory_dt
    velocity = torch.diff(full_xy, dim=1) / dt
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    initial_velocity = history["velocity"][None, None].expand(trajectory.shape[0], 1, 2)
    acceleration = torch.diff(torch.cat((initial_velocity, velocity), dim=1), dim=1) / dt
    initial_acceleration = history["acceleration"][None, None].expand(trajectory.shape[0], 1, 2)
    jerk = torch.diff(torch.cat((initial_acceleration, acceleration), dim=1), dim=1) / dt
    zero_heading = torch.zeros_like(actual[:, :1, 2])
    yaw_rate = _wrap(torch.diff(torch.cat((zero_heading, actual[..., 2]), dim=1), dim=1)) / dt
    past_yaw = history["past_yaw_rate"].reshape(1, 1).expand(trajectory.shape[0], 1)
    yaw_acceleration = torch.diff(torch.cat((past_yaw, yaw_rate), dim=1), dim=1) / dt
    goal_cast = achieved_goal.to(trajectory.dtype).float()
    metrics = torch.stack(
        (
            speed.amax(-1),
            torch.linalg.vector_norm(acceleration, dim=-1).amax(-1),
            torch.linalg.vector_norm(jerk, dim=-1).amax(-1),
            yaw_rate.abs().amax(-1),
            (speed * yaw_rate.abs()).amax(-1),
            yaw_acceleration.abs().amax(-1),
            torch.linalg.vector_norm(actual[..., :2] - parent[..., :2], dim=-1).amax(-1),
            _wrap(actual[..., 2] - parent[..., 2]).abs().amax(-1),
            torch.linalg.vector_norm(actual[:, -1, :2] - goal_cast, dim=-1),
            torch.linalg.vector_norm(actual[:, -1, :2] - requested_goal, dim=-1),
            torch.linalg.vector_norm(actual[:, -1, :2] - achieved_goal, dim=-1),
            torch.linalg.vector_norm(velocity[:, 0] - history["velocity"][None], dim=-1),
        ),
        dim=-1,
    )
    limits = torch.tensor(
        (
            config.endpoint_max_speed,
            config.endpoint_max_accel,
            config.endpoint_max_jerk,
            config.endpoint_max_yaw_rate,
            config.endpoint_max_lateral_accel,
            config.path_max_yaw_accel,
            config.endpoint_local_max_xy,
            config.endpoint_heading_tolerance,
            0.0,
        ),
        device=actual.device,
    )
    bad = metrics[:, :9] > limits[None]
    finite = torch.isfinite(actual).flatten(1).all(-1) & torch.isfinite(metrics).all(-1)
    bit_weights = 2 ** torch.arange(9, device=actual.device, dtype=torch.long)
    reasons = (bad.long() * bit_weights).sum(-1) + (~finite).long() * 512
    ratios = metrics[:, :6] / limits[:6][None]
    dynamics_cost = ratios.square().mean(-1)
    return (finite & ~bad.any(-1), reasons, metrics, dynamics_cost)


def _complete_path_variants(
    proposals: torch.Tensor,
    weights: torch.Tensor,
    parents: torch.Tensor,
    requested_goals: torch.Tensor,
    config: TTOConfig,
    output_dtype: torch.dtype,
    ego_history: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Complete paths and project infeasible goals toward their local parents."""
    count = weights.shape[0]
    history = _history_summary(ego_history, config.history_dt)
    selected = torch.zeros(
        count, proposals.shape[1], 3, device=proposals.device, dtype=output_dtype
    )
    selected_metrics = torch.zeros(count, 12, device=proposals.device)
    selected_reasons = torch.zeros(count, device=proposals.device, dtype=torch.long)
    selected_cost = torch.zeros(count, device=proposals.device)
    selected_factor = torch.zeros(count, device=proposals.device)
    selected_goal = proposals[parents, -1, :2].clone()
    selected_achieved_weights = torch.zeros_like(weights)
    valid = torch.zeros(count, device=proposals.device, dtype=torch.bool)
    full_valid = torch.zeros_like(valid)
    for step in range(config.path_projection_steps):
        factor = config.path_projection_shrink**step
        factors = torch.full((count,), factor, device=proposals.device)
        candidate, achieved, achieved_weights = _build_warp(
            proposals, weights, parents, requested_goals, factors, output_dtype
        )
        ok, reasons, metrics, cost = _path_metrics(
            candidate, proposals[parents], requested_goals, achieved, history, config
        )
        if step == 0:
            full_valid = ok.clone()
        take = ~valid & ok
        selected[take] = candidate[take]
        selected_metrics[take] = metrics[take]
        selected_reasons[take] = reasons[take]
        selected_cost[take] = cost[take]
        selected_factor[take] = factor
        selected_goal[take] = achieved[take]
        selected_achieved_weights[take] = achieved_weights[take]
        valid |= ok
        if step == config.path_projection_steps - 1:
            missing = ~valid
            selected[missing] = candidate[missing]
            selected_metrics[missing] = metrics[missing]
            selected_reasons[missing] = reasons[missing]
            selected_cost[missing] = cost[missing]
            selected_factor[missing] = factor
            selected_goal[missing] = achieved[missing]
            selected_achieved_weights[missing] = achieved_weights[missing]
    return (
        selected,
        valid,
        full_valid,
        selected_reasons,
        selected_metrics,
        selected_cost,
        selected_goal,
        selected_achieved_weights,
    )


GoalParticleScoreFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class GoalParticleResult:
    """A bounded shortlist plus explicit goal/path provenance."""

    candidates: torch.Tensor
    available: torch.Tensor
    parents: torch.Tensor
    requested_states: torch.Tensor
    achieved_states: torch.Tensor
    raw_scores: torch.Tensor
    effective_scores: torch.Tensor
    details: dict[str, torch.Tensor]


def _terminal_states(trajectories: torch.Tensor, dt: float) -> torch.Tensor:
    """Return ``[..., x, y, heading, terminal_speed]``."""
    if trajectories.shape[-2] < 2 or trajectories.shape[-1] != 3:
        raise ValueError("trajectories must end in [T>=2,3]")
    speed = (
        torch.linalg.vector_norm(
            trajectories[..., -1, :2].float() - trajectories[..., -2, :2].float(), dim=-1
        )
        / dt
    )
    return torch.cat(
        (
            trajectories[..., -1, :2].float(),
            _wrap(trajectories[..., -1, 2].float())[..., None],
            speed[..., None],
        ),
        dim=-1,
    )


def _xy_bandwidth(states: torch.Tensor, floor: float) -> float:
    """Robust local scale; never use the extent of the entire endpoint cloud."""
    if states.shape[0] < 2:
        return floor
    distance = torch.cdist(states[:, :2], states[:, :2])
    distance.fill_diagonal_(torch.inf)
    nearest = distance.amin(-1)
    nearest = nearest[torch.isfinite(nearest) & (nearest > 1e-06)]
    if not len(nearest):
        return floor
    return max(floor, float(nearest.median()))


def _state_distance_squared(
    queries: torch.Tensor, observations: torch.Tensor, config: TTOConfig, xy_scale: float
) -> torch.Tensor:
    xy = (
        torch.linalg.vector_norm(queries[:, None, :2] - observations[None, :, :2], dim=-1)
        / xy_scale
    )
    heading = (
        _wrap(queries[:, None, 2] - observations[None, :, 2]).abs()
        / config.goal_particle_heading_scale
    )
    speed = (
        queries[:, None, 3] - observations[None, :, 3]
    ).abs() / config.goal_particle_speed_scale
    return xy.square() + heading.square() + speed.square()


def _knn_surface(
    queries: torch.Tensor,
    observations: torch.Tensor,
    values: torch.Tensor,
    config: TTOConfig,
    xy_scale: float,
) -> torch.Tensor:
    """Local kernel regression over discrete measured particles."""
    distance = _state_distance_squared(queries, observations, config, xy_scale)
    count = min(config.goal_particle_neighbors, observations.shape[0])
    nearest_distance, nearest = torch.topk(distance, count, dim=-1, largest=False)
    kernel = torch.softmax(-0.5 * nearest_distance, dim=-1)
    return (kernel * values[nearest]).sum(-1)


def _particle_trials(
    states: torch.Tensor,
    values: torch.Tensor,
    support_weights: torch.Tensor,
    reach_states: torch.Tensor,
    reach_values: torch.Tensor,
    iteration: int,
    config: TTOConfig,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample local convex particles from one global archive.

    Returns requested terminal states, their original-proposal support weights,
    source particle indices, predicted quality, and predicted reachability.
    """
    pool = config.goal_particle_pool_size
    xy_scale = _xy_bandwidth(states, config.goal_particle_min_xy_bandwidth)
    probability = torch.softmax((values - values.max()) / config.goal_particle_temperature, dim=0)
    bases = torch.multinomial(probability, pool, replacement=True, generator=generator)
    bases[0] = values.argmax()
    pairwise = _state_distance_squared(states, states, config, xy_scale)
    neighbor_count = min(config.goal_particle_neighbors, states.shape[0])
    neighborhoods = torch.topk(pairwise, neighbor_count, dim=-1, largest=False).indices
    radius = min(
        1.0, config.goal_particle_jitter_scale * config.goal_particle_region_shrink**iteration
    )
    local_neighbors = neighborhoods[bases]
    take = min(3, neighbor_count)
    random_order = torch.rand(
        pool, neighbor_count, generator=generator, device=states.device
    ).argsort(dim=-1, stable=True)
    chosen = torch.gather(local_neighbors, 1, random_order[:, :take])
    missing_base = ~(chosen == bases[:, None]).any(-1)
    chosen[missing_base, -1] = bases[missing_base]
    random_mass = -torch.log(
        torch.rand(pool, take, generator=generator, device=states.device).clamp_min(1e-07)
    )
    local_values = values[chosen]
    score_prior = torch.softmax(
        (
            (local_values - local_values.amax(-1, keepdim=True)) / config.goal_particle_temperature
        ).clamp_min(-20.0),
        dim=-1,
    )
    local_mass = random_mass * score_prior.clamp_min(0.0001)
    local_mass /= local_mass.sum(-1, keepdim=True).clamp_min(1e-08)
    mixtures = states.new_zeros(pool, states.shape[0])
    mixtures.scatter_add_(1, bases[:, None], mixtures.new_full((pool, 1), 1.0 - radius))
    mixtures.scatter_add_(1, chosen, radius * local_mass)
    requested_xy = mixtures @ states[:, :2]
    base_xy = states[bases, :2]
    displacement = requested_xy - base_xy
    distance = torch.linalg.vector_norm(displacement, dim=-1)
    cap = (config.goal_particle_max_xy_shift / distance.clamp_min(1e-08)).clamp(max=1.0)
    capped = mixtures.new_zeros(mixtures.shape)
    capped[torch.arange(pool, device=states.device), bases] = 1.0
    mixtures = capped + cap[:, None] * (mixtures - capped)
    requested = states.new_zeros(pool, 4)
    requested[:, :2] = mixtures @ states[:, :2]
    requested[:, 2] = torch.atan2(
        mixtures @ torch.sin(states[:, 2]), mixtures @ torch.cos(states[:, 2])
    )
    requested[:, 3] = mixtures @ states[:, 3]
    original_support = mixtures @ support_weights
    quality = _knn_surface(requested, states, values, config, xy_scale)
    reach_scale = _xy_bandwidth(reach_states, config.goal_particle_min_xy_bandwidth)
    reachability = _knn_surface(requested, reach_states, reach_values, config, reach_scale).clamp(
        0.0, 1.0
    )
    return (requested, original_support, bases, quality, reachability)


def _select_high_region(
    states: torch.Tensor,
    merit: torch.Tensor,
    observations: torch.Tensor,
    count: int,
    min_separation: float,
    elite_fraction: float,
) -> list[int]:
    """Select only from the global high-value set, without peak partitioning."""
    novelty = torch.cdist(states[:, :2], observations[:, :2]).amin(-1) > 0.001
    eligible_merit = merit.masked_fill(~novelty, -torch.inf)
    elite_count = min(len(states), max(count, math.ceil(len(states) * elite_fraction)))
    elite = torch.topk(eligible_merit, elite_count).indices
    high = torch.zeros(len(states), device=states.device, dtype=torch.bool)
    high[elite] = novelty[elite]
    selected: list[int] = []
    order_tensor = torch.argsort(merit, descending=True, stable=True)
    order = order_tensor.detach().cpu().tolist()
    ordered_high = high[order_tensor].detach().cpu().tolist()
    xy = states[:, :2].detach().cpu()
    for index, is_high in zip(order, ordered_high):
        if not is_high:
            continue
        if selected:
            separation = torch.linalg.vector_norm(xy[index] - xy[selected], dim=-1)
            if bool((separation < min_separation).any()):
                continue
        selected.append(index)
        if len(selected) == count:
            break
    if len(selected) < count:
        for index, is_high in zip(order, ordered_high):
            if is_high and index not in selected:
                selected.append(index)
            if len(selected) == count:
                break
    return selected


def _pseudo_shadow_metrics(
    trajectories: torch.Tensor, parents: torch.Tensor, dt: float, config: TTOConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Proposal-support proxy; it is not a map or actor collision check."""
    candidate = trajectories.float()
    parent = parents.float()
    candidate_state = _terminal_states(candidate, dt)
    parent_state = _terminal_states(parent, dt)
    metrics = torch.stack(
        (
            torch.linalg.vector_norm(candidate[..., :2] - parent[..., :2], dim=-1).mean(-1),
            torch.linalg.vector_norm(candidate[..., -1, :2] - parent[..., -1, :2], dim=-1),
            _wrap(candidate[..., 2] - parent[..., 2]).abs().amax(-1),
            (candidate_state[..., 3] - parent_state[..., 3]).abs(),
        ),
        dim=-1,
    )
    limits = metrics.new_tensor(
        (
            config.goal_particle_shadow_max_ade,
            config.goal_particle_shadow_max_endpoint,
            config.goal_particle_shadow_max_heading,
            config.goal_particle_shadow_max_speed,
        )
    )
    bad = metrics > limits[None]
    finite = torch.isfinite(metrics).all(-1)
    weights = 2 ** torch.arange(4, device=metrics.device, dtype=torch.long)
    reasons = (bad.long() * weights).sum(-1) + (~finite).long() * 16
    cost = (metrics / limits[None]).square().mean(-1)
    return (finite & ~bad.any(-1), reasons, metrics, cost)


def _reach_cost(
    requested: torch.Tensor, achieved: torch.Tensor, config: TTOConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    components = torch.stack(
        (
            torch.linalg.vector_norm(achieved[:, :2] - requested[:, :2], dim=-1),
            _wrap(achieved[:, 2] - requested[:, 2]).abs(),
            (achieved[:, 3] - requested[:, 3]).abs(),
        ),
        dim=-1,
    )
    scales = components.new_tensor(
        (
            config.goal_particle_max_xy_shift,
            config.goal_particle_heading_scale,
            config.goal_particle_speed_scale,
        )
    )
    return (components, (components / scales[None]).square().mean(-1))


@torch.no_grad()
def optimize_goal_particle_surface(
    proposals: torch.Tensor,
    original_scores: torch.Tensor,
    anchor: torch.Tensor,
    score_fn: GoalParticleScoreFn,
    *,
    config: TTOConfig,
    generators: Sequence[torch.Generator],
    ego_history: torch.Tensor,
    output_dtype: torch.dtype = torch.float32,
) -> GoalParticleResult:
    """Run bounded global particle search and return complete paths only."""
    if proposals.ndim != 4 or proposals.shape[-1] != 3 or proposals.shape[-2] < 3:
        raise ValueError("proposals must have shape [B,N,T>=3,3]")
    batch, proposal_count, steps, _ = proposals.shape
    if original_scores.shape != (batch, proposal_count):
        raise ValueError("original_scores must have shape [B,N]")
    if anchor.shape != (batch, steps, 3):
        raise ValueError("anchor must have shape [B,T,3]")
    if len(generators) != batch:
        raise ValueError("one per-scene generator is required")
    if (
        ego_history.ndim != 3
        or ego_history.shape[0] != batch
        or ego_history.shape[1] < 3
        or (ego_history.shape[2] < 7)
    ):
        raise ValueError("ego_history must have shape [B,H>=3,F>=7]")
    if any((value.device != proposals.device for value in (original_scores, anchor, ego_history))):
        raise ValueError("all goal-particle inputs must be on the same device")
    if not torch.isfinite(anchor).all() or not torch.isfinite(ego_history[..., :7]).all():
        raise ValueError("anchor and three-frame history must be finite")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("output_dtype must be floating point")
    device = proposals.device
    original = proposals.float()
    scores = original_scores.float()
    finite = torch.isfinite(original).flatten(2).all(-1) & torch.isfinite(scores)
    clean = torch.where(finite[..., None, None], original, anchor.float()[:, None])
    rounds = config.goal_particle_rounds
    goals_per_round = config.goal_particle_goals_per_round
    variants = config.path_variants_per_goal
    query_count = goals_per_round * variants
    pool = config.goal_particle_pool_size
    shortlist = config.goal_particle_shortlist
    maximum_particles = proposal_count + rounds * query_count
    fill = anchor.to(output_dtype)
    anchor_states = _terminal_states(anchor, config.trajectory_dt)
    candidates = fill[:, None].expand(-1, shortlist, -1, -1).clone()
    available = torch.zeros(batch, shortlist, device=device, dtype=torch.bool)
    parents = torch.zeros(batch, shortlist, device=device, dtype=torch.long)
    requested_output = anchor_states[:, None].expand(-1, shortlist, -1).clone()
    achieved_output = requested_output.clone()
    raw_output = torch.full((batch, shortlist), -torch.inf, device=device)
    effective_output = raw_output.clone()
    details: dict[str, torch.Tensor] = {
        "original_proposals": original.clone(),
        "original_scores": scores.clone(),
        "original_finite": finite,
        "original_states": _terminal_states(clean, config.trajectory_dt),
        "particle_states": torch.zeros(batch, rounds + 1, maximum_particles, 4, device=device),
        "particle_scores": torch.full(
            (batch, rounds + 1, maximum_particles), -torch.inf, device=device
        ),
        "particle_available": torch.zeros(
            batch, rounds + 1, maximum_particles, device=device, dtype=torch.bool
        ),
        "particle_counts": torch.zeros(batch, rounds + 1, device=device, dtype=torch.long),
        "region_scales": torch.tensor(
            [
                config.goal_particle_jitter_scale * config.goal_particle_region_shrink**iteration
                for iteration in range(rounds)
            ],
            device=device,
        )
        .expand(batch, -1)
        .clone(),
        "pool_requested_states": torch.zeros(batch, rounds, pool, 4, device=device),
        "pool_base_particles": torch.full(
            (batch, rounds, pool), -1, device=device, dtype=torch.long
        ),
        "pool_quality": torch.full((batch, rounds, pool), -torch.inf, device=device),
        "pool_reachability": torch.zeros(batch, rounds, pool, device=device),
        "pool_merit": torch.full((batch, rounds, pool), -torch.inf, device=device),
        "selected_pool_indices": torch.full(
            (batch, rounds, goals_per_round), -1, device=device, dtype=torch.long
        ),
        "query_trajectories": fill[:, None, None].expand(-1, rounds, query_count, -1, -1).clone(),
        "query_requested_states": torch.zeros(batch, rounds, query_count, 4, device=device),
        "query_achieved_states": torch.zeros(batch, rounds, query_count, 4, device=device),
        "query_source_weights": torch.zeros(
            batch, rounds, query_count, proposal_count, device=device
        ),
        "query_achieved_weights": torch.zeros(
            batch, rounds, query_count, proposal_count, device=device
        ),
        "query_parents": torch.full(
            (batch, rounds, query_count), -1, device=device, dtype=torch.long
        ),
        "query_goal_ids": torch.full(
            (batch, rounds, query_count), -1, device=device, dtype=torch.long
        ),
        "query_variant_ids": torch.full(
            (batch, rounds, query_count), -1, device=device, dtype=torch.long
        ),
        "query_attempted": torch.zeros(batch, rounds, query_count, device=device, dtype=torch.bool),
        "query_geometry_valid": torch.zeros(
            batch, rounds, query_count, device=device, dtype=torch.bool
        ),
        "query_shadow_valid": torch.zeros(
            batch, rounds, query_count, device=device, dtype=torch.bool
        ),
        "query_valid": torch.zeros(batch, rounds, query_count, device=device, dtype=torch.bool),
        "query_rejection_bits": torch.zeros(
            batch, rounds, query_count, device=device, dtype=torch.long
        ),
        "query_geometry_metrics": torch.zeros(batch, rounds, query_count, 12, device=device),
        "query_shadow_metrics": torch.zeros(batch, rounds, query_count, 4, device=device),
        "query_dynamics_cost": torch.zeros(batch, rounds, query_count, device=device),
        "query_reach_components": torch.zeros(batch, rounds, query_count, 3, device=device),
        "query_reach_cost": torch.zeros(batch, rounds, query_count, device=device),
        "query_shadow_cost": torch.zeros(batch, rounds, query_count, device=device),
        "query_raw_scores": torch.full((batch, rounds, query_count), -torch.inf, device=device),
        "query_effective_scores": torch.full(
            (batch, rounds, query_count), -torch.inf, device=device
        ),
        "query_observed": torch.zeros(batch, rounds, query_count, device=device, dtype=torch.bool),
        "goal_feasible_fraction": torch.zeros(batch, rounds, goals_per_round, device=device),
        "selected_query_indices": torch.full(
            (batch, shortlist), -1, device=device, dtype=torch.long
        ),
        "generated_slots": torch.zeros(batch, device=device, dtype=torch.long),
        "completed_slots": torch.zeros(batch, device=device, dtype=torch.long),
        "scored_slots": torch.zeros(batch, device=device, dtype=torch.long),
        "scorer_rounds": torch.zeros(batch, device=device, dtype=torch.long),
    }
    archives: list[dict[str, torch.Tensor]] = []
    eye = torch.eye(proposal_count, device=device)
    initial_states = details["original_states"]
    for row in range(batch):
        keep = finite[row]
        archives.append(
            {
                "states": initial_states[row, keep].clone(),
                "values": scores[row, keep].clone(),
                "support": eye[keep].clone(),
                "reach_states": initial_states[row, keep].clone(),
                "reach_values": torch.ones(int(keep.sum()), device=device),
            }
        )

    def snapshot(round_index: int) -> None:
        for row, archive in enumerate(archives):
            count = min(maximum_particles, archive["states"].shape[0])
            details["particle_states"][row, round_index, :count] = archive["states"][:count]
            details["particle_scores"][row, round_index, :count] = archive["values"][:count]
            details["particle_available"][row, round_index, :count] = True
            details["particle_counts"][row, round_index] = count

    snapshot(0)
    scorer_rounds = 0
    all_indices = torch.arange(proposal_count, device=device)
    for iteration in range(rounds):
        population = fill[:, None].expand(-1, query_count, -1, -1).clone()
        requested = torch.zeros(batch, query_count, 4, device=device)
        source_weights = torch.zeros(batch, query_count, proposal_count, device=device)
        query_parents = torch.zeros(batch, query_count, device=device, dtype=torch.long)
        attempted = torch.zeros(batch, query_count, device=device, dtype=torch.bool)
        for row, archive in enumerate(archives):
            if archive["states"].shape[0] < 2:
                continue
            trial = _particle_trials(
                archive["states"],
                archive["values"],
                archive["support"],
                archive["reach_states"],
                archive["reach_values"],
                iteration,
                config,
                generators[row],
            )
            trial_states, trial_support, bases, quality, reachability = trial
            merit = quality - config.goal_particle_reach_weight * (1.0 - reachability)
            details["pool_requested_states"][row, iteration] = trial_states
            details["pool_base_particles"][row, iteration] = bases
            details["pool_quality"][row, iteration] = quality
            details["pool_reachability"][row, iteration] = reachability
            details["pool_merit"][row, iteration] = merit
            selected = _select_high_region(
                trial_states,
                merit,
                archive["states"],
                goals_per_round,
                config.goal_particle_min_separation,
                config.goal_particle_elite_fraction,
            )
            for goal_id, pool_index in enumerate(selected):
                details["selected_pool_indices"][row, iteration, goal_id] = pool_index
                local_weights = trial_support[pool_index]
                selected_parents = _parent_variants(
                    clean[row], all_indices, local_weights, variants, config.path_min_variant_ade
                )
                for variant_id, parent in enumerate(selected_parents):
                    slot = goal_id * variants + variant_id
                    attempted[row, slot] = True
                    requested[row, slot] = trial_states[pool_index]
                    source_weights[row, slot] = local_weights
                    query_parents[row, slot] = parent
                    details["query_goal_ids"][row, iteration, slot] = goal_id
                    details["query_variant_ids"][row, iteration, slot] = variant_id
        geometry_valid = torch.zeros_like(attempted)
        shadow_valid_queries = torch.zeros_like(attempted)
        final_valid = torch.zeros_like(attempted)
        for row in range(batch):
            slots = attempted[row].nonzero(as_tuple=False).flatten()
            if not len(slots):
                continue
            completed = _complete_path_variants(
                clean[row],
                source_weights[row, slots],
                query_parents[row, slots],
                requested[row, slots, :2],
                config,
                output_dtype,
                ego_history[row],
            )
            (
                trajectory,
                valid,
                _full_valid,
                reasons,
                metrics,
                dynamics,
                _achieved_xy,
                achieved_weights,
            ) = completed
            population[row, slots] = trajectory
            achieved = _terminal_states(trajectory, config.trajectory_dt)
            shadow_valid, shadow_reasons, shadow_metrics, shadow_cost = _pseudo_shadow_metrics(
                trajectory, clean[row, query_parents[row, slots]], config.trajectory_dt, config
            )
            reach_components, reach_cost = _reach_cost(requested[row, slots], achieved, config)
            accepted = valid & shadow_valid & torch.isfinite(achieved).all(-1)
            geometry_valid[row, slots] = valid
            shadow_valid_queries[row, slots] = shadow_valid
            final_valid[row, slots] = accepted
            details["query_achieved_states"][row, iteration, slots] = achieved
            details["query_achieved_weights"][row, iteration, slots] = achieved_weights
            details["query_geometry_metrics"][row, iteration, slots] = metrics
            details["query_shadow_metrics"][row, iteration, slots] = shadow_metrics
            details["query_dynamics_cost"][row, iteration, slots] = dynamics
            details["query_reach_components"][row, iteration, slots] = reach_components
            details["query_reach_cost"][row, iteration, slots] = reach_cost
            details["query_shadow_cost"][row, iteration, slots] = shadow_cost
            details["query_rejection_bits"][row, iteration, slots] = reasons + (
                shadow_reasons << 10
            )
            for goal_id in range(goals_per_round):
                goal_slots = torch.arange(
                    goal_id * variants, (goal_id + 1) * variants, device=device
                )
                used = goal_slots[attempted[row, goal_slots]]
                if not len(used):
                    continue
                fraction = final_valid[row, used].float().mean()
                details["goal_feasible_fraction"][row, iteration, goal_id] = fraction
                archive = archives[row]
                archive["reach_states"] = torch.cat(
                    (archive["reach_states"], requested[row, used[0]][None])
                )
                archive["reach_values"] = torch.cat((archive["reach_values"], fraction.reshape(1)))
        details["query_trajectories"][:, iteration] = population
        details["query_requested_states"][:, iteration] = requested
        details["query_source_weights"][:, iteration] = source_weights
        details["query_parents"][:, iteration] = torch.where(
            attempted, query_parents, torch.full_like(query_parents, -1)
        )
        details["query_attempted"][:, iteration] = attempted
        details["query_geometry_valid"][:, iteration] = geometry_valid
        details["query_shadow_valid"][:, iteration] = shadow_valid_queries
        details["query_valid"][:, iteration] = final_valid
        details["generated_slots"] += attempted.sum(-1)
        details["completed_slots"] += final_valid.sum(-1)
        if bool(final_valid.any()):
            scored_population = torch.where(final_valid[..., None, None], population, fill[:, None])
            observed = score_fn(scored_population, final_valid)
            if not torch.is_tensor(observed) or observed.shape != (batch, query_count):
                raise ValueError("score_fn must return [B,goal-particle query count]")
            if observed.device != device:
                raise ValueError("score_fn returned scores on a different device")
            scorer_rounds += 1
            measured = final_valid & torch.isfinite(observed)
            raw = observed.float().masked_fill(~measured, -torch.inf)
            effective = (
                observed.float()
                - config.goal_particle_dynamics_weight
                * details["query_dynamics_cost"][:, iteration]
                - config.goal_particle_reach_weight * details["query_reach_cost"][:, iteration]
                - config.goal_particle_shadow_weight * details["query_shadow_cost"][:, iteration]
            ).masked_fill(~measured, -torch.inf)
            details["query_observed"][:, iteration] = measured
            details["query_raw_scores"][:, iteration] = raw
            details["query_effective_scores"][:, iteration] = effective
            details["scored_slots"] += measured.sum(-1)
            for row, archive in enumerate(archives):
                slots = measured[row].nonzero(as_tuple=False).flatten()
                if not len(slots):
                    continue
                archive["states"] = torch.cat(
                    (archive["states"], details["query_achieved_states"][row, iteration, slots])
                )
                archive["values"] = torch.cat((archive["values"], effective[row, slots]))
                archive["support"] = torch.cat(
                    (archive["support"], details["query_achieved_weights"][row, iteration, slots])
                )
                archive["reach_states"] = torch.cat(
                    (
                        archive["reach_states"],
                        details["query_achieved_states"][row, iteration, slots],
                    )
                )
                archive["reach_values"] = torch.cat(
                    (archive["reach_values"], torch.ones(len(slots), device=device))
                )
        snapshot(iteration + 1)
    details["scorer_rounds"].fill_(scorer_rounds)
    for row in range(batch):
        flat_effective = details["query_effective_scores"][row].flatten()
        flat_raw = details["query_raw_scores"][row].flatten()
        flat_trajectories = details["query_trajectories"][row].flatten(0, 1)
        flat_parents = details["query_parents"][row].flatten()
        flat_requested = details["query_requested_states"][row].flatten(0, 1)
        flat_achieved = details["query_achieved_states"][row].flatten(0, 1)
        chosen: list[int] = []
        for index in torch.argsort(flat_effective, descending=True, stable=True).tolist():
            if not bool(torch.isfinite(flat_effective[index])):
                continue
            if chosen:
                ade = torch.linalg.vector_norm(
                    flat_trajectories[chosen, :, :2].float()
                    - flat_trajectories[index, :, :2].float(),
                    dim=-1,
                ).mean(-1)
                if bool((ade <= 0.0001).any()):
                    continue
            chosen.append(index)
            if len(chosen) == shortlist:
                break
        if chosen:
            length = len(chosen)
            candidates[row, :length] = flat_trajectories[chosen]
            available[row, :length] = True
            parents[row, :length] = flat_parents[chosen]
            requested_output[row, :length] = flat_requested[chosen]
            achieved_output[row, :length] = flat_achieved[chosen]
            raw_output[row, :length] = flat_raw[chosen]
            effective_output[row, :length] = flat_effective[chosen]
            details["selected_query_indices"][row, :length] = torch.tensor(chosen, device=device)
    return GoalParticleResult(
        candidates=candidates,
        available=available,
        parents=parents,
        requested_states=requested_output,
        achieved_states=achieved_output,
        raw_scores=raw_output,
        effective_scores=effective_output,
        details=details,
    )
