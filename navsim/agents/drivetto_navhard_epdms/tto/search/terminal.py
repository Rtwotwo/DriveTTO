"""Endpoint-constrained control residuals and a local-region selection ablation."""

import hashlib
import numpy as np
import torch
from navsim.agents.drivetto_navhard_epdms.tto.selection.bounded import geometry

VARIANTS = (
    "baseline",
    "free_control",
    "fixed_xy",
    "fixed_pose",
    "expanded_control",
    "robust_region",
)


def wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def make_bank(model, incumbent, root, speed, token, device, guard, settings):
    """Same sixteen proposals before/after projection; probes never use future data."""
    dtype = torch.float64
    base = torch.as_tensor(incumbent, device=device, dtype=dtype)
    v0 = torch.tensor([speed], device=device, dtype=dtype)
    u0 = model._clamp_controls(model._proposals_to_controls(base[None, None], v0, 0.5))
    rollout0, _ = model._bicycle_rollout(u0, v0, 0.5)
    t = torch.linspace(0, 3, 8, device=device, dtype=dtype)
    basis = (1 - (t[:, None] - torch.arange(4, device=device, dtype=dtype)).abs()).clamp_min(0)
    scale = torch.tensor(settings["control_scale"], device=device, dtype=dtype)

    def decode(z):
        du = torch.einsum("tk,nkc->ntc", basis, z.reshape(-1, 4, 2)) * scale
        controls = model._clamp_controls(u0 + du[None])
        rollout, _ = model._bicycle_rollout(controls, v0, 0.5)
        return rollout[0], controls[0]

    def project(z, goal, dims):
        z = z.clone()
        eye = torch.eye(8, device=device, dtype=dtype)
        state_scale = torch.tensor([1.0, 1.0, 0.1], device=device, dtype=dtype)[list(dims)]

        def residual(state, target):
            delta = state - target
            delta = torch.cat((delta[..., :2], wrap(delta[..., 2:3])), -1)
            return delta[..., list(dims)] / state_scale

        for _ in range(settings["projection_iterations"]):
            state = decode(z)[0][:, -1]
            err = residual(state, goal)
            fd = z[:, None] + settings["finite_difference"] * eye
            probe = decode(fd.reshape(-1, 8))[0][:, -1].reshape(len(z), 8, 3)
            jac = (residual(probe, state[:, None]) / settings["finite_difference"]).transpose(
                -1, -2
            )
            system = jac @ jac.transpose(-1, -2) + settings["projection_ridge"] * torch.eye(
                len(dims), device=device, dtype=dtype
            )
            step = (jac.transpose(-1, -2) @ torch.linalg.solve(system, err[..., None])).squeeze(-1)
            step = step.clamp(-2, 2)
            best = z
            cost = err.square().sum(-1)
            for fraction in (1.0, 0.5):
                trial = z - fraction * step
                trial_cost = residual(decode(trial)[0][:, -1], goal).square().sum(-1)
                good = trial_cost < cost
                best = torch.where(good[:, None], trial, best)
                cost = torch.minimum(cost, trial_cost)
            z = best
        final = decode(z)[0][:, -1]
        error = residual(final, goal).abs().max(-1).values
        return z, error

    seed = int(hashlib.sha256(("terminal-search:" + token).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    half = rng.standard_normal((settings["centers"] // 2, 8)).clip(-2, 2)
    z = torch.tensor(np.concatenate((half, -half)), device=device, dtype=dtype)
    target = rollout0[0, 0, -1].expand(len(z), -1)
    fixed_xy, err_xy = project(z, target, (0, 1))
    fixed_pose, err_pose = project(z, target, (0, 1, 2))
    centers = torch.cat((torch.zeros_like(z[:1]), z))
    center_states = decode(centers)[0][:, -1]
    heading = center_states[:, 2]
    tangent = torch.stack((heading.cos(), heading.sin()), -1)
    normal = torch.stack((-heading.sin(), heading.cos()), -1)
    offsets = torch.stack((tangent, -tangent, normal, -normal), 1) * settings["probe_radius"]
    probe_targets = center_states[:, None].expand(-1, 4, -1).clone()
    probe_targets[..., :2] += offsets
    probes, err_probe = project(
        centers[:, None].expand(-1, 4, -1).reshape(-1, 8), probe_targets.reshape(-1, 3), (0, 1)
    )
    all_z = torch.cat((centers, fixed_xy, fixed_pose, probes))
    rollout, controls = decode(all_z)
    delta = rollout - rollout0[0, 0]
    delta[..., 2] = wrap(delta[..., 2])
    bank = (base[None] + delta).cpu().numpy().astype(np.float32)
    bank[0] = incumbent.copy()
    n = len(z)
    xy_ids = np.arange(n + 1, 2 * n + 1)
    pose_ids = np.arange(2 * n + 1, 3 * n + 1)
    converged = np.ones(len(bank), bool)
    converged[xy_ids] = err_xy.cpu().numpy() <= settings["projection_tolerance"]
    converged[pose_ids] = err_pose.cpu().numpy() <= settings["projection_tolerance"]
    probe_start = 3 * n + 1
    converged[probe_start:] = err_probe.cpu().numpy() <= settings["projection_tolerance"]
    # Only erase sub-tolerance floating-point residuals, never repair large endpoint errors.
    bank[xy_ids[converged[xy_ids]], -1, :2] = incumbent[-1, :2]
    bank[pose_ids[converged[pose_ids]], -1] = incumbent[-1]
    xy, yaw = geometry(bank, incumbent)
    rxy, ryaw = geometry(bank, root)
    valid = (
        converged
        & (xy <= guard["max_xy"])
        & (yaw <= guard["max_yaw"])
        & (rxy <= guard["max_xy"])
        & (ryaw <= guard["max_yaw"])
    )
    valid[0] = True
    regions = [
        [i] + list(range(probe_start + 4 * i, probe_start + 4 * i + 4)) for i in range(n + 1)
    ]
    families = {
        "baseline": [0],
        "free_control": list(range(n + 1)),
        "fixed_xy": [0] + xy_ids.tolist(),
        "fixed_pose": [0] + pose_ids.tolist(),
        "expanded_control": list(range(n + 1)) + list(range(probe_start, len(bank))),
        "robust_region": list(range(n + 1)),
    }
    info = {
        "seed": seed,
        "regions": regions,
        "families": families,
        "valid": valid,
        "converged": converged,
        "projection_errors": {
            "xy": err_xy.cpu().numpy(),
            "pose": err_pose.cpu().numpy(),
            "probes": err_probe.cpu().numpy(),
        },
        "xy": xy,
        "yaw": yaw,
        "root_xy": rxy,
        "root_yaw": ryaw,
    }
    assert np.isfinite(bank).all() and np.array_equal(bank[0], incumbent)
    assert np.array_equal(
        bank[xy_ids[valid[xy_ids]], -1, :2],
        np.broadcast_to(incumbent[-1, :2], (sum(valid[xy_ids]), 2)),
    )
    return bank, info


def choose(bank, gains, info, guard, settings):
    q = gains.reshape(len(bank), 4)
    minimum = q.min(-1)
    eligible = info["valid"] & (minimum >= guard["margin"])
    selected = {}
    robust = np.quantile(q[np.asarray(info["regions"])], settings["region_quantile"], axis=1)
    robust = robust - robust[0]
    for name in VARIANTS:
        values = np.full(len(bank), -np.inf)
        values[0] = 0.0
        for i in info["families"][name]:
            if not eligible[i]:
                continue
            value = minimum[i]
            if name == "robust_region":
                if (
                    not info["converged"][info["regions"][0]].all()
                    or not info["converged"][info["regions"][i]].all()
                ):
                    continue
                value = robust[i].min()
                if value < guard["margin"]:
                    continue
            values[i] = value
        selected[name] = int(np.argmax(values))
    return selected, robust
