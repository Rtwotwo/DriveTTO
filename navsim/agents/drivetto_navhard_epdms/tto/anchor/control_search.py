"""DriveTTO shooting controls adapted from ToAD, with a second-pass anchor."""

import torch


def cem_with_controls(
    self,
    proposals: torch.Tensor,
    scene_features: torch.Tensor,
    ego_token: torch.Tensor,
    ego_status_raw: torch.Tensor,
    init_traj: torch.Tensor = None,
    init_controls: torch.Tensor = None,
):
    """Cross-Entropy Method in (lon-accel, yaw-rate) control space.

    Trajectories are produced by a kinematic-bicycle rollout, so all
    candidates are smooth by construction. The cost combines:
        * scorer pdm (collisions / drivable / ttc / progress / comfort head)
          evaluated on the rolled-out trajectory,
        * a closed-form comfort cost over (past history + future), which
          captures both `comfort` and `history_comfort`,
        * an anchor cost that pulls toward the argmax-proposal's controls
          to prevent CEM from drifting into out-of-distribution regions
          where the scorer over-estimates pdm.

    The final trajectory returned is the **converged Gaussian mean** —
    not the highest-scoring random sample. The mean is a smooth function
    of the input scene, which keeps consecutive frames consistent and
    protects `two_frame_extended_comfort`.
    """
    cfg = self._config
    dt = getattr(cfg, "cem_dt", 0.5)
    num_iterations = getattr(cfg, "cem_num_iterations", 5)
    num_samples = getattr(cfg, "cem_num_samples", proposals.shape[1])
    num_elites = getattr(cfg, "cem_num_elites", None)
    if num_elites is None:
        num_elites = max(num_samples // 8, 1)
    alpha = getattr(cfg, "cem_alpha", 1.0)

    std_floor_a = getattr(cfg, "cem_std_floor_a", 0.1)  # [m/s^2]
    std_floor_omega = getattr(cfg, "cem_std_floor_omega", 0.025)  # [rad/s]
    comfort_weight = getattr(cfg, "cem_comfort_weight", 0.05)
    anchor_weight = getattr(cfg, "cem_anchor_weight", 0.5)
    init_std_scale = getattr(cfg, "cem_init_std_scale", 0.5)

    B = proposals.shape[0]
    P = self.poses_num
    device = proposals.device
    dtype = proposals.dtype

    init_speed = ego_status_raw[:, -1, 3]
    past_a, past_omega = self._past_boundary(ego_status_raw, dt)

    # Inverse-kinematics seeding from proposals.
    controls_init = self._proposals_to_controls(proposals, init_speed, dt)  # (B, N_p, P, 2)
    flat_init = controls_init.reshape(B, controls_init.shape[1], P * 2)

    # Anchor: argmax-proposal's controls. CEM is an L2-regularized refinement of this.
    if init_traj is not None:
        anchor_ctrl = self._proposals_to_controls(init_traj.unsqueeze(1), init_speed, dt)
        anchor_flat = anchor_ctrl.reshape(B, P * 2)
    else:
        anchor_flat = flat_init.mean(dim=1)

    if init_controls is not None:
        anchor_flat = init_controls.reshape(B, P * 2)
    mean = anchor_flat.clone()
    std = flat_init.std(dim=1, unbiased=False) * init_std_scale
    floor = torch.tensor([std_floor_a, std_floor_omega], device=device, dtype=dtype).repeat(P)
    std = torch.maximum(std, floor.unsqueeze(0))

    for _ in range(num_iterations):
        eps = torch.randn(B, num_samples, P * 2, device=device, dtype=dtype)
        sampled_flat = mean.unsqueeze(1) + eps * std.unsqueeze(1)
        controls = self._clamp_controls(sampled_flat.reshape(B, num_samples, P, 2))

        traj, speeds = self._bicycle_rollout(controls, init_speed, dt)
        scorer_score = self._score_trajectories(traj, scene_features, ego_token)
        comfort_cost = self._direct_comfort_cost(controls, speeds, past_a, past_omega, dt)
        ctrl_flat = controls.reshape(B, num_samples, P * 2)
        anchor_cost = ((ctrl_flat - anchor_flat.unsqueeze(1)) ** 2).mean(-1)
        score = scorer_score - comfort_weight * comfort_cost - anchor_weight * anchor_cost

        # Refit Gaussian to elites (in clamped-control space).
        _, elite_idx = torch.topk(score, num_elites, dim=1)
        elite = torch.gather(ctrl_flat, 1, elite_idx.unsqueeze(-1).expand(-1, -1, P * 2))
        new_mean = elite.mean(dim=1)
        if num_elites > 1:
            new_std = torch.maximum(elite.std(dim=1, unbiased=False), floor.unsqueeze(0))
        else:
            new_std = std
        mean = alpha * new_mean + (1 - alpha) * mean
        std = alpha * new_std + (1 - alpha) * std

    # Final output: converged Gaussian mean — deterministic given inputs.
    ctrl_mean = self._clamp_controls(mean.reshape(B, 1, P, 2))
    traj_mean, sp_mean = self._bicycle_rollout(ctrl_mean, init_speed, dt)
    sc_mean = self._score_trajectories(traj_mean, scene_features, ego_token).squeeze(1)
    cf_mean = self._direct_comfort_cost(ctrl_mean, sp_mean, past_a, past_omega, dt).squeeze(1)
    final_score = sc_mean - comfort_weight * cf_mean
    return traj_mean.squeeze(1), final_score, ctrl_mean.squeeze(1)
