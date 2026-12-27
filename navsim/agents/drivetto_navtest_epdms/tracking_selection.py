"""Ego-only execution prediction from observed state; never evaluates true PDM."""

import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from .dynamics.simulation.pdm_simulator import PDMSimulator
from .dynamics.utils.pdm_enums import StateIndex
from .risk_selection import _paired, SAFETY


def observed_state(history):
    # Current measured body-frame speed/acceleration plus causal heading differences.
    heading = np.unwrap(history[:, 2].astype(np.float64))
    yaw_rates = np.diff(heading) / 0.5
    yaw_rate = float(np.clip(yaw_rates[-1], -1.0, 1.0))
    yaw_accel = float(np.clip((yaw_rates[-1] - yaw_rates[-2]) / 0.5, -2.0, 2.0))
    velocity = history[-1, 3:5].astype(np.float64)
    acceleration = history[-1, 5:7].astype(np.float64)
    vehicle = get_pacifica_parameters()
    steering = (
        float(np.arctan(vehicle.wheel_base * yaw_rate / velocity[0])) if velocity[0] > 0.5 else 0.0
    )
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(0.0, 0.0, 0.0),
        rear_axle_velocity_2d=StateVector2D(*velocity),
        rear_axle_acceleration_2d=StateVector2D(*acceleration),
        tire_steering_angle=float(np.clip(steering, -0.6, 0.6)),
        time_point=TimePoint(0),
        vehicle_parameters=vehicle,
        angular_vel=yaw_rate,
        angular_accel=yaw_accel,
        tire_steering_rate=0.0,
    )


def rollout(bank, ego):
    # Pure ego plant/controller: no traffic, map, metric cache, pairing or score.
    t = np.arange(9, dtype=np.float64) * 0.5
    fine = np.arange(41, dtype=np.float64) * 0.1
    proposals = np.zeros((len(bank), 41, StateIndex.size()), np.float64)
    for i, poses in enumerate(bank):
        points = np.concatenate([np.zeros((1, 3)), poses.astype(np.float64)])
        points[:, 2] = np.unwrap(points[:, 2])
        for k in range(3):
            proposals[i, :, k] = np.interp(fine, t, points[:, k])
    # Fresh tracker each invocation prevents any cross-token mutable state.
    plant = PDMSimulator(TrajectorySampling(num_poses=40, interval_length=0.1))
    states = plant.simulate_proposals(proposals, ego)
    result = states[:, 5::5, :3].copy()
    result[..., 2] = np.arctan2(np.sin(result[..., 2]), np.cos(result[..., 2]))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite ego-only execution prediction")
    return result


def distance(a, b):
    position = np.linalg.norm(a[..., :2] - b[..., :2], axis=-1).mean(-1)
    angle = a[..., 2] - b[..., 2]
    heading = np.abs(np.arctan2(np.sin(angle), np.cos(angle))).mean(-1)
    return position + 2.0 * heading


def choose(drivor, te, cf, ce, tn, cn, center, initial, endpoint, original, dr_native, history):
    ego = observed_state(history)
    execution = rollout(center[None], ego)[0]
    delta = execution - center.astype(np.float64)
    delta[:, 2] = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
    t = np.arange(1, 9, dtype=np.float64) / 8.0
    taper = t * t * (3.0 - 2.0 * t)
    delta -= taper[:, None] * delta[-1]
    scale = min(
        1.0,
        0.8 / max(np.linalg.norm(delta[:, :2], axis=-1).max(), 1e-12),
        0.06 / max(np.abs(delta[:, 2]).max(), 1e-12),
    )
    delta *= scale
    bank, labels = [center.copy()], ["center"]
    for sign, name in [(1.0, "project"), (-1.0, "compensate")]:
        for alpha in [0.25, 0.5, 0.75, 1.0]:
            candidate = center.astype(np.float64) + sign * alpha * delta
            candidate[:, 2] = np.arctan2(np.sin(candidate[:, 2]), np.cos(candidate[:, 2]))
            candidate = candidate.astype(np.float32)
            candidate[-1] = center[-1]
            if all(np.max(np.abs(candidate - p)) > 1e-6 for p in bank):
                bank.append(candidate)
                labels.append(name + ":" + str(alpha))
    bank = np.asarray(bank, np.float32)
    executions = rollout(bank, ego)
    own_error = distance(executions, bank)
    target_error = distance(executions, center[None])
    own_reduction = (own_error[0] - own_error) / max(float(own_error[0]), 1e-6)
    target_reduction = (target_error[0] - target_error) / max(float(target_error[0]), 1e-6)
    shared = np.concatenate([cn[::2], tn[::2]])
    views = [
        _paired(drivor, te, bank, tn),
        _paired(drivor, te, bank, shared),
        _paired(cf, ce, bank, cn),
        _paired(cf, ce, bank, shared),
    ]
    gains = np.stack([x[0] for x in views])
    changes = np.stack([x[1] for x in views])
    safety = changes[..., SAFETY].min(axis=(0, 2))
    progress = changes[..., 2].min(0)
    min_gain = gains.min(0)
    result, records = {}, {}
    for name in ["tracking_consensus", "tracking_neutral", "tracking_compensate"]:
        reduction = target_reduction if name == "tracking_compensate" else own_reduction
        allowed = (safety >= -1e-4) & (progress >= -0.01) & (reduction >= 0.05)
        if name == "tracking_consensus":
            allowed &= min_gain >= 0.001
            objective = min_gain.copy()
        else:
            allowed &= min_gain >= -0.002
            objective = reduction + 0.1 * min_gain
        objective[~allowed] = -np.inf
        objective[0] = 0.0
        index = int(objective.argmax())
        result[name] = bank[index].copy()
        records[name] = dict(
            index=index,
            label=labels[index],
            accepted=index != 0,
            four_score_gains=gains[:, index].tolist(),
            min_predicted_safety_change=float(safety[index]),
            min_predicted_progress_change=float(progress[index]),
            self_tracking_error_m_proxy=float(own_error[index]),
            target_execution_error_m_proxy=float(target_error[index]),
            self_error_reduction=float(own_reduction[index]),
            target_error_reduction=float(target_reduction[index]),
        )
    return result, dict(
        candidates=len(bank),
        policies=records,
        estimated_yaw_rate=ego.dynamic_car_state.angular_velocity,
        baseline_self_tracking_error_m_proxy=float(own_error[0]),
        observed_state_only=True,
        ego_dynamics_only=True,
        no_environment_scoring=True,
        cross_token_state=False,
    )
