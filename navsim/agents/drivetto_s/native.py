"""Planner-specific native ranking, winner checks and NAVSIM resampling."""

import numpy as np

PLANNERS = ("ZTRS", "GTRS", "Hydra-MDP", "iPad", "RAP-DINO", "DrivoR")


def navsim_sample_trajectory(trajectory, interval_s):
    poses = np.asarray(trajectory, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError(f"Expected native [T,3] trajectory, got {poses.shape}")
    target_times = np.arange(1, 9, dtype=np.float64) * 0.5
    source_times = np.arange(1, len(poses) + 1, dtype=np.float64) * float(interval_s)
    if source_times[-1] + 1e-8 < 4.0:
        raise ValueError(f"Native planner horizon too short: {source_times[-1]}")
    return np.column_stack(
        [
            np.interp(target_times, source_times, poses[:, 0]),
            np.interp(target_times, source_times, poses[:, 1]),
            np.interp(target_times, source_times, np.unwrap(poses[:, 2])),
        ]
    ).astype(np.float32)


def native_rank_scores(model, prediction, planner):
    if model in ("iPad", "RAP-DINO"):
        scores = prediction["pdm_score"]
        return scores[0].reshape(-1) if scores.ndim == 2 else scores.reshape(-1)
    if model == "ZTRS":
        scores = (
            0.05 * prediction["rl"].softmax(-1).log()
            + 0.5 * prediction["traffic_light_compliance"].sigmoid().log()
            + 0.5 * prediction["no_at_fault_collisions"].sigmoid().log()
            + 0.5 * prediction["drivable_area_compliance"].sigmoid().log()
            + 0.5 * prediction["driving_direction_compliance"].sigmoid().log()
            + 8.0
            * (
                5 * prediction["time_to_collision_within_bound"].sigmoid()
                + 5 * prediction["ego_progress"].sigmoid()
                + 5 * prediction["lane_keeping"].sigmoid()
            ).log()
        )
        top_k = int(getattr(planner._config, "top_k", 0))
        if top_k > 0:
            top_indices = scores.topk(k=top_k, dim=-1).indices
            selected = prediction["rl_topk"].gather(1, top_indices)
            addition = scores.new_zeros(scores.shape)
            addition.scatter_add_(1, top_indices, 0.01 * selected.softmax(-1).log())
            scores = scores + addition
        return scores.reshape(-1)
    scores = (
        0.03 * prediction["imi"].softmax(-1).log()
        + 0.1 * prediction["traffic_light_compliance"].sigmoid().log()
        + 0.1 * prediction["no_at_fault_collisions"].sigmoid().log()
        + 0.9 * prediction["drivable_area_compliance"].sigmoid().log()
        + 0.2 * prediction["driving_direction_compliance"].sigmoid().log()
        + 6.0
        * (
            7 * prediction["time_to_collision_within_bound"].sigmoid()
            + 7 * prediction["ego_progress"].sigmoid()
            + 3 * prediction["lane_keeping"].sigmoid()
        ).log()
    )
    return scores.reshape(-1)


def native_pool(model, prediction, planner):
    """Read one external planner forward pass and retain its official winner."""
    if model not in PLANNERS[:-1]:
        raise ValueError("Use DrivoR.native for DrivoR or select a supported external planner")
    if prediction["trajectory"].ndim == 3 and prediction["trajectory"].shape[0] != 1:
        raise ValueError("Expected one scene at a time")
    import torch

    scores = native_rank_scores(model, prediction, planner)
    bank = (
        prediction["proposals"] if model in ("iPad", "RAP-DINO") else prediction["trajectory_vocab"]
    )
    if bank.ndim == 4:
        bank = bank[0]
    assert bank.ndim == 3 and bank.shape[-1] == 3, (model, tuple(bank.shape))
    scores = scores.reshape(-1)
    assert len(scores) == len(bank) and len(bank) >= 64, (model, len(scores), tuple(bank.shape))
    # Upstream ZTRS/GTRS computes log(sigmoid(logit)); saturated probabilities
    # can legitimately yield -inf for losing vocabulary entries. Preserve the
    # upstream ordering, but reject NaN/+inf and verify the official winner.
    if bool(torch.isnan(scores).any()) or bool(torch.isposinf(scores).any()):
        raise ValueError(f"NaN/+inf in native ranking for {model}")
    native_index = (
        int(prediction["selected_indices"].reshape(-1)[0].item())
        if "selected_indices" in prediction
        else int(scores.argmax().item())
    )
    if int(scores.argmax().item()) != native_index:
        raise ValueError(
            f"{model} reconstructed score argmax differs from official native selection"
        )
    top = scores.topk(64, sorted=True).indices
    if not bool((top == native_index).any()):
        top[-1] = native_index
    order = top.detach().cpu().numpy().astype(np.int64)
    raw = bank[top].detach().cpu().numpy()
    sampling = getattr(planner, "_trajectory_sampling", None)
    if sampling is None:
        sampling = planner._config.trajectory_sampling
    interval = float(sampling.interval_length)
    pool = np.stack([navsim_sample_trajectory(candidate, interval) for candidate in raw])
    raw_native = prediction["trajectory"]
    if raw_native.ndim == 3:
        raw_native = raw_native[0]
    native = navsim_sample_trajectory(raw_native.detach().cpu().numpy(), interval)
    slots = np.flatnonzero(order == native_index)
    assert len(slots) == 1, (model, native_index, order[:8])
    anchor = pool[int(slots[0])].copy()
    anchor_error = float(np.max(np.abs(anchor - native)))
    if anchor_error > 2e-4:
        raise ValueError(f"{model} native winner absent from native top-64 pool: {anchor_error}")
    return (
        pool,
        anchor,
        order,
        int(slots[0]),
        anchor_error,
        int(torch.isfinite(scores).sum().item()),
        int(torch.isneginf(scores).sum().item()),
    )
