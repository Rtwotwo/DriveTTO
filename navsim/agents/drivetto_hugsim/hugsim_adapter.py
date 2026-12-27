"""Online HUGSIM adapter for the unchanged two-model DriveTTO PDMS operators."""

from collections import deque
import json
import math
import os
from pathlib import Path
import pickle
import random
import time
import traceback
import numpy as np
import torch
from omegaconf import OmegaConf
from navsim.common.dataclasses import AgentInput, EgoStatus, Cameras, Camera, Lidar
from navsim.agents.drivetto_navtest_pdms.base import DriveTTOAgent
from navsim.agents.drivetto_navtest_pdms.scorers import forward_capture
from navsim.agents.drivetto_navtest_pdms.search import (
    initial_refinement,
    candidate_pool,
    control_search,
    temporal_fusion,
)
from navsim.agents.drivetto_navtest_pdms.models.vlm.online_vlm_encoder import (
    OnlineVLMEncoder,
    build_vlm_pixel_values,
)
from navsim.agents.drivetto_hugsim.runtime_utils import atomic, ensure_fifo
from navsim.agents.drivetto_hugsim.navigation_command import encode_command, VERSION

POLICY = "DriveTTO-HUGSIM"
CAMERAS = [
    ("CAM_FRONT", "cam_f0"),
    ("CAM_FRONT_RIGHT", "cam_r0"),
    ("CAM_FRONT_LEFT", "cam_l0"),
    ("CAM_BACK", "cam_b0"),
]


def pose(info):
    p = np.asarray(info["ego_pos"], dtype=np.float64)
    return np.array([p[2], -p[0], -float(info["ego_rot"][1])])


class History:
    def __init__(self, episode):
        self.episode = episode
        self.states = deque()
        self.padding = 0

    def build(self, obs, info):
        t = float(info["timestamp"])
        current = pose(info)
        if self.states and t <= self.states[-1][0]:
            raise ValueError("Nonincreasing episode time")
        yaw = -float(info["ego_steer"])
        direction = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
        velocity = float(info["ego_velo"]) * direction
        accel = float(info["accelerate"]) * direction
        command = encode_command(info["command"])
        self.states.append((t, current, velocity, accel, int(info["command"]), command))
        while len(self.states) > 1 and self.states[1][0] < t - 2:
            self.states.popleft()
        c, s = np.cos(current[2]), np.sin(current[2])
        rot = np.array([[c, -s], [s, c]])
        egos = []
        self.padding = 0
        self.sampled_commands = []
        self.sampled_times = []
        for wanted in t + np.array([-1.5, -1.0, -0.5, 0.0]):
            choices = [x for x in self.states if x[0] <= wanted + 1e-7]
            value = choices[-1] if choices else self.states[0]
            if not choices:
                self.padding += 1
            elif abs(value[0] - wanted) > 1e-5:
                raise ValueError("Missing causal history sample")
            a = value[1][2] - current[2]
            local = np.r_[
                (value[1][:2] - current[:2]) @ rot, np.arctan2(np.sin(a), np.cos(a))
            ].astype(np.float32)
            egos.append(
                EgoStatus(
                    local,
                    np.asarray(value[2], np.float32),
                    np.asarray(value[3], np.float32),
                    value[5].copy(),
                )
            )
            self.sampled_commands.append(value[4])
            self.sampled_times.append(value[0])
        cams = Cameras(*[Camera() for _ in range(8)])
        for name, field in CAMERAS:
            spec = info["cam_params"][name]
            it = spec["intrinsic"]
            k = np.eye(3, dtype=np.float32)
            k[0, 0] = it["W"] / (2 * math.tan(it["fovx"] / 2))
            k[1, 1] = it["H"] / (2 * math.tan(it["fovy"] / 2))
            k[0, 2], k[1, 2] = it["cx"], it["cy"]
            # Exactly the baseline's calibration conversion.
            c2l = np.linalg.inv(np.asarray(spec["l2c"]))
            setattr(
                cams,
                field,
                Camera(
                    image=obs["rgb"][name],
                    intrinsics=k,
                    sensor2lidar_rotation=c2l[:3, :3],
                    sensor2lidar_translation=c2l[:3, 3],
                ),
            )
        empty = Cameras(*[Camera() for _ in range(8)])
        ai = AgentInput(
            egos,
            [empty, empty, empty, cams],
            [Lidar(np.zeros((6, 100), np.float32)) for _ in range(4)],
        )
        ai.log_name = self.episode
        ai.token = f"{self.episode}_{int(round(t * 1e6)):012d}"
        return ai


class OnlineDriveTTO(DriveTTOAgent):
    def __init__(self, vlm_checkpoint, **kwargs):
        super().__init__(**kwargs)
        self.vlm_checkpoint = str(vlm_checkpoint)

    def initialize(self):
        super().initialize()
        self.vlm = OnlineVLMEncoder(self.vlm_checkpoint, device=self.device)
        assert not any(p.requires_grad for p in self.chainflow.parameters())
        assert not any(p.requires_grad for p in self.drivor.model.parameters())
        assert not any(p.requires_grad for p in self.vlm.model.parameters())

    def _features(self, ai):
        features = self.feature_builder.compute_features(ai)
        pixels = build_vlm_pixel_values(ai.cameras[-1].cam_f0.image)
        self.last_vlm_command = ai.ego_statuses[-1].driving_command.tolist()
        hidden = self.vlm.encode(
            pixels,
            torch.tensor(np.stack([e.ego_pose for e in ai.ego_statuses]), dtype=torch.float32),
            torch.tensor(ai.ego_statuses[-1].driving_command, dtype=torch.float32),
        )
        if hidden.shape != (2800, 1536) or not torch.isfinite(hidden).all():
            raise ValueError("Invalid online VLM features")
        features["vlm_hidden_state"] = hidden
        features = {k: v.unsqueeze(0).to(self.device) for k, v in features.items()}
        features["scenario_token"] = [ai.token]
        return features

    @torch.inference_mode()
    def infer(self, ai, first=False):
        timings = {}
        previous = torch.backends.cudnn.allow_tf32

        def stage(name, fn):
            start = time.monotonic()
            value = fn()
            torch.cuda.synchronize()
            timings[name] = time.monotonic() - start
            return value

        try:
            torch.backends.cudnn.allow_tf32 = True
            cf_features = stage("online_vlm_features", lambda: self._features(ai))
            fallback, original, cn, ce, cf_error = stage(
                "chainflow_endpoint",
                lambda: forward_capture(self.chainflow, self.endpoint, cf_features, [ai.token]),
            )
            torch.backends.cudnn.allow_tf32 = False
            features = self.drivor.features(ai)
            te = stage("drivor_encode", lambda: self.drivor.encode(features))
            tn = stage("drivor_proposals", lambda: self.drivor.native(te)[0].cpu().numpy())
            score, _ = self.drivor.score(tn, te)
            native = tn[int(score[0].argmax())].copy()
            parity = None
            if first:
                pred = self.drivor.model(features)
                proposal_error = float(np.max(np.abs(pred["proposals"][0].cpu().numpy() - tn)))
                native_error = float(np.max(np.abs(pred["trajectory"][0].cpu().numpy() - native)))
                # Re-encoding can differ slightly by the operator route; reject material drift.
                if proposal_error > 1e-4 or native_error > 1e-4:
                    raise AssertionError(
                        f"DrivoR scorer wrapper/native mismatch: {proposal_error}, {native_error}"
                    )
                parity = dict(
                    proposal_max_abs=proposal_error,
                    native_max_abs=native_error,
                    chainflow_score_max_abs=cf_error,
                )
            history = np.stack(
                [
                    np.concatenate(
                        [e.ego_pose, e.ego_velocity, e.ego_acceleration, e.driving_command]
                    )
                    for e in ai.ego_statuses
                ]
            ).astype(np.float32)
            initial, center = stage(
                "geometry",
                lambda: initial_refinement(
                    self.drivor, te, fallback, tn, ai.token, self.search_config
                ),
            )
            pool = stage(
                "proposal_search",
                lambda: candidate_pool(
                    self.drivor,
                    te,
                    self.cf_scorer,
                    ce,
                    fallback,
                    tn,
                    cn,
                    center,
                    initial,
                    self.search_config,
                ),
            )
            control = stage(
                "control_search",
                lambda: control_search(
                    self.drivor,
                    te,
                    self.cf_scorer,
                    ce,
                    fallback,
                    tn,
                    cn,
                    center,
                    history,
                    ai.token,
                    self.search_config,
                ),
            )
            result = stage(
                "temporal_fusion",
                lambda: temporal_fusion(
                    self.drivor, te, self.cf_scorer, ce, tn, cn, center, pool, control
                ),
            )
            if result.shape != (8, 3) or not np.isfinite(result).all():
                raise ValueError("Invalid DriveTTO trajectory")
            return result, dict(
                stages_s=timings,
                cf_score_max_abs=cf_error,
                parity=parity,
                native_trajectory=native.tolist(),
                native_proposals=tn.shape[0],
                chainflow_proposals=cn.shape[0],
                proposal_gains=np.asarray(pool[1]).tolist(),
                control_gains=np.asarray(control[1]).tolist(),
                max_delta_native_xy=float(
                    np.linalg.norm(result[:, :2] - native[:, :2], axis=1).max()
                ),
            )
        finally:
            torch.backends.cudnn.allow_tf32 = previous


def simulator_plan(trajectory):
    """Map NAVSIM longitudinal/lateral coordinates to HUGSIM's right/forward plane."""
    plan = trajectory[:, [1, 0]].copy()
    plan[:, 0] *= -1
    return plan


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    status = dict(
        state="loading",
        policy=POLICY,
        frames=0,
        inferences=0,
        online_vlm=True,
        asset_sha256=args.asset_hashes,
        matches_reference_assets=args.matching_assets,
        missing_keys=[],
        unexpected_keys=[],
        pid=os.getpid(),
        simulation_seed=2,
        inference_interval_seconds=0.25,
        started=time.time(),
        torch_version=torch.__version__,
    )

    def update(state):
        status.update(state=state, updated=time.time())
        atomic(out / "adapter_status.json", status)

    update("loading")
    try:
        random.seed(2)
        np.random.seed(2)
        torch.manual_seed(2)
        torch.cuda.manual_seed_all(2)
        cfg = OmegaConf.load(args.config)
        cfg.pop("_target_", None)
        # Existing search operators access DictConfig attributes (e.g. local_iterations).
        agent = OnlineDriveTTO(**cfg)
        agent.initialize()
        status["model_initialization_seed"] = agent.seed
        public_config = OmegaConf.to_container(cfg, resolve=False)
        for key in (
            "chainflow_checkpoint",
            "drivor_checkpoint",
            "backbone_checkpoint",
            "vlm_checkpoint",
        ):
            public_config.pop(key, None)
        OmegaConf.save(OmegaConf.create(public_config), out / "effective_search_config.yaml")
        history = History(out.parent.name + "_" + out.name)
        for name in ["obs_pipe", "plan_pipe"]:
            ensure_fifo(out / name)
        update("ready")
        with torch.inference_mode(), (out / "adapter_frames.jsonl").open("x") as trace:
            while True:
                with (out / "obs_pipe").open("rb") as pipe:
                    payload = pipe.read()
                if not payload:
                    raise RuntimeError("Empty pipe before Done")
                raw = pickle.loads(payload)
                if isinstance(raw, str) and raw == "Done":
                    if not status["frames"]:
                        raise RuntimeError("Empty episode")
                    update("complete")
                    print("DRIVETTO_COMPLETE", status["frames"], flush=True)
                    return
                obs, info = raw
                ai = history.build(obs, info)
                first = status["frames"] == 0
                begin = time.monotonic()
                traj, diagnostics = agent.infer(ai, first=first)
                plan = simulator_plan(traj)
                with (out / "plan_pipe").open("wb") as pipe:
                    pipe.write(pickle.dumps(plan))
                trace.write(
                    json.dumps(
                        dict(
                            frame=status["frames"],
                            timestamp=float(info["timestamp"]),
                            ego_speed=float(info["ego_velo"]),
                            navigation=dict(
                                version=VERSION,
                                raw_command=int(info["command"]),
                                sampled_raw_commands=history.sampled_commands,
                                sampled_timestamps=history.sampled_times,
                                sampled_one_hot=[
                                    e.driving_command.tolist() for e in ai.ego_statuses
                                ],
                                current_one_hot=ai.ego_statuses[-1].driving_command.tolist(),
                                vlm_command=agent.last_vlm_command,
                            ),
                            padded_history=history.padding,
                            trajectory=traj.tolist(),
                            forward_seconds=time.monotonic() - begin,
                            **diagnostics,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                trace.flush()
                status["frames"] += 1
                status["inferences"] += 1
                update("running")
                if first or status["frames"] % 10 == 0:
                    print(
                        "DRIVETTO_FORWARD",
                        status["frames"],
                        round(time.monotonic() - begin, 3),
                        flush=True,
                    )
    except BaseException:
        (out / "adapter_failure.txt").write_text(traceback.format_exc())
        update("failed")
        raise
