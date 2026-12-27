"""DriveTTO policy comparisons with one shared model forward pass."""

import time
import numpy as np
import torch
from navsim.common.dataclasses import Trajectory
from .base import DriveTTOAgent
from .scorers import forward_capture
from .policies import VARIANTS, run_policy


class DriveTTOPolicyAgent(DriveTTOAgent):
    @torch.inference_mode()
    def predict_all(self, ai, policies=VARIANTS):
        clock = {}

        def timed(name, fn):
            torch.cuda.synchronize()
            start = time.perf_counter()
            v = fn()
            torch.cuda.synchronize()
            clock[name] = time.perf_counter() - start
            return v

        previous = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = True
            features = timed("cf_input_s", lambda: self._features(ai))
            captured = timed(
                "cf_model_goal_s",
                lambda: forward_capture(self.chainflow, self.endpoint, features, [ai.token]),
            )
            fallback, native, cn, ce, *_ = captured
            torch.backends.cudnn.allow_tf32 = False
            de = timed("dr_encoder_input_s", lambda: self.drivor.encode(self.drivor.features(ai)))
            dn = timed("dr_decoder_s", lambda: self.drivor.native(de)[0].cpu().numpy())
            dr_native = timed(
                "dr_native_score_s", lambda: dn[int(self.drivor.score(dn, de)[0][0].argmax())]
            )
            history = np.stack(
                [
                    np.concatenate(
                        [e.ego_pose, e.ego_velocity, e.ego_acceleration, e.driving_command]
                    )
                    for e in ai.ego_statuses
                    if e is not None
                ]
            ).astype(np.float32)
            results = dict(cf_native=native, dr_native=dr_native)
            cost = {}
            # Match the confirmation protocol without modifying the model input token.
            seed = getattr(self, "search_seed", 0)
            search_token = (f"cvpr-seed{seed}:" if seed else "") + ai.token
            for policy in policies:
                if policy in results:
                    continue
                results[policy], cost[policy] = run_policy(
                    self.drivor,
                    de,
                    self.cf_scorer,
                    ce,
                    fallback,
                    dn,
                    cn,
                    history,
                    search_token,
                    self.search_config,
                    policy,
                )
            if "baseline" in cost and getattr(self, "parity_check", False):
                # Copy-restored original formulas, no oracle/reference file.
                from copy import deepcopy
                from .search import (
                    initial_refinement,
                    candidate_pool,
                    control_search,
                    temporal_fusion,
                )

                cfg = deepcopy(self.search_config)
                cfg.control_iterations = 1
                initial, center = initial_refinement(self.drivor, de, fallback, dn, ai.token, cfg)
                pool = candidate_pool(
                    self.drivor, de, self.cf_scorer, ce, fallback, dn, cn, center, initial, cfg
                )
                control = control_search(
                    self.drivor,
                    de,
                    self.cf_scorer,
                    ce,
                    fallback,
                    dn,
                    cn,
                    center,
                    history,
                    ai.token,
                    cfg,
                )
                reference = temporal_fusion(
                    self.drivor, de, self.cf_scorer, ce, dn, cn, center, pool, control
                )
                assert np.array_equal(results["baseline"], reference)
            shared = sum(clock.values())
            main_search = next((c["search_s"] for c in cost.values()), 0.0)
            diagnostic = dict(
                timing=clock,
                variant_cost=cost,
                main_compute_s=shared + main_search,
                main_search_s=main_search,
                cf_native_compute_s=clock["cf_input_s"] + clock["cf_model_goal_s"],
                dr_native_compute_s=clock["dr_encoder_input_s"]
                + clock["dr_decoder_s"]
                + clock["dr_native_score_s"],
                cached_vlm=True,
                planning_weight_count=2,
                cf_native_time_includes_goal_search=True,
                copied_math_parity_max_abs=0 if getattr(self, "parity_check", False) else None,
            )
            assert all(p.shape == (8, 3) and np.isfinite(p).all() for p in results.values())
            return results, diagnostic
        finally:
            torch.backends.cudnn.allow_tf32 = previous

    def compute_trajectory(self, agent_input):
        result, self.last_diagnostic = self.predict_all(agent_input)
        return Trajectory(poses=result["baseline"])
