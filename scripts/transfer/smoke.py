"""Synthetic CPU tests for all six DriveTTO-S inputs. No checkpoints or metrics."""

from types import SimpleNamespace
import numpy as np
import torch

from navsim.agents.drivetto_s import PLANNERS, plan
from navsim.agents.drivetto_s.scorer import FIELDS


class FixtureScorer:
    """A deterministic test function over lateral offsets."""

    def __init__(self, split):
        self.split = split

    def features(self, data):
        return data

    def encode(self, data):
        return (torch.zeros(1, 1, 1), torch.zeros(1, 1, 1))

    def native(self, encoded):
        return fixture_pool()[None]

    def score(self, proposals, encoded):
        bank = torch.as_tensor(proposals, dtype=torch.float32)
        if bank.ndim == 3:
            bank = bank[None]
        assert bank.shape[0] == encoded[0].shape[0]
        scores = -(bank[:, :, :, 1] - 0.27).square().mean(-1)
        return scores, scores.sigmoid()[..., None].expand(-1, -1, 6)


def fixture_pool():
    t = torch.arange(1, 9) * 0.5
    paths = torch.zeros(64, 8, 3)
    paths[:, :, 0] = t * 4
    paths[:, :, 1] = torch.linspace(-1.5, 1.5, 64)[:, None] * (t / 4).square()
    return paths


class FixturePlanner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self._config = SimpleNamespace(
            trajectory_sampling=SimpleNamespace(interval_length=0.5), top_k=8
        )
        self.eval()

    def get_feature_builders(self):
        return ()

    def forward(self, features):
        v = torch.linspace(-1, 1, 64)[None]
        pool = fixture_pool()
        heads = {k: v for k in (*FIELDS, "traffic_light_compliance", "lane_keeping")}
        return dict(
            **heads,
            rl=v,
            rl_topk=v,
            imi=v,
            pdm_score=v,
            selected_indices=torch.tensor([63]),
            proposals=pool[None],
            trajectory_vocab=pool[None],
            trajectory=pool[-1:],
        )


def source(*, split, planner_name):
    states = [
        SimpleNamespace(
            ego_pose=np.array([x, 0, 0]),
            ego_velocity=np.array([4, 0]),
            ego_acceleration=np.zeros(2),
            driving_command=np.array([0, 1, 0]),
        )
        for x in (-6, -4, -2, 0)
    ]
    data = SimpleNamespace(token="synthetic-scene", ego_statuses=states)
    return (
        None if planner_name == "DrivoR" else FixturePlanner(),
        FixtureScorer(split),
        [(data.token, data, data)],
    )


def check():
    torch.set_num_threads(1)
    for name in PLANNERS:
        planner, scorer, rows = source(split="navtest", planner_name=name)
        token, obs, context = rows[0]
        args = dict(
            token=token,
            planner_name=name,
            planner=planner,
            planner_input=obs,
            scorer=scorer,
            scorer_input=context,
        )
        native, result, stats = plan(**args)
        again = plan(**args)[1]
        assert result.shape == (8, 3) and np.isfinite(result).all()
        np.testing.assert_array_equal(result, again)
        if name != "DrivoR":
            np.testing.assert_array_equal(native, fixture_pool()[-1].numpy())
            assert not np.array_equal(result, native)
        assert stats["scorer_calls"] > 0
        print(name, "OK", stats)


if __name__ == "__main__":
    check()
