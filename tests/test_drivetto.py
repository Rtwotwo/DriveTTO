"""CPU checks for the released search operators. No dataset or checkpoints required."""

import numpy as np
import pytest
import torch

from drivetto.predict import load_agent, PROFILES
from navsim.agents.drivetto.endpoint import DriveTTOEndpointOptimizer
from navsim.agents.drivetto_navtest_pdms import search
from navsim.agents.drivetto_navtest_pdms.trajectory import (
    blend_profile,
    control_residual,
    paired_gain,
)
from navsim.agents.drivetto_navhard_epdms.tto.search.terminal import choose, VARIANTS


@pytest.fixture
def straight():
    x = np.zeros((8, 3), np.float32)
    x[:, 0] = np.arange(1, 9) * 2
    return x


@pytest.mark.parametrize("profile", PROFILES)
def test_agent(profile, monkeypatch):
    for key in ("CHAINFLOW_CKPT", "BACKBONE", "DRIVOR_V1", "DRIVOR_V2", "VLM", "VLM_CACHE"):
        monkeypatch.setenv("DRIVETTO_" + key, "unused")
    agent = load_agent(profile)
    assert agent.name().startswith("DriveTTO")
    assert set(agent.get_sensor_config().get_sensors_at_iteration(3)) == {
        "cam_f0",
        "cam_l0",
        "cam_r0",
        "cam_b0",
    }
    if profile == "navhard_epdms":
        assert agent.variant == "fixed_xy" and agent.terminal["centers"] == 16
        assert agent.anchor.seed == 2
        return
    cfg = DriveTTOEndpointOptimizer.from_mapping(agent.endpoint_config).config
    assert cfg.goal_particle_pool_size == 128 and cfg.goal_particle_rounds == 2
    assert cfg.goal_particle_neighbors == 8 and cfg.seed == 2
    assert agent.seed == 0
    if profile == "navtest_epdms":
        assert agent.policy == "tracking_consensus"


def test_heading_wrap(straight):
    a, b = straight.copy(), straight.copy()
    a[:, 2] = np.pi - 0.05
    b[:, 2] = -np.pi + 0.05
    np.testing.assert_allclose(np.abs(blend_profile(a, b, np.full(8, 0.5))[:, 2]), np.pi, atol=1e-6)


def test_control_bounds_and_identity(straight):
    hist = np.zeros((4, 11))
    hist[:, 3] = 4
    c = np.stack([np.zeros(8), np.full(8, 500.0), np.full(8, -500.0)])
    bank = control_residual(straight, c, hist)
    np.testing.assert_array_equal(bank[0], straight)
    assert np.max(np.linalg.norm((bank - straight)[:, :, :2], axis=-1)) <= 0.80001
    assert np.max(abs(bank[:, :, 2])) <= 0.06001


def test_paired_bank_keeps_the_other_slots(straight):
    original = np.tile(straight, (64, 1, 1))
    bank = np.stack([straight, straight + 1, straight - 2])

    class Score:
        def score(self, contexts, features):
            assert contexts.shape == (3, 64, 8, 3)
            np.testing.assert_array_equal(contexts[:, 1], bank)
            np.testing.assert_array_equal(contexts[:, 0], original[:3])
            np.testing.assert_array_equal(
                contexts[:, 2:], np.tile(original[None, 2:], (3, 1, 1, 1))
            )
            return (torch.tensor(contexts[:, :, 0, 0]),)

    np.testing.assert_array_equal(
        paired_gain(Score(), (), bank, straight, None, None, original), [0, 1, -2]
    )


def test_no_replacement_on_disagreement(monkeypatch, straight):
    def metrics(model, _, bank, native):
        return np.full(len(bank), model, dtype=np.float64), None

    monkeypatch.setattr(search, "paired_metrics", metrics)
    other = straight.copy()
    other[:, 1] = 0.3
    result = search.temporal_fusion(
        1,
        None,
        -1,
        None,
        None,
        None,
        straight,
        (straight, np.array([1, 0])),
        (other, np.array([0, 1])),
    )
    np.testing.assert_array_equal(result, straight)


def test_terminal_requires_four_contexts(straight):
    info = dict(
        valid=np.ones(3, bool),
        regions=np.arange(3).reshape(-1, 1),
        converged=np.ones(3, bool),
        families={name: [0, 1, 2] for name in VARIANTS},
    )
    gains = np.array([[0.0] * 4, [0.1, 0.2, 0.1, -0.01], [0.002] * 4])
    plan = np.stack([straight] * 3)

    def select():
        return choose(plan, gains, info, {"margin": 0.001}, {"region_quantile": 0.25})[0][
            "fixed_xy"
        ]

    assert select() == 2
    info["valid"][2] = False
    assert select() == 0
