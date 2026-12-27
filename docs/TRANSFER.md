# DriveTTO-S · Transfer across six planners

[Paper, Table 1](https://arxiv.org/abs/2611.29205) · [Transfer code](../navsim/agents/drivetto_s/) · [Runner](../scripts/transfer/run.py)

DriveTTO-S starts from the target planner's native trajectory and 64 proposals.
One frozen DrivoR scores both search roles against that same bank. The scorer is
NAV1 on Navtest and NAV2 on Navhard. This configuration needs no second planner
or ChainFlow checkpoint. The dual-scorer DriveTTO benchmark results use separate
configurations.

| Native planner | Navtest native PDMS | + DriveTTO-S | Navhard native EPDMS | + DriveTTO-S |
| --- | ---: | ---: | ---: | ---: |
| ZTRS | 87.13 | 91.02 | 46.17 | 51.49 |
| GTRS | 90.93 | 93.52 | 43.87 | 49.43 |
| Hydra-MDP | 90.83 | 93.46 | 41.17 | 47.63 |
| iPad | 91.79 | 94.23 | 36.84 | 47.82 |
| RAP-DINO | 93.82 | 94.57 | 38.62 | 52.55 |
| DrivoR | 94.54 | 94.87 | 54.56 | 56.23 |

These are paper results from 12,146 Navtest scenes and 5,912 Navhard entries
across two stages. The smoke tests below exercise the implementation with
synthetic data. Reproducing scores requires the matching external checkpoints,
NAVSIM inputs and official evaluators.

## Run the CPU tests

Use Python 3.9 or newer, PyTorch and NumPy from the repository root. The tests exercise
each native input interface, check the selected trajectory and repeat inference
to check determinism. The second command tests the runner with a one-scene fixture.

~~~bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/transfer/smoke.py
python scripts/transfer/run.py --planner DrivoR --split navhard \
  --source scripts.transfer.smoke:source --output test-transfer.npz
~~~

## Run DrivoR on Navtest

Supply the two reference files for DrivoR v1 and its DINOv2 backbone as described in [Data and weights](DATA_PREPARATION.md). This command uses observed Navtest data and does not require a ChainFlow checkpoint.

~~~bash
source scripts/environment.sh
python scripts/transfer/navtest_drivor.py --limit 1 --output outputs/drivetto_s.pkl
python -m drivetto.evaluate_pdms --allow-subset --submission outputs/drivetto_s.pkl --output outputs/drivetto_s.csv
~~~

Remove the limit to process the full split. The other five planners use the upstream implementations linked in [Third-party acknowledgements](../THIRD_PARTY.md).

## Use a NAVSIM observation

Prepare a frozen native planner and a matching camera-only DrivoR model with
its feature builder. Supply the correct checkpoint for the requested split.
Each model should receive its own sensor selection for the same scene token.
The adapter accepts initialized modules so that upstream planners can keep
their own checkpoint loaders and dependency versions.

~~~python
from navsim.agents.drivetto_s import FrozenDrivoR, plan

scorer = FrozenDrivoR(
    split="navtest",
    model=drivor_model.eval().requires_grad_(False),
    builder=drivor_feature_builder,
)
native, optimized, diagnostics = plan(
    token=scene_token,
    planner_name="ZTRS",
    planner=ztrs_agent.eval().requires_grad_(False),
    planner_input=native_input,
    scorer=scorer,
    scorer_input=drivor_input,
)
~~~

- For DrivoR, set `planner_name="DrivoR"`, pass `planner=None` and supply the DrivoR input in both input fields. Its decoder emits 64 proposals in native order.
- ZTRS, GTRS and Hydra-MDP use `trajectory_vocab` and the corresponding ranking heads. For ZTRS, retain the upstream `top_k` setting and `rl_topk` output when enabled. iPad and RAP-DINO return `proposals` and `pdm_score`. Use the released RAP-DINO inference settings with `progress=0.0` and `batch_size=0` on its internal model.
- The five external adapters read `trajectory`, retain the top 64 candidates, resample positions and unwrapped yaw at 0.5 s intervals through 4 s, and verify agreement with the native winner to a maximum absolute difference of `2e-4`.
- Use one observation per call. The paper uses four ego states at 0.5 s intervals. Each state concatenates the ego pose, velocity, acceleration and driving command. Both outputs are ego-relative float32 arrays with shape `[8, 3]` in meters and radians.

### Run a sequence

Implement a trusted local factory with signature `source(*, split, planner_name)`
that returns `(planner, scorer, observations)`. The iterable yields one
`(token, planner_input, scorer_input)` tuple per scene. Supply the dataset reader
and frozen modules in your factory. The included synthetic factory demonstrates
this interface.

~~~bash
python scripts/transfer/run.py --planner ZTRS --split navtest \
  --source my_navsim_loader:source --output ztrs-navtest.npz
~~~

The runner saves `tokens`, `native`, `drivetto_s`, `split` and `planner` in a
new NumPy archive. Each trajectory array has shape `[N, 8, 3]`. The output is
an intermediate prediction file. Use the tokens to join trajectories to the
matching official NAVSIM evaluation pipeline. Neither metric caches nor future
labels enter the optimizer. External model repositories, weights, datasets and
the benchmark evaluator are outside this module.

## Run only the optimizer

If the native bank and the DrivoR encoding are already available, call
`optimize(token=token, native=pool, anchor=winner, history=history, scorer=scorer, encoded=encoded)`
from `navsim.agents.drivetto_s`. It returns the optimized trajectory and diagnostics.
Use the original native ordering, the exact winner in the bank and the original
token. The token determines sampling. The encoding is a pair of ego and scene
tensors with batch dimension one. The scorer returns a scalar score and six
component probabilities per candidate, ordered as collision avoidance, drivable
area compliance, ego progress, time to collision, comfort and direction compliance.

[Transfer parameters](../navsim/agents/drivetto_s/config.py) fix two rounds of
four endpoint requests, two path variants per request and a three-path shortlist.
Endpoint replacement requires at least 0.002 predicted gain with a tolerance of
0.0001 on four safety components. Two local rounds of 24 samples precede the
proposal and control branches. The latter uses one round of 32 samples.
Temporal fusion compares constant and time-varying blends against the retained
branch trajectory. Rollback candidates provide comparison context only.
