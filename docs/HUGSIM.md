# DriveTTO on HUGSIM

The adapter runs online planning for one local HUGSIM episode. It shares the
endpoint search, proposal and control refinement, two frozen scorers and
temporal fusion with the [Navtest PDMS implementation](../navsim/agents/drivetto_navtest_pdms).
The simulator supplies the current navigation command. DriveTTO computes the
visual-language features online from the front image and ego history.

## What is included

- [Command-aware adapter](../navsim/agents/drivetto_hugsim/hugsim_adapter.py)
  and [search configuration](../navsim/planning/script/config/common/agent/drivetto_hugsim.yaml)
- [Process launcher](../scripts/hugsim/run_adapter.py) and
  [reference SHA-256 checksums](../scripts/hugsim/assets.json)
- [CPU checks](../tests/test_hugsim_adapter.py) for navigation commands, causal
  history, camera inputs and waypoint coordinates

Supply the HUGSIM simulator, its scenes, controller, evaluator and licensed
model weights separately. The adapter is the planner process. It cannot
generate a closed-loop score without the simulator.

## Setup

Follow the [repository setup](../README.md) first. Run from the repository root
on Linux with the NAVSIM environment active, the nuPlan devkit on
`PYTHONPATH` and a visible CUDA device. The archived planner used PyTorch
2.5.1 with CUDA 12.4. The simulator runs in a separate process and environment.

```bash
export PYTHONPATH="$PWD:${NUPLAN_DEVKIT_ROOT}:${PYTHONPATH:-}"
python scripts/hugsim/run_adapter.py --check-config-only
python -m unittest discover -s tests -p 'test_hugsim_adapter.py'
```

Use trusted local model files. The VLM loader executes the model implementation
from the local checkpoint directory. The planner checkpoints must match the
HUGSIM run. They can differ from the checkpoints used on NAVSIM.

| Environment variable | Expected file or directory |
| --- | --- |
| `DRIVETTO_HUGSIM_CHAINFLOW_CKPT` | ChainFlow-VLA stage 3 checkpoint with the `agent._chainflow_vla_model.` state dictionary prefix |
| `DRIVETTO_HUGSIM_DRIVOR_V1` | DrivoR Nav1 checkpoint for HUGSIM |
| `DRIVETTO_BACKBONE` | DINOv2 ViT-S/14 register-token backbone, `model.safetensors` |
| `DRIVETTO_VLM` | Local InternVL 2B directory with the files in the checksum manifest |

```bash
python scripts/hugsim/run_adapter.py --check-assets-only
```

The default check compares all 16 listed files against the archived run.
Exact planner weights are external prerequisites. For exploratory runs with
compatible, trusted alternative ChainFlow or DrivoR checkpoints, add
`--allow-alternative-weights` to the asset check and launch commands. The
launcher still verifies the backbone and all VLM files. The episode status
records the observed hashes and whether they match the reference. Report runs
with alternative weights separately.

## Run one episode

Use a fresh, private local directory per episode. Keep the two final directory
names stable between repeated trials since they form the scenario token
together with the timestamp.

```bash
export EPISODE_DIR="$PWD/outputs/hugsim/scenario_001"
python scripts/hugsim/run_adapter.py --output "$EPISODE_DIR"
```

After loading the models, the process writes `ready` to
`adapter_status.json` and waits for the simulator. In a second terminal,
activate the HUGSIM environment, change to the DriveTTO repository root and
run the following command with your installed scene and sensor configurations.
Use the same episode directory as the planner. Set `HUGSIM_ROOT` to the trusted
HUGSIM checkout containing `closed_loop.py` and `HUGSIM_CONFIG` to the
directory with your four simulator YAML files.

```bash
export EPISODE_DIR="$PWD/outputs/hugsim/scenario_001"
python scripts/hugsim/run_simulator.py \
    --hugsim-root "$HUGSIM_ROOT" --output "$EPISODE_DIR" \
    --scenario "$HUGSIM_CONFIG/scenario.yaml" --base "$HUGSIM_CONFIG/base.yaml" \
    --camera "$HUGSIM_CONFIG/camera.yaml" --kinematic "$HUGSIM_CONFIG/kinematic.yaml"
```

The launcher calls HUGSIM's `closed_loop.create_gym_env(cfg, output)` directly.
The base YAML must provide `model_base` and valid local scene and map paths.
Use a kinematic time step of 0.25 s. The simulator writes `eval.json` in the
episode directory. If one process fails before finishing the episode, stop the
other and restart both with a fresh directory.

### Simulator interface

The two processes communicate using Linux named pipes. Only exchange pickled
messages with a trusted local process. For a custom simulator integration,
follow this sequence.

1. Write one pickled `(obs, info)` pair to `obs_pipe` and close it.
2. Read one pickled NumPy array of shape `(8, 2)` from `plan_pipe` and close it.
   The coordinates are right and forward in metres, derived from the local
   trajectory as `(-y, x)`. Waypoints are spaced by 0.5 s.
3. Advance the simulation by 0.25 s and repeat. End the episode by sending the
   pickled string `"Done"` to `obs_pipe`. No plan is returned for this message.
4. Confirm that `adapter_status.json` reports `complete` and that the frame count
   matches the simulator. Inspect `adapter_frames.jsonl` for the command
   history, trajectories and timings. `effective_search_config.yaml` records
   the search parameters without checkpoint paths.

### Observation contract

| Field | Format |
| --- | --- |
| `obs["rgb"]` | RGB arrays indexed by `CAM_FRONT`, `CAM_FRONT_RIGHT`, `CAM_FRONT_LEFT` and `CAM_BACK` |
| `info["cam_params"]` | One record per camera, with a 4x4 `l2c` transform and `intrinsic` containing `W`, `H`, `fovx`, `fovy`, `cx`, `cy`. Field-of-view angles use radians. |
| `info["timestamp"]` | Strictly increasing episode time in seconds |
| `info["ego_pos"]`, `info["ego_rot"]` | HUGSIM pose vectors. The planar pose is `(ego_pos[2], -ego_pos[0], -ego_rot[1])`. |
| `info["ego_steer"]`, `info["ego_velo"]`, `info["accelerate"]` | Steering angle in radians, speed and acceleration |
| `info["command"]` | Observed integer command. Right, left and straight use 0, 1 and 2, mapped to indices 2, 0 and 1 in the NAVSIM command vector. |

The adapter samples ego states and observed commands at offsets of -1.5, -1.0,
-0.5 and 0 s. It repeats the earliest observation for missing history at the
start of the episode. A missing intermediate sample raises an error.

## Reference protocol

The paper reports **54.5 RC** and **40.1 HD-Score** on 345 observed development
scenarios with navigation commands. The archived run used simulation seed 2,
model initialization seed 0, endpoint seed 2 and the HUGSIM frame cutoff of `cnt > 400`.
The simulator waited for the planner at each observation. The controller used
a 50 ms wall-clock iLQR budget, so repeated runs can vary. The CPU checks and
asset verification test the interface and inputs only. Reproducing the
benchmark also requires the original scenarios, simulator and controller.
