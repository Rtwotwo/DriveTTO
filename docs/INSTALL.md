# Install DriveTTO

[README](../README.md) · [Data and weights](DATA_PREPARATION.md) · [Reproduction](REPRODUCE.md)

The reference runtime is Linux, Python 3.9, PyTorch 2.5.1 and CUDA 12.4. Use a CUDA GPU for the frozen planners. The synthetic transfer tests run on CPU.

## Environment

Run the following commands at the root of the repository. Keep the nuPlan devkit on the Python path. The reference environment uses version 1.2.2. If it is already installed, set `NUPLAN_DEVKIT_ROOT` to the checkout containing the `nuplan` package.

~~~bash
conda create -n drivetto python=3.9 -y
conda activate drivetto
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
git clone https://github.com/motional/nuplan-devkit.git nuplan-devkit
source scripts/environment.sh
python -m drivetto.predict --help
~~~

For an editable installation, optionally run `python -m pip install -e . --no-deps` after installing the requirements. This also provides the `drivetto-predict`, `drivetto-evaluate-pdms` and `drivetto-evaluate-epdms` commands.

The [environment script](../scripts/environment.sh) sets project-relative defaults. Export custom locations before sourcing it. Run it again in each new shell. Use a clean environment to avoid loading another checkout of `navsim`.

~~~bash
python -c "import navsim, nuplan; print(navsim.__file__, nuplan.__file__)"
python -m pytest -q tests
python scripts/transfer/smoke.py
python scripts/hugsim/run_adapter.py --check-config-only
~~~

The first printed path should point into this checkout. The automated checks exercise configuration loading, paired scoring, control bounds, temporal fusion, endpoint constraints and the HUGSIM adapter. They need no scene data or checkpoints.

## What the code loads

The NAVSIM profiles share the endpoint optimizer and ChainFlow architecture. Their DrivoR adapters follow the checkpoint and feature conventions for the relevant split. The native transfer planners and the HUGSIM simulator use their own upstream environments. See [DriveTTO-S](TRANSFER.md) and [HUGSIM](HUGSIM.md).

Use trusted checkpoints, feature caches, scene pickles and local model code. The original ChainFlow format uses Python deserialization. The InternVL loader executes the supplied model implementation. The scripts do not fetch weights, upload predictions or submit leaderboard entries.
