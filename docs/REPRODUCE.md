# Reproduce the experiments

[Setup](INSTALL.md) · [Inputs](DATA_PREPARATION.md) · [Agent configurations](../navsim/planning/script/config/common/agent/)

## Which experiment does each command run?

| Experiment | Proposal and selection path | Paper result |
| --- | --- | --- |
| Navtest PDMS | Endpoint search, geometry, proposal and control branches, temporal fusion with dual-scorer acceptance | 95.54 |
| Navtest EPDMS | Endpoint and geometry center, then eight tracking corrections with the final pose held fixed | 92.30 |
| Navhard EPDMS | Five shooting rounds of 64 candidates with eight elites, sequential refinement and 16 residuals constrained at the final XY position | 57.10 |
| [DriveTTO-S](TRANSFER.md) | Native proposal bank and a single DrivoR scorer used in both roles | Six planners on two splits |
| [HUGSIM](HUGSIM.md) | Observed commands, three control rounds and online camera features | 54.5 RC and 40.1 HD-Score |

Each row is a distinct experimental configuration. Scores in this document come from the paper. The inference code does not read the evaluation caches.

## Predict

Start with `--check` to validate the configured paths and load the selected agent class. This does not load model tensors. Use `--limit 1` or `--token TOKEN` for a diagnostic run. Omit both for the full split. Use a new output filename on each run.

~~~bash
source scripts/environment.sh
python -m drivetto.predict --profile navtest_pdms --check
python -m drivetto.predict --profile navtest_pdms --output outputs/navtest_pdms.pkl
python -m drivetto.predict --profile navtest_epdms --output outputs/navtest_epdms.pkl
python -m drivetto.predict --profile navhard_epdms --output outputs/navhard_epdms.pkl
~~~

The loader selects four observed ego states and the requested camera views. Each trajectory has eight ego-relative poses at 0.5 s intervals. Each pose contains x and y in meters and yaw in radians. The pickle contains a list with one prediction dictionary per stage. Navhard stores the first and second stages separately. The files contain no submission identity fields.

To preserve the reference batch grouping on a single device, the runner sorts tokens, forms eight round-robin partitions and processes the partitions sequentially. Each starts with the generator state captured after initialization. Navtest processes individual scenes. Navhard uses batches of 32 with seed 2. Changing the batch size, partition count or scene subset can change the random draws. The single-device runner does not reproduce multi-GPU throughput.

## Evaluate saved predictions

Generate the reference metric caches with the corresponding NAVSIM evaluators. The v1 evaluator uses the original PDMS weights. The v2 evaluator checks the split, stage mapping and cache coverage before scoring.

~~~bash
python -m drivetto.evaluate_pdms --submission outputs/navtest_pdms.pkl --output outputs/navtest_pdms.csv
python -m navsim.evaluate.epdms.evaluate --benchmark navtest --submission outputs/navtest_epdms.pkl --output-dir outputs/epdms
python -m navsim.evaluate.epdms.evaluate --benchmark navhard --submission outputs/navhard_epdms.pkl --output-dir outputs/navhard
~~~

The Navtest v1 CSV stores per-scene scores on the 0–1 scale. The command prints their mean on the 0–100 scale. Partial predictions require `--allow-subset` and yield a diagnostic score only. Navtest v2 evaluates 12,146 scenes with non-reactive traffic. Navhard joins 450 original and 5,462 second-stage scenes under the reactive protocol. Its aggregate is computed from the linked stages.

## Search and failure recovery

The Navtest benchmark uses `maximin_control`. In each paired comparison the reference and candidate occupy slots 0 and 1 of the same bank. Geometry uses two rounds of 24 samples. The control branch evaluates one round of 32 perturbations. The final comparison considers five constant blends and two time-varying blends. A replacement needs a positive gain from both scorers. The shared endpoint optimizer has its own feasibility and score guards.

For the controlled study, `--policy cf_native` selects the native ChainFlow trajectory. Use `--policy maximin_control --seed 0`, then seeds 1 and 2, for the Full comparison. The model initialization seed stays at 0. For confirmation seed `s`, the endpoint sampler uses `2 + s` and the geometry and control samplers use scene-specific streams. The original token seed prefixes are retained to reproduce the sampled perturbations. The benchmark value 95.54 is distinct from the three-seed Full mean of 95.51. The internal `baseline` option selects a control policy comparison and does not denote the paper's Native row.

A recovery means that an initially zero-scoring trajectory receives a nonzero score. The paper reports an average recovery rate of 51.35%. After accounting for new failures, the zero-score rate falls from 1.63% to 1.13%. Report both quantities. The [paper](https://arxiv.org/abs/2611.29205) gives the complete controls, ablations and limitations.


## Recompute Table 9

Use predictions from one matched experiment. The benchmark run and the first confirmation seed round to the same PDMS and have slightly different unrounded scores. Keep their files separate.

~~~bash
python scripts/analysis/recovery.py --native native.csv --seeds full0.csv full1.csv full2.csv
~~~

The script aligns scene tokens across the four v1 CSVs. It computes recoveries and new failures per seed, then averages the counts. For the large-drop column it first averages each scene's scores over seeds and counts losses greater than 20 points relative to Native.
