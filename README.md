<h1 align="center">DriveTTO: Understanding Search and Selection<br>in Test-Time Trajectory Optimization for End-to-End Driving</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.29205"><img src="docs/assets/badges/arxiv.svg" alt="arXiv: 2611.29205" height="20"></a>
  <a href="https://rtwotwo.github.io/DriveTTO/"><img src="docs/assets/badges/project-page.svg" alt="Project page" height="20"></a>
  <a href="https://github.com/Rtwotwo/DriveTTO"><img src="https://img.shields.io/badge/GitHub-181717?logo=github&amp;logoColor=white" alt="GitHub repository" height="20"></a>
  <a href="https://rtwotwo.github.io/DriveTTO/#videos"><img src="docs/assets/badges/video.svg" alt="Video demos" height="20"></a>
  <a href="docs/INSTALL.md"><img src="https://img.shields.io/badge/Setup-Install-007B79?logo=python&amp;logoColor=white" alt="Installation" height="20"></a>
  <a href="docs/REPRODUCE.md"><img src="https://img.shields.io/badge/Evaluation-NAVSIM-555DA4" alt="Reproduce experiments" height="20"></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="Apache 2.0 license" height="20"></a>
</p>

<p align="center"><span>Xinyao Rao<sup>1</sup></span> &nbsp; <span>Zecheng Tang<sup>2</sup></span> &nbsp; <span>Zheyuan Lai<sup>3</sup></span> &nbsp; <span>Liuxuan Sun<sup>1</sup></span> &nbsp; <span>Minjun Yu<sup>3</sup></span> &nbsp; <span>Xun Cao<sup>1</sup></span> &nbsp; <span>Wei Li<sup>1,3,*</sup></span></p>
<p align="center"><span><sup>1</sup>Nanjing University</span> &nbsp; <span><sup>2</sup>Peking University</span> &nbsp; <span><sup>3</sup>EABOT.AI</span><br><sub><sup>*</sup>Corresponding author</sub></p>

<p align="center"><a href="#start-here">Start here</a> · <a href="#quick-inference">Quick inference</a> · <a href="#experiment-profiles">Profiles</a> · <a href="docs/TRANSFER.md">DriveTTO-S</a> · <a href="docs/HUGSIM.md">HUGSIM</a> · <a href="#citation">Citation</a></p>

A narrow gap in traffic can leave only a small set of feasible trajectories. A learned scorer can also rank a poor plan above a better candidate. **DriveTTO** addresses both problems at test time. It searches near a planner's own proposals and checks each refinement against the current plan while keeping model weights frozen.

## News

- **2026.12.27** — We released the [DriveTTO code](navsim/agents/) for NAVSIM, [DriveTTO-S](docs/TRANSFER.md) for six planners and the [HUGSIM adapter](docs/HUGSIM.md). Try [single-scene inference](#quick-inference) or follow the [reproduction guide](docs/REPRODUCE.md). The [required checkpoints and datasets](docs/DATA_PREPARATION.md) are separate from the code.
- **2026.11.24** — The [DriveTTO paper](https://arxiv.org/abs/2611.29205) is available on arXiv. Read the [PDF](https://arxiv.org/pdf/2611.29205) or copy the [BibTeX citation](#citation).
- **2026.10.22** — The [project page](https://rtwotwo.github.io/DriveTTO/) and [driving demonstrations](https://rtwotwo.github.io/DriveTTO/#videos) are available.

## DriveTTO at a glance

<p align="center"><a href="https://arxiv.org/pdf/2611.29205"><img src="docs/assets/images/paper-teaser.png" width="100%" alt="DriveTTO search and selection, two nearby endpoints with different driving scores, and results on three benchmarks"></a></p>

In the Navtrain example above, endpoint requests just 5 cm apart yield trajectories with offline PDMS of 100 and 0. On Navtest, DriveTTO recovers **51.35%** of native zero-score cases on average. Accounting for new failures, the zero-score rate falls from **1.63% to 1.13%**.

| Benchmark | Result | Evaluation setting |
| --- | --- | --- |
| Navtest | 95.54 PDMS / 92.30 EPDMS | NAVSIM v1 / v2 |
| Navhard | 57.10 EPDMS | Two-stage evaluation |
| HUGSIM | 54.5 route completion / 40.1 HD-Score | 345 scenarios, observed commands |

Each benchmark uses its reported configuration. DriveTTO-S, the single-scorer variant, improves all six evaluated native planners on both Navtest and Navhard. [Explore the results and evaluation settings.](https://rtwotwo.github.io/DriveTTO/#results)

## Method

<p align="center"><a href="docs/assets/images/paper-overview.png"><img src="docs/assets/images/paper-overview.png" width="100%" alt="DriveTTO endpoint search, proposal and control refinement branches, and temporal fusion"></a></p>

A frozen scorer evaluates completed paths and guides resampling around the endpoints they reach. From a shared reference, one branch refines planner proposals while the other perturbs vehicle controls. DriveTTO blends poses at matching times and accepts a branch or fused plan when both scorers predict an improvement over the retained plan. [Watch the method animation.](https://rtwotwo.github.io/DriveTTO/player.html?v=algorithm)

## Start here

1. [Set up the environment](docs/INSTALL.md) and check the CPU tests.
2. [Prepare the data and frozen models](docs/DATA_PREPARATION.md). Use the weight checker to identify incompatible checkpoints.
3. [Run the NAVSIM experiments](docs/REPRODUCE.md), [transfer to a native planner](docs/TRANSFER.md) or [connect the online HUGSIM planner](docs/HUGSIM.md).

## Quick inference

To try DriveTTO-S without downloading any assets, run the six synthetic planner examples. These check the search and selection code with a small deterministic scorer.

~~~bash
source scripts/environment.sh
python scripts/transfer/smoke.py
~~~

For a real scene, start with the single-scorer DrivoR example. It needs the Navtest logs and sensor blobs, the NAVSIM v1 DrivoR checkpoint and the DINOv2 backbone.

~~~bash
python scripts/transfer/navtest_drivor.py --limit 1 --output outputs/drivetto_s.pkl
python -m drivetto.evaluate_pdms --submission outputs/drivetto_s.pkl \
  --allow-subset --output outputs/drivetto_s.csv
~~~

For the dual-scorer benchmark, prepare the exact ChainFlow Stage 3 checkpoint and cached Navtest VLM features first.

~~~bash
python -m drivetto.check_weights --profile navtest_pdms
python -m drivetto.predict --profile navtest_pdms --limit 1 --output outputs/drivetto.pkl
~~~

## Experiment profiles

| Profile | Search and selection | Configuration |
| --- | --- | --- |
| [Navtest PDMS](navsim/agents/drivetto_navtest_pdms/) | Endpoint resampling, proposal and control refinement, temporal fusion | [`navtest_pdms`](navsim/planning/script/config/common/agent/drivetto_navtest_pdms.yaml) |
| [Navtest EPDMS](navsim/agents/drivetto_navtest_epdms/) | Tracking corrections that preserve the terminal pose | [`navtest_epdms`](navsim/planning/script/config/common/agent/drivetto_navtest_epdms.yaml) |
| [Navhard EPDMS](navsim/agents/drivetto_navhard_epdms/) | Shooting, sequential refinement and fixed-XY control residuals | [`navhard_epdms`](navsim/planning/script/config/common/agent/drivetto_navhard_epdms.yaml) |
| [DriveTTO-S](navsim/agents/drivetto_s/) | One frozen scorer and the native bank of each of six planners | [Transfer guide](docs/TRANSFER.md) |
| [HUGSIM](navsim/agents/drivetto_hugsim/) | Online replanning with observed commands and shared search operators | [Adapter](navsim/planning/script/config/common/agent/drivetto_hugsim.yaml) |

## Evaluation and analysis

The [reproduction guide](docs/REPRODUCE.md) separates prediction from simulator evaluation. The paper reports **95.54 PDMS** for the benchmark configuration and **95.51 PDMS** for the three-seed Full study. The [recovery analysis](scripts/analysis/recovery.py) counts both recovered and newly introduced failures. The [validation notes](docs/VALIDATION.md) describe which paths have been tested.

## Repository layout

~~~text
drivetto/                        Prediction, VLM caching and evaluation commands
navsim/
  agents/
    drivetto/                    Shared endpoint search and ChainFlow model
    drivetto_navtest_pdms/       Dual-scorer search and temporal fusion
    drivetto_navtest_epdms/      Tracking-aware selection
    drivetto_navhard_epdms/      Two-stage planning
    drivetto_s/                  Six native planner adapters
    drivetto_hugsim/             Online simulator interface
  planning/script/config/        Hydra agent profiles and benchmark filters
  evaluate/                      PDMS and EPDMS evaluation
  v2/                            NAVSIM v2 data and simulation utilities
scripts/                         Environment, transfer, HUGSIM and recovery analysis
tests/                           CPU regression checks
docs/                            Guides, project page and driving demonstrations
~~~

## Driving demonstrations

[Watch the 6 min 36 s introduction](https://rtwotwo.github.io/DriveTTO/#introduction) or [browse the gallery](https://rtwotwo.github.io/DriveTTO/#videos).

### HUGSIM closed-loop rollouts

<table align="center">
<tbody>
<tr>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-pandaset-053-easy_00-recut"><img src="docs/assets/images/hugsim-pandaset-053-easy_00-recut.jpg" width="320" alt="PandaSet · easy · 9.5 s · RC 100.0 · HD 100.0"></a><p align="left"><em>PandaSet · easy · 9.5 s · RC 100.0 · HD 100.0</em></p></td>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-nuscenes-scene-0013-easy_00-recut"><img src="docs/assets/images/hugsim-nuscenes-scene-0013-easy_00-recut.jpg" width="320" alt="nuScenes · easy · 12 s · RC 100.0 · HD 99.4"></a><p align="left"><em>nuScenes · easy · 12 s · RC 100.0 · HD 99.4</em></p></td>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-waymo-113792265837_0_200-hard_00-recut"><img src="docs/assets/images/hugsim-waymo-113792265837_0_200-hard_00-recut.jpg" width="320" alt="Waymo · hard · 16.5 s · RC 100.0 · HD 94.2"></a><p align="left"><em>Waymo · hard · 16.5 s · RC 100.0 · HD 94.2</em></p></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-nuscenes-scene-0010-hard_00-piano"><img src="docs/assets/images/hugsim-nuscenes-scene-0010-hard_00-piano.jpg" width="320" alt="nuScenes · hard · 17.5 s · RC 100.0 · HD 97.1"></a><p align="left"><em>nuScenes · hard · 17.5 s · RC 100.0 · HD 97.1</em></p></td>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-waymo-163453191685_0_200-hard_00-piano"><img src="docs/assets/images/hugsim-waymo-163453191685_0_200-hard_00-piano.jpg" width="320" alt="Waymo · hard · 29 s · RC 100.0 · HD 96.7"></a><p align="left"><em>Waymo · hard · 29 s · RC 100.0 · HD 96.7</em></p></td>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-waymo-166085257829_0_200-hard_00-piano"><img src="docs/assets/images/hugsim-waymo-166085257829_0_200-hard_00-piano.jpg" width="320" alt="Waymo · hard · 33.25 s · RC 100.0 · HD 97.2"></a><p align="left"><em>Waymo · hard · 33.25 s · RC 100.0 · HD 97.2</em></p></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-nuscenes-scene-0528-hard_01-recut"><img src="docs/assets/images/hugsim-nuscenes-scene-0528-hard_01-recut.jpg" width="320" alt="nuScenes · hard · 8.25 s · RC 100.0 · HD 100.0"></a><p align="left"><em>nuScenes · hard · 8.25 s · RC 100.0 · HD 100.0</em></p></td>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-nuscenes-scene-0166-hard_00-piano"><img src="docs/assets/images/hugsim-nuscenes-scene-0166-hard_00-piano.jpg" width="320" alt="nuScenes · hard · 15.5 s · RC 100.0 · HD 100.0"></a><p align="left"><em>nuScenes · hard · 15.5 s · RC 100.0 · HD 100.0</em></p></td>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-nuscenes-scene-0071-hard_00-piano"><img src="docs/assets/images/hugsim-nuscenes-scene-0071-hard_00-piano.jpg" width="320" alt="nuScenes · hard · 23 s · RC 100.0 · HD 99.4"></a><p align="left"><em>nuScenes · hard · 23 s · RC 100.0 · HD 99.4</em></p></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=hugsim-pandaset-039-extreme_01-recut"><img src="docs/assets/images/hugsim-pandaset-039-extreme_01-recut.jpg" width="320" alt="PandaSet · extreme · 8.5 s · RC 100.0 · HD 99.2"></a><p align="left"><em>PandaSet · extreme · 8.5 s · RC 100.0 · HD 99.2</em></p></td>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=nuscenes-scene-0167-extreme_01"><img src="docs/assets/images/nuscenes-scene-0167-extreme_01.jpg" width="320" alt="nuScenes · extreme · 19.75 s · RC 100.0 · HD 98.0"></a><p align="left"><em>nuScenes · extreme · 19.75 s · RC 100.0 · HD 98.0</em></p></td>
<td align="center" width="33%"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=waymo-322492347634_0_200-extreme_01"><img src="docs/assets/images/waymo-322492347634_0_200-extreme_01.jpg" width="320" alt="Waymo · extreme · 17.75 s · RC 100.0 · HD 95.4"></a><p align="left"><em>Waymo · extreme · 17.75 s · RC 100.0 · HD 95.4</em></p></td>
</tr>
</tbody>
</table>

### NAVSIM planning animations

<table align="center">
<tbody>
<tr>
<td align="center"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=00c489998dd4555c"><img src="https://rtwotwo.github.io/DriveTTO/assets/images/00c489998dd4555c-front.webp" width="360" alt="Video thumbnail"></a><br><strong>Urban bend</strong><br><em>PDMS 100 · 4 s prediction horizon</em></td>
<td align="center"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=0114734fd69b598e"><img src="https://rtwotwo.github.io/DriveTTO/assets/images/0114734fd69b598e-front.webp" width="360" alt="Video thumbnail"></a><br><strong>Narrow street</strong><br><em>PDMS 100 · 4 s prediction horizon</em></td>
</tr>
<tr>
<td align="center"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=013ec5b715635a66"><img src="https://rtwotwo.github.io/DriveTTO/assets/images/013ec5b715635a66-front.webp" width="360" alt="Video thumbnail"></a><br><strong>Junction</strong><br><em>PDMS 100 · 4 s prediction horizon</em></td>
<td align="center"><a href="https://rtwotwo.github.io/DriveTTO/player.html?v=003ead1914c051d7"><img src="https://rtwotwo.github.io/DriveTTO/assets/images/003ead1914c051d7-front.webp" width="360" alt="Video thumbnail"></a><br><strong>Bridge curve</strong><br><em>PDMS 100 · 4 s prediction horizon</em></td>
</tr>
</tbody>
</table>

## Citation

```bibtex
@misc{rao2026drivetto,
  title={DriveTTO: Understanding Search and Selection in Test-Time Trajectory Optimization for End-to-End Driving},
  author={Xinyao Rao and Zecheng Tang and Zheyuan Lai and Liuxuan Sun and Minjun Yu and Xun Cao and Wei Li},
  year={2026},
  eprint={2611.29205},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2611.29205}
}
```

## Acknowledgements

We build on [NAVSIM](https://github.com/autonomousvision/navsim) and the [nuPlan devkit](https://github.com/motional/nuplan-devkit) for data and evaluation. [ChainFlow](https://github.com/Rtwotwo/ChainFlow) and [DrivoR](https://github.com/valeoai/DrivoR) provide the frozen planning models. The Navhard shooting implementation adapts [ToAD](https://github.com/valeoai/TOAD). We also acknowledge the [GETok-DSR-NAVSIM-v1 resources](https://huggingface.co/minfishmovemountain/GETok-DSR-NAVSIM-v1) and the ZTRS, GTRS, Hydra-MDP, iPad and RAP-DINO teams. [HUGSIM](https://github.com/PJLab-ADG/HUGSIM) provides the closed-loop simulator.

## License and validation

See the repository [license](LICENSE), [third-party notices](THIRD_PARTY.md) and [validation notes](docs/VALIDATION.md). The benchmark figures above are paper results. Reproduction depends on the matching pretrained models, scene data and evaluation protocols.
