# Third-party acknowledgements

The repository contains DriveTTO inference code and adaptations for the systems listed below. Existing copyright notices remain in the source files. See [LICENSE](LICENSE) for the Apache 2.0 text. Each external dataset, checkpoint and simulator remains subject to its own terms.

| Project | Role in the implementation |
| --- | --- |
| [NAVSIM](https://github.com/autonomousvision/navsim) | Scene loading, trajectory types, benchmark split definitions, simulation and evaluation |
| [nuPlan devkit](https://github.com/motional/nuplan-devkit) | External map, vehicle state and trajectory utilities |
| [ChainFlow](https://github.com/Rtwotwo/ChainFlow) | Adapted frozen proposal model and trajectory scorer, with the DriveTTO endpoint search attached at inference |
| [DrivoR](https://github.com/valeoai/DrivoR) | Camera features, proposal generation and scoring. The adapters preserve the layer names needed for checkpoint loading |
| [ToAD](https://github.com/valeoai/TOAD) | The Navhard adapter builds on its control-space shooting and DrivoR interface. DriveTTO adds downstream refinement and selection |
| [DINOv2](https://github.com/facebookresearch/dinov2) and [timm](https://github.com/huggingface/pytorch-image-models) | Image backbone and vision transformer layers |
| [InternVL](https://github.com/OpenGVLab/InternVL) | Vision-language features and image preprocessing |
| [HUGSIM](https://github.com/PJLab-ADG/HUGSIM) | External closed-loop environment, controller and scenario evaluation |

## Transfer baselines

The [DriveTTO-S adapters](navsim/agents/drivetto_s/native.py) retain the upstream names and interfaces. They operate on the native planner outputs. The reference planner implementations are [ZTRS](https://github.com/woxihuanjiangguo/ZTRS), [GTRS](https://github.com/NVlabs/GTRS), [Hydra-MDP](https://github.com/stepankonev/Hydra-MDP), [iPad](https://github.com/Kguo-cs/iPad), [RAP-DINO](https://github.com/vita-epfl/RAP) and [DrivoR](https://github.com/valeoai/DrivoR). Download external models from their maintainers. The source tree contains no scene logs, trained weights or benchmark prediction files.

Please cite the applicable original works along with [DriveTTO](https://arxiv.org/abs/2611.29205).
