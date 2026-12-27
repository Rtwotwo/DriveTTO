# Validation and limits

[Experiment profiles](../README.md#experiment-profiles) · [Reproduction commands](REPRODUCE.md) · [Asset requirements](DATA_PREPARATION.md)

| Check | What was verified |
| --- | --- |
| NAVSIM configuration | All three agent classes instantiate. The selected policies, sample counts and seed settings match the archived configurations. |
| Scene coverage | The loader identifies 12,146 Navtest tokens and 450 original plus 5,462 second-stage Navhard tokens. Camera observations load in both stages. |
| Frozen DrivoR | The v1 and v2 reference checkpoints load strictly. On a real Navtest observation each produced 64 candidate trajectories of shape `[8, 3]`. |
| DriveTTO-S | Synthetic inputs for all six planner adapters reproduce the reference trajectory and scoring batches. A real DrivoR Navtest observation passed through the single-scorer optimizer and the v1 simulator. |
| Failure analysis | Recomputing the full recovery table from archived per-scene scores gave the paper's values for Full, CEM8, Early and Terminal. This checks the aggregation, independently of model inference. |
| HUGSIM | Configuration, navigation commands, camera and history conversion, waypoint coordinates and simulated process communication were checked. |

## What remains to reproduce

The reported full-split results are from the paper. The prerelease tests do not amount to a fresh run of all three benchmarks. The exact ChainFlow Stage 3 and HUGSIM DrivoR checkpoints were unavailable for the end-to-end checks. No substitute checkpoint was scored as a paper model. The other five transfer planners were checked with synthetic inputs, and no 345-scene closed-loop rerun was performed.

A matching aggregate score on a subset cannot establish benchmark parity. Use complete splits, the designated checkpoints, the correct v1 or v2 cache, and the specified batch grouping before comparing results. HUGSIM waits for the planner. These results make no claim of real-time operation.
