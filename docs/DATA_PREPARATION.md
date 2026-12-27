# Data and weights

[Installation](INSTALL.md) · [Reproduction](REPRODUCE.md) · [HUGSIM](HUGSIM.md)

## NAVSIM

Prepare the public test split and maps following the [NAVSIM data instructions](https://github.com/autonomousvision/navsim). Use the Navhard two-stage scenes for the reactive benchmark. Ground-truth metric caches are only needed when scoring predictions. Keep the v1 and v2 caches separate.

~~~text
data/
  navsim_logs/test/
  sensor_blobs/test/
  maps/
  navhard_two_stage/
    synthetic_scene_pickles/
    sensor_blobs/
  vlm_cache/navtest/
    <log_name>/<token>/internvl_feature.gz
  navsim_cache/
    metric_cache/
    navtest_metric_cache_v2/
    navhard_two_stage_metric_cache/
~~~

Set `OPENSCENE_DATA_ROOT` to the parent of `navsim_logs`. Evaluation uses `NUPLAN_MAPS_ROOT` and the appropriate cache variable from [scripts/environment.sh](../scripts/environment.sh). A cache must include its original metadata index with paths that resolve on the evaluation machine.

## Frozen models

Files are external to this source release. The local names below are defaults. Existing files can stay in place if you export the matching variable. No DriveTTO training stage is required.

| Variable | Default under `weights/` | Reference asset |
| --- | --- | --- |
| `DRIVETTO_CHAINFLOW_CKPT` | `chainflow.ckpt` | ChainFlow-VLA Stage 3 DiffGRPO, 103k, epoch 6, step 11291 |
| `DRIVETTO_DRIVOR_V1` | `drivor_v1.pth` | DrivoR NAVSIM v1, 103k, Navtest PDMS |
| `DRIVETTO_DRIVOR_V2` | `drivor_v2.pth` | DrivoR NAVSIM v2, 30 epochs, 85k real and 134k SimScale |
| `DRIVETTO_BACKBONE` | `dinov2.safetensors` | DINOv2 ViT-S/14 with registers, `vit_small_patch14_reg4_dinov2.lvd142m` |
| `DRIVETTO_VLM` | `internVL_VLM_2B/` | InternVL 2B model directory with tokenizer, configuration and model code |

The paper's ChainFlow checkpoint is 411,327,750 bytes. Stage 2 can have the same epoch and step in its filename. Check its digest before running a comparison. The checker reads the ChainFlow, DrivoR and backbone files for a given profile. It does not validate the contents of the VLM cache.

~~~bash
source scripts/environment.sh
python -m drivetto.check_weights --profile navtest_pdms
python -m drivetto.check_weights --profile navtest_epdms
~~~

Model sources and reference implementations include [ChainFlow](https://github.com/Rtwotwo/ChainFlow), [DrivoR](https://github.com/valeoai/DrivoR) and [ToAD](https://github.com/valeoai/TOAD). The upstream projects may distribute different checkpoints. The exact Stage 3 and HUGSIM-specific DrivoR files are not included or linked as downloads in this prerelease. The standalone DrivoR transfer example can run without ChainFlow.

## Camera features

Both Navtest profiles read `last_hidden_state` from a gzip-compressed dictionary for the current token. Point `DRIVETTO_VLM_CACHE` to its root. If no cache is available, the following command runs the frozen vision-language model on the observed front image, ego history and current command. It skips existing files. Use an empty cache directory when changing models.

~~~bash
python -m drivetto.cache_vlm --limit 1
python -m drivetto.cache_vlm
~~~

Cache generation depends on the supplied VLM and its preprocessing. Regenerated features have not been verified bit for bit against the paper cache. Navhard and HUGSIM compute these features online. The [HUGSIM setup](HUGSIM.md) uses its own weight checks.
