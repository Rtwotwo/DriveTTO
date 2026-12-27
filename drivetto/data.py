"""Build scene records with observed history only. Evaluation stays separate."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "navsim/planning/script/config"


def navtest_records(data_root):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.common.dataloader import filter_scenes

    cfg = OmegaConf.load(CONFIG / "common/train_test_split/scene_filter/navtest.yaml")
    frames = filter_scenes(data_root / "navsim_logs/test", instantiate(cfg))
    if len(frames) != 12146 or set(frames) != set(cfg.tokens):
        raise ValueError(f"Expected the full Navtest split, found {len(frames)} scenes")
    return [
        dict(token=k, log_name=v[3]["log_name"], frames=v[:4], stage="first")
        for k, v in sorted(frames.items())
    ]


def navtest_input(record, data_root, sensor):
    from navsim.common.dataclasses import AgentInput

    value = AgentInput.from_scene_dict_list(
        record["frames"], data_root / "sensor_blobs/test", 4, sensor
    )
    value.token = record["token"]
    value.log_name = record["log_name"]
    return value


def navhard_records(data_root: Path):
    """Use the official public scene filter, without loading evaluator pairing."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.v2.common.dataloader import filter_scenes, filter_synthetic_scenes

    filter_path = ROOT / "navsim/planning/script/config/epdms/navhard_scene_filter.yaml"
    scene_filter = instantiate(OmegaConf.load(filter_path))
    frames, final_tokens = filter_scenes(data_root / "navsim_logs/test", scene_filter)
    original = [
        {
            "token": token,
            "log_name": values[3]["log_name"],
            "frames": values[:4],
            "stage": "first",
        }
        for token, values in frames.items()
    ]
    synthetic = filter_synthetic_scenes(
        data_root / "navhard_two_stage/synthetic_scene_pickles",
        scene_filter,
        final_tokens,
    )
    second = [
        {"token": token, "log_name": value[1], "path": str(value[0]), "stage": "second"}
        for token, value in synthetic.items()
    ]
    records = sorted(original + second, key=lambda row: row["token"])
    if len(original) != 450 or len(second) != 5462 or len(records) != 5912:
        raise ValueError(f"Unexpected NAVHARD coverage: {len(original)} + {len(second)}")
    tokens = [row["token"] for row in records]
    if len(tokens) != len(set(tokens)):
        raise ValueError("Duplicate scene token")
    return records


def navhard_input(record, data_root: Path, sensor):
    from navsim.v2.common.dataclasses import AgentInput, Scene

    if record["stage"] == "first":
        value = AgentInput.from_scene_dict_list(
            record["frames"], data_root / "sensor_blobs/test", 4, sensor
        )
    else:
        scene = Scene.load_from_disk(
            Path(record["path"]), data_root / "navhard_two_stage/sensor_blobs", sensor
        )
        if scene.scene_metadata.initial_token != record["token"]:
            raise ValueError("Synthetic token mismatch")
        value = scene.get_agent_input()
    value.token = record["token"]
    value.log_name = record["log_name"]
    return value
