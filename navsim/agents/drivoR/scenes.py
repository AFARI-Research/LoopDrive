"""Load the NAVSIM and SimScale scenes used for driving supervision."""

import json
from pathlib import Path

from navsim.common.dataloader import SceneLoader
import yaml


def filter_simscale(scenes, scene_filter, sensors, exclusions=None):
    """Apply the shard's camera exclusions and populate unused lidar paths."""
    invalid = set(yaml.safe_load(exclusions.read_text())["invalid_tokens"]) if exclusions is not None else set()
    for token, frames in list(scenes.items()):
        current = frames[scene_filter.num_history_frames - 1]
        camera_path = sensors / current["cams"]["CAM_R0"]["data_path"]
        if camera_path.parent.parent.name in invalid:
            del scenes[token]
        else:
            for frame in frames:
                frame["lidar_path"] = frame.get("lidar_path") or ""


def training_scenes(source, scene_filter, sensor_config, synthetic=False):
    """Load the scenes listed in the source manifest."""
    rows = json.loads(Path(source.manifest).read_text())
    tokens = {row["token"] for row in rows}
    scene_filter.log_names = sorted({row["log"] for row in rows})
    scene_filter.tokens = sorted(tokens)
    sensors = Path(source.sensors)
    loader = SceneLoader(Path(source.logs), sensors, scene_filter, sensor_config)
    if synthetic:
        filter_simscale(loader.scene_frames_dicts, scene_filter, sensors)
    if set(loader.tokens) != tokens:
        raise ValueError(f"Scene loader does not cover the manifest: {source.manifest}")
    return loader
