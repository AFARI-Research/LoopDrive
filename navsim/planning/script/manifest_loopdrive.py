"""Write a training manifest from NAVSIM logs or a filtered SimScale shard."""

import argparse
import json
from pathlib import Path

from hydra.utils import instantiate
import navsim
from omegaconf import OmegaConf

from navsim.agents.drivoR.scenes import filter_simscale
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import filter_scenes


def main():
    """Resolve scene tokens and their source log filenames."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("navtrain", "trainval", "simscale"), required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--sensors", type=Path)
    parser.add_argument("--scene-filter", type=Path)
    parser.add_argument("--exclude", type=Path, help="SimScale camera exclusions for this manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "simscale" and args.sensors is None:
        parser.error("--sensors is required for SimScale")
    if args.exclude is not None and (args.split != "simscale" or not args.exclude.is_file()):
        parser.error("--exclude must identify a SimScale camera exclusions file")

    if args.scene_filter is not None:
        scene_filter = instantiate(OmegaConf.load(args.scene_filter))
    elif args.split == "simscale":
        scene_filter = SceneFilter(num_history_frames=4, num_future_frames=8, frame_interval=1, has_route=True)
    else:
        config = Path(navsim.__file__).resolve().parent / "planning/script/config"
        navtrain = config / "common/train_test_split/scene_filter/navtrain.yaml"
        scene_filter = instantiate(OmegaConf.load(navtrain))
        if args.split == "navtrain":
            split = OmegaConf.load(config / "training/default_train_val_test_log_split.yaml")
            train_logs = set(split.train_logs)
            scene_filter.log_names = [name for name in scene_filter.log_names if name in train_logs]

    scenes = filter_scenes(args.logs, scene_filter)
    if args.split == "simscale":
        filter_simscale(scenes, scene_filter, args.sensors, args.exclude)
    manifest = [{"token": token, "log": frames[0]["log_name"]} for token, frames in sorted(scenes.items())]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest))
    print(f"{len(manifest)} scenes written to {args.output}")


if __name__ == "__main__":
    main()
