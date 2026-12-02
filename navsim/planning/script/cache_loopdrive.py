"""Build training metric caches and a token-to-file index for LoopDrive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from navsim.agents.drivoR.scenes import training_scenes
from navsim.common.dataclasses import Scene, SceneFilter, SensorConfig
from navsim.planning.metric_caching.train_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario


def cache_log(scenes, output, future_frames, maps_root):
    """Cache one log with the observation horizon of its training source."""
    processor = MetricCacheProcessor(output, False, future_seconds=future_frames // 2)
    results = {}
    for token, frames in scenes:
        scene = Scene.from_scene_dict_list(frames, None, num_history_frames=4,
                                           num_future_frames=future_frames,
                                           sensor_config=SensorConfig.build_no_sensors())
        scenario = NavSimScenario(scene, map_root=str(maps_root), map_version="nuplan-maps-v1.0")
        results[token] = str(processor.compute_metric_cache(scenario).file_name)
    return results


def main():
    """Generate the cache index referenced in the training layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    layout = OmegaConf.load(args.data)
    maps = Path(os.environ["NUPLAN_MAPS_ROOT"])
    output = Path(layout.metric_paths)
    index = json.loads(output.read_text()) if output.is_file() else {}
    cached = {}
    for name in config.recipes[args.recipe].sources:
        source = layout[name]
        synthetic = name.startswith("simscale_")
        future = 8 if synthetic else config.future_frames
        groups = source.get("shards", [source])
        for shard, group in enumerate(groups):
            scene_filter = SceneFilter(num_history_frames=4, num_future_frames=future,
                                       frame_interval=1, has_route=True)
            loader = training_scenes(group, scene_filter, SensorConfig.build_no_sensors(), synthetic)
            work = partial(cache_log, output=args.output.resolve() / name / str(shard),
                           future_frames=future, maps_root=maps)
            logs = [[(token, loader.scene_frames_dicts[token]) for token in tokens]
                    for tokens in loader.get_tokens_list_per_log().values()]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for paths in pool.map(work, logs):
                    if cached.keys() & paths.keys():
                        raise ValueError(f"Duplicate scene tokens in {group.manifest}")
                    cached.update(paths)
    index.update(cached)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(index, sort_keys=True))


if __name__ == "__main__":
    main()
