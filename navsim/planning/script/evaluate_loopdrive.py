"""Export LoopDrive predictions and invoke the selected official NAVSIM scorer."""

import argparse
import csv
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys

from hydra.utils import instantiate
import navsim
from omegaconf import OmegaConf

from navsim.agents.loopdrive.agent import LoopDriveAgent
from navsim.agents.loopdrive.model import VARIANTS, planner_config
from navsim.common.dataloader import MetricCacheLoader, SceneLoader
from navsim.planning.script.navval_split import navval_scene_filter

V1_BENCHMARKS = ("navtest", "navval")


def load_agent(config, dino_weights, checkpoint, variant="main"):
    """Load the same inference model for scoring and efficiency measurement."""
    model = planner_config(dino_weights, config.long_trajectory_poses, config.selector)
    return LoopDriveAgent(model.config, checkpoint, config.encoder_count, config.trajectory_count,
                          variant=variant, scorer_count=config.get("scorer_count", 8))


def evaluation_loader(layout, agent, benchmark, upstream):
    """Build the official loader for the requested benchmark."""
    if benchmark == "navval":
        return SceneLoader(Path(layout.logs), Path(layout.sensors), navval_scene_filter(upstream), agent.get_sensor_config())
    filters = upstream / "navsim/planning/script/config/common/train_test_split/scene_filter"
    scene_filter = instantiate(OmegaConf.load(filters / f"{benchmark}.yaml"))
    if benchmark == "navtest":
        return SceneLoader(Path(layout.logs), Path(layout.sensors), scene_filter, agent.get_sensor_config())
    return SceneLoader(
        data_path=Path(layout.logs),
        original_sensor_path=Path(layout.sensors),
        synthetic_sensor_path=Path(layout.synthetic_sensors),
        synthetic_scenes_path=Path(layout.synthetic_scenes),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )


def predict(loader, tokens, agent):
    """Run each scene through the agent and keep one trajectory per token."""
    return {token: agent.compute_trajectory(loader.get_agent_input_from_token(token)) for token in tokens}


def check_scores(folder, tokens, benchmark):
    """Require exactly one valid, finite score for each scene and official summary."""
    (report,) = folder.glob("*.csv")
    summaries = {"average"} if benchmark in V1_BENCHMARKS else {
        "extended_pdm_score_stage_one",
        "extended_pdm_score_stage_two",
        "extended_pdm_score_combined",
    }
    expected = set(tokens) | summaries
    seen = set()
    with report.open(newline="") as handle:
        for row in csv.DictReader(handle):
            token = row["token"]
            if token in seen:
                raise ValueError(f"Duplicate score row for {token!r}: {report}")
            if token not in expected:
                raise ValueError(f"Unexpected score row for {token!r}: {report}")
            if row["valid"] != "True":
                raise ValueError(f"Invalid score row for {token!r}: {report}")
            score_value = row["score"]
            if not score_value or not math.isfinite(float(score_value)):
                raise ValueError(f"Non-finite score for {token!r}: {report}")
            seen.add(token)

    missing = expected - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} score rows, including {min(missing)!r}: {report}")


def score(submission, metric_cache, benchmark, scorer_root, output, dataset_root):
    """Run the pinned official scorer in its own NAVSIM environment."""
    path = scorer_root / "navsim/planning/script/run_pdm_score_from_submission.py"
    split = "navtest" if benchmark in V1_BENCHMARKS else "navhard_two_stage"
    command = [sys.executable, str(path), f"submission_file_path={submission}",
               f"metric_cache_path={metric_cache}", f"train_test_split={split}"]
    if benchmark == "navhard_two_stage":
        command.extend(["scorer.config.human_penalty_filter=true", "experiment_name=loopdrive"])
    command.append(f"output_dir={output / 'scores'}")
    env = {**os.environ, "NAVSIM_DEVKIT_ROOT": str(scorer_root), "NAVSIM_EXP_ROOT": str(output),
           "OPENSCENE_DATA_ROOT": str(dataset_root),
           "PYTHONPATH": os.pathsep.join((str(scorer_root), str(scorer_root / "nuplan-devkit"),
                                         os.environ.get("PYTHONPATH", "")))}
    subprocess.run(command, env=env, cwd=scorer_root, check=True)


def main():
    """Evaluate one checkpoint with the paper's default loop allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", default="main", choices=list(VARIANTS))
    parser.add_argument("--scorer-root", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    data = OmegaConf.load(args.data)[config.benchmark]
    upstream = Path(navsim.__file__).resolve().parent.parent
    scorer_root = args.scorer_root.resolve() if args.scorer_root else upstream
    if config.benchmark == "navhard_two_stage" and scorer_root != upstream:
        raise ValueError("Run navhard with the official NAVSIM overlay first on PYTHONPATH.")
    agent = load_agent(config, args.dino, args.checkpoint, args.variant)
    agent.to(args.device).float().eval()
    loader = evaluation_loader(data, agent, config.benchmark, upstream)
    if config.benchmark in V1_BENCHMARKS:
        first, second = list(loader.tokens), []
    else:
        first, second = sorted(loader.tokens_stage_one), sorted(loader.reactive_tokens_stage_two)
        if (len(first), len(second)) != (450, 5462):
            raise ValueError(f"Expected 450 + 5462 navhard scenes, found {len(first)} + {len(second)}.")
    tokens = set(first) | set(second)
    if len(tokens) != config.evaluation_scenes:
        raise ValueError(f"Expected {config.evaluation_scenes} unique scenes, found {len(tokens)}.")
    metric_cache = Path(data.metric_cache).resolve()
    cached = set(MetricCacheLoader(metric_cache).tokens)
    if not tokens <= cached:
        raise ValueError("The evaluation cache does not cover the official cohort.")
    if config.benchmark in V1_BENCHMARKS and cached != tokens:
        raise ValueError(f"The {config.benchmark} score consumes the entire cache. Use a cache built for exactly this split.")
    print("NAVSIM_DATA_GATE_PASS", flush=True)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "scores").mkdir(exist_ok=False)
    if config.benchmark in V1_BENCHMARKS:
        submission = {"predictions": [predict(loader, first, agent)]}
    else:
        submission = {"first_stage_predictions": [predict(loader, first, agent)],
                      "second_stage_predictions": [predict(loader, second, agent)]}
    path = output / "submission.pkl"
    with path.open("wb") as handle:
        pickle.dump(submission, handle, protocol=pickle.HIGHEST_PROTOCOL)
    score(path, metric_cache, config.benchmark, scorer_root, output, Path(data.dataset_root).resolve())
    check_scores(output / "scores", tokens, config.benchmark)


if __name__ == "__main__":
    main()
