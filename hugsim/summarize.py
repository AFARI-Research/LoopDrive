"""Aggregate the official HUGSIM RC and HD-Score by scenario difficulty."""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import fmean

import yaml


DIFFICULTY = re.compile(r"_(easy|medium|hard|extreme)_\d+$")


def main():
    """Read one complete cohort using the pinned Garage scenario list."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    scenario_root = args.data / "HUGSIM/ss/scenarios" / config["scenario_set"]
    output = args.output / config["scenario_set"]
    scenarios = sorted(scenario_root.glob("*/*.yaml"))
    if len(scenarios) != config["evaluation_scenarios"]:
        raise ValueError(f"Expected {config['evaluation_scenarios']} scenarios in {scenario_root}.")

    groups = {key: [] for key in ("easy", "medium", "hard", "extreme", "average")}
    evaluated = set()
    for scenario in scenarios:
        scene = yaml.safe_load(scenario.read_text())
        episode = f"{scene['scene_name']}_{scene['mode']}"
        name = scenario.parent.name
        identity = (name, episode)
        if identity in evaluated:
            raise ValueError(f"Duplicate HUGSIM scenario {identity}.")
        evaluated.add(identity)
        difficulty = DIFFICULTY.search(episode).group(1)
        folder = output / f"{name}_loopdrive" / episode
        scores = json.loads((folder / "eval.json").read_text())
        rc, hd = float(scores["rc"]), float(scores["hdscore"])
        if not all(math.isfinite(score) and 0 <= score <= 1 for score in (rc, hd)):
            raise ValueError(f"Invalid HUGSIM score in {folder}.")
        groups[difficulty].append((rc, hd))
        groups["average"].append((rc, hd))

    results = {
        name: {"scenarios": len(values), "RC": 100 * fmean(rc for rc, _ in values),
               "HD-Score": 100 * fmean(hd for _, hd in values)}
        for name, values in groups.items()
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
