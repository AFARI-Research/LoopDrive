"""navval split: the navtrain scene filter restricted to NAVSIM's val_logs."""

import argparse
from pathlib import Path

from hydra.utils import instantiate
import navsim
from omegaconf import OmegaConf


def navval_filter_dict(upstream):
    """Return the navtrain scene filter with its logs restricted to the official val_logs."""
    config = upstream / "navsim/planning/script/config"
    navtrain = OmegaConf.to_container(OmegaConf.load(config / "common/train_test_split/scene_filter/navtrain.yaml"))
    val_logs = set(OmegaConf.load(config / "training/default_train_val_test_log_split.yaml").val_logs)
    navtrain["log_names"] = [name for name in navtrain["log_names"] if name in val_logs]
    return navtrain


def navval_scene_filter(upstream):
    """Instantiate the navval SceneFilter."""
    return instantiate(OmegaConf.create(navval_filter_dict(upstream)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream = Path(navsim.__file__).resolve().parent.parent
    split = args.output / "train_test_split"
    (split / "scene_filter").mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(navval_filter_dict(upstream)), split / "scene_filter/navval.yaml")
    (split / "navval.yaml").write_text("defaults:\n  - scene_filter: navval\n\ndata_split: trainval\n")
    print(f"navval split written to {split}")


if __name__ == "__main__":
    main()
