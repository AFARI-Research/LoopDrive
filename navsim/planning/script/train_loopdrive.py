"""Train LoopDrive on NAVSIM, optionally mixed with the SimScale shards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder, DrivoRTargetBuilder
from navsim.agents.drivoR.scenes import training_scenes
from navsim.agents.drivoR.score_module.compute_navsim_score import get_sub_score
from navsim.agents.loopdrive.agent import sensor_config
from navsim.agents.loopdrive.model import LoopDriveModel, planner_config
from navsim.common.dataclasses import SceneFilter
from navsim.planning.training.dataset import Dataset as NavsimDataset


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class SampleCache(Dataset):
    """Read the token-keyed cache of resized images and DrivoR tensors."""

    def __init__(self, tokens, root, long_trajectory):
        self.tokens = tokens
        self.root = Path(root)
        self.long_trajectory = long_trajectory

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        token = self.tokens[index]
        images = np.load(self.root / f"{token}.npy")
        small = torch.load(self.root / f"{token}.pt", weights_only=True)
        image = (np.asarray(images, dtype=np.float32) / 255.0 - MEAN) / STD
        features = {key: small[key] for key in ("cam_K", "world_2_cam", "ego_status")}
        features.update(image=torch.from_numpy(image).permute(0, 3, 1, 2), scenario_token=token)
        targets = {"trajectory": small["trajectory"], "token": token}
        if self.long_trajectory:
            targets["trajectory_long"] = small["trajectory_long"]
        return features, targets


def make_dataset(source, config, future_frames, synthetic):
    """Build one driving split from its manifest and an optional sample cache."""
    rows = sorted(json.loads(Path(source.manifest).read_text()), key=lambda row: row["token"])
    tokens = [row["token"] for row in rows]
    if source.get("sample_cache"):
        return SampleCache(tokens, source.sample_cache, config.long_trajectory_additional_poses > 0), tokens

    scene_filter = SceneFilter(
        num_history_frames=4,
        num_future_frames=future_frames,
        frame_interval=1,
        has_route=True,
    )
    loader = training_scenes(source, scene_filter, sensor_config(config), synthetic)
    dataset = NavsimDataset(loader, [DrivoRFeatureBuilder(config)], [DrivoRTargetBuilder(config)],
                           cache_path=None, force_cache_computation=False)
    return dataset, tokens


def score_one(item):
    """Use DrivoR's native online scorer for one scene and its candidate pool."""
    return get_sub_score(item[0], item[1], False)[0]


class OnlineScorer:
    """Compute PDM supervision with a persistent CPU pool per training rank."""

    def __init__(self, paths, workers):
        self.paths = paths
        self.workers = workers
        self.pool = None

    def __call__(self, targets, proposals, test=False):
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"))
        arrays = proposals.detach().float().cpu().numpy()
        work = [(self.paths[token], array) for token, array in zip(targets["token"], arrays)]
        scores = np.stack(list(self.pool.map(score_one, work)))
        scores = torch.as_tensor(scores, dtype=torch.float32, device=proposals.device)
        pdm = scores[..., -1]
        return pdm, pdm.amax(-1), scores, None, None, None

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None


class LoopDriveLightningModule(pl.LightningModule):
    """Apply the paper's loop schedules and DrivoR's driving loss."""

    def __init__(self, config, recipe, student, metric_paths):
        super().__init__()
        self.config = config.config
        self.recipe = recipe
        self.model = LoopDriveModel(self.config, student_weights=student)
        self.loss = instantiate(config.loss)
        self.scoring = OnlineScorer(metric_paths, workers=8)

    def training_step(self, batch, batch_idx):
        features, targets = batch
        self.model.set_training_counts(self.global_step)
        prediction = self.model(features)
        losses = self.loss(targets, prediction, self.config, self.scoring)
        self.log("train/loss", losses["loss"], batch_size=len(targets["token"]))
        return losses["loss"]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.recipe.lr)
        steps = self.recipe.scheduler_steps
        warmup = int(steps * 0.1)
        ramp = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6, total_iters=warmup)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps - warmup)
        schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [ramp, cosine], milestones=[warmup])
        return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=schedule, interval="step"))

    def teardown(self, stage):
        self.scoring.close()


def main():
    """Load an explicit data layout and run the selected paper recipe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    recipe = config.recipes[args.recipe]
    layout = OmegaConf.load(args.data)
    torch.set_num_threads(1)
    pl.seed_everything(recipe.seed, workers=True)
    planner = planner_config(args.dino, config.long_trajectory_poses, config.training_selector)
    groups = []
    for name in recipe.sources:
        source = layout[name]
        synthetic = name.startswith("simscale_")
        for shard in source.get("shards", [source]):
            groups.append(make_dataset(shard, planner.config, 8 if synthetic else config.future_frames, synthetic))
    datasets, cohorts = zip(*groups)
    tokens = [token for cohort in cohorts for token in cohort]
    if len(tokens) != recipe.scenes or len(set(tokens)) != len(tokens):
        raise ValueError(f"Expected {recipe.scenes} unique training scenes, found {len(set(tokens))}.")
    metric_paths = json.loads(Path(layout.metric_paths).read_text())
    if set(tokens) - metric_paths.keys():
        raise ValueError("The metric cache index does not cover the training split.")
    print("NAVSIM_DATA_GATE_PASS", flush=True)

    batches = DataLoader(ConcatDataset(datasets), batch_size=recipe.batch_per_gpu, shuffle=True,
                         drop_last=True, num_workers=recipe.workers, pin_memory=True, prefetch_factor=1)
    module = LoopDriveLightningModule(planner, recipe, args.student, metric_paths)
    checkpoints = ModelCheckpoint(dirpath=args.output / "checkpoints", save_top_k=-1, save_last=True,
                                  filename="epoch{epoch:02d}-step{step}", every_n_epochs=1,
                                  auto_insert_metric_name=False)
    strategy = "ddp_find_unused_parameters_true" if recipe.gpus > 1 else "auto"
    trainer = pl.Trainer(accelerator="gpu", devices=recipe.gpus, strategy=strategy,
                         precision="16-mixed", max_epochs=recipe.epochs, max_steps=args.max_steps,
                         limit_val_batches=0, callbacks=[checkpoints], default_root_dir=args.output)
    trainer.fit(module, batches)


if __name__ == "__main__":
    main()
