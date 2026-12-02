"""Run LoopDrive in HUGSIM through Garage."""

import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from navsim.planning.script.evaluate_loopdrive import load_agent

from .._drivor.client import drivor_choice, parse_drivor
from .._navsim.common import Trajectory
from .._navsim.policy import AgentSpec


class GaragePlanner(torch.nn.Module):
    """Convert the selected NAVSIM trajectory to Garage's trajectory type."""

    def __init__(self, planner):
        super().__init__()
        self.planner = planner

    @property
    def model(self):
        return self.planner.model

    def compute_trajectory(self, agent_input):
        trajectory = self.planner.compute_trajectory(agent_input)
        return Trajectory(np.asarray(trajectory.poses, dtype=np.float64))


def build_loopdrive(paths):
    """Load the released planner with the paper's fixed HUGSIM selector."""
    path = Path(os.environ["LOOPDRIVE_HUGSIM_CONFIG"])
    config = OmegaConf.load(path)
    navsim = OmegaConf.load(path.with_name(config.navsim_config))
    navsim.selector = config.selector
    return GaragePlanner(load_agent(navsim, os.environ["LOOPDRIVE_DINO_WEIGHTS"], paths["ckpt"]))


SPEC = AgentSpec(
    "loopdrive",
    {"ckpt": "loopdrive/model.ckpt"},
    build_loopdrive,
    parse_drivor,
    "compute_trajectory",
    False,
    lambda agent: agent.model,
    drivor_choice,
    fp32=True,
)
