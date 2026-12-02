"""NAVSIM adapter for evaluating a trained LoopDrive checkpoint."""

import torch

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder
from navsim.common.dataclasses import SensorConfig, Trajectory

from .model import LoopDriveModel


SENSORS = ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_r0", "cam_r1", "cam_r2", "cam_b0", "lidar_pc")


def sensor_config(config):
    """Select the camera history and sensors specified by DrivoR."""
    return SensorConfig(**{name: list(config[name]) for name in SENSORS})


class LoopDriveAgent(AbstractAgent):
    """Construct the paper model or an ablation variant and load all checkpoint parameters."""

    def __init__(self, config, checkpoint, encoder_count=10, trajectory_count=8, variant="main", scorer_count=8):
        super().__init__(config.trajectory_sampling)
        self.config = config
        self.trajectory_sampling = config.trajectory_sampling
        self.model = LoopDriveModel(config, variant=variant)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        self.model.load_state_dict({key.removeprefix("model."): value for key, value in state.items()}, strict=True)
        self.model.set_inference_counts(encoder_count, trajectory_count, scorer_count)
        self.model.merge_adapters()
        self.feature_builder = DrivoRFeatureBuilder(config=config)

    def name(self):
        return self.__class__.__name__

    def initialize(self):
        return None

    def get_sensor_config(self):
        return sensor_config(self.config)

    def get_feature_builders(self):
        return [self.feature_builder]

    def get_target_builders(self):
        return []

    def forward(self, features):
        return self.model(features)

    @torch.inference_mode()
    def compute_trajectory(self, agent_input):
        """Run the planner in FP32 and return its highest-scoring proposal."""
        device = next(self.model.parameters()).device
        batch = {key: value.unsqueeze(0).to(device=device, dtype=torch.float32)
                 for key, value in self.feature_builder.compute_features(agent_input).items()}
        trajectory = self.model(batch)["trajectory"][0]
        return Trajectory(trajectory.cpu().numpy(), self.trajectory_sampling)
