"""LoopDrive's generate-then-select planner built on DrivoR, and its ablation variants."""

from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
from torch import nn

from navsim.agents.drivoR.drivor_model import DrivoRModel
from navsim.agents.drivoR.layers.utils.mlp import MLP
from navsim.agents.drivoR.transformer_decoder import Block

from .encoder import COUNT_RANGES, EVAL_COUNTS, LoopedImgEncoder, SegmentLoop, add_driving_lora
from .trajectory_decoder import ConstantGate, IntervalGate, LoopedScorerAttention, decode_trajectory, sample_count


# Ablation variants change switches of the full model ("main").
MAIN = dict(looped_encoder=True, looped_trajectory=True, looped_scorer=False, distilled=True, driving_lora=True,
            train_encoder=False, interval_cond=True, random_counts=True)
VARIANTS = {
    "main": {},
    "loop-trajectory": dict(looped_encoder=False),
    "loop-encoder": dict(looped_trajectory=False),
    "loop-all": dict(looped_scorer=True),
    "no-distill": dict(distilled=False),
    "frozen-encoder": dict(driving_lora=False),
    "full-finetune": dict(driving_lora=False, train_encoder=True),
    "fixed-counts": dict(random_counts=False),
    "no-interval-cond": dict(interval_cond=False),
}
TRAJECTORY_COUNTS = (2, 8)
SCORER_COUNTS, SCORER_SEED = (2, 8), 5


def variant_switches(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {', '.join(VARIANTS)}.")
    return {**MAIN, **VARIANTS[variant]}


def planner_config(dino_weights, long_trajectory_poses, selector):
    """Load the planner settings and apply the selected benchmark recipe."""
    cfg = OmegaConf.load(Path(__file__).with_name("planner.yaml"))
    cfg.config._set_flag("allow_objects", True)
    cfg.config.trajectory_sampling = instantiate(cfg.config.trajectory_sampling)
    cfg.config.image_backbone.model_weights = str(dino_weights)
    cfg.config.long_trajectory_additional_poses = long_trajectory_poses
    for key, value in selector.items():
        cfg.config[key] = value
    return cfg


class LoopDriveModel(DrivoRModel):
    """Keep DrivoR's scorer and replace the perception and trajectory stacks."""

    def __init__(self, config, student_weights=None, variant="main"):
        super().__init__(config)
        self.variant = variant
        self.switches = s = variant_switches(variant)
        d = config.tf_d_model
        if s["looped_trajectory"]:
            del self.trajectory_decoder, self.traj_head
            self.loop_block = Block(dim=d, num_heads=config.refiner_num_heads, proj_drop=.1, drop_path=.2, init_values=config.refiner_ls_values)
            self.gate = IntervalGate(4, d)
            self.head_ln = nn.LayerNorm(d)
            self.loop_head = MLP(d, config.tf_d_ffn, self.poses_num * self.state_size)
            if not s["interval_cond"]:
                self.gate = ConstantGate(4, d)
        self.train_k = 8
        self.infer_k = 8

        if s["looped_scorer"]:
            del self.scorer_attention
            self.scorer_attention = LoopedScorerAttention(d, config.refiner_num_heads, config.refiner_ls_values)

        if s["looped_encoder"]:
            blocks = list(self.image_backbone.model.lora_vit.blocks)
            student = SegmentLoop(blocks)
            if s["distilled"]:
                if student_weights is not None:
                    student.load_state_dict(torch.load(student_weights, map_location="cpu", weights_only=True), strict=True)
            elif student_weights is not None:
                raise ValueError(f"Variant {variant!r} takes no student weights.")
            if s["driving_lora"]:
                add_driving_lora(student)
            else:
                student.requires_grad_(s["train_encoder"])
            self.image_backbone = LoopedImgEncoder(self.image_backbone, student)
            if s["train_encoder"]:
                self.image_backbone.e.model.lora_vit.requires_grad_(True)

    @property
    def student(self):
        return self.image_backbone.student if self.switches["looped_encoder"] else None

    def encode_scene(self, features, batch_size):
        scene_features = []
        if self.num_cams > 0:
            img = features["image"] if "image" in features else features["camera_feature"]
            scene_features.append(self.image_backbone(img, self.scene_embeds.repeat(batch_size, 1, 1, 1)))
        if self.num_lidar > 0:
            scene_features.append(self.lidar_backbone(features["lidar_feature"], self.lidar_scene_embeds.repeat(batch_size, 1, 1, 1)))
        return torch.cat(scene_features, dim=1)

    def set_training_counts(self, step):
        """Set the encoder, trajectory, and scorer counts for the current update."""
        s = self.switches
        if s["looped_encoder"]:
            if s["random_counts"]:
                generator = torch.Generator().manual_seed(3 * 1_000_003 + int(step))
                self.student.counts = tuple(
                    lower + int(torch.randint(upper - lower + 1, (), generator=generator))
                    for lower, upper in COUNT_RANGES
                )
            else:
                self.student.counts = EVAL_COUNTS[10]
        if s["looped_trajectory"]:
            self.train_k = sample_count(step, TRAJECTORY_COUNTS) if s["random_counts"] else 8
        if s["looped_scorer"]:
            self.scorer_attention.train_k = sample_count(step, SCORER_COUNTS, seed=SCORER_SEED)

    def set_inference_counts(self, encoder_count, trajectory_count, scorer_count=8):
        """Choose the encoder allocation and the number of trajectory and scorer refinements."""
        if self.switches["looped_encoder"]:
            self.student.counts = EVAL_COUNTS[encoder_count]
        self.infer_k = trajectory_count
        if self.switches["looped_scorer"]:
            self.scorer_attention.infer_k = scorer_count

    def merge_adapters(self):
        """Fold the per-segment MLP LoRA into the encoder weights for inference."""
        if self.switches["looped_encoder"] and self.switches["driving_lora"]:
            self.student.merge_mlp_adapters()

    def decode(self, traj_tokens, scene_features, count):
        """Decode the final query states into DrivoR's trajectory representation."""
        features = decode_trajectory(
            self.loop_block, self.gate, self.head_ln, self.loop_head, traj_tokens, scene_features, count
        )
        batch_size, proposal_count = features.shape[:2]
        return features.reshape(batch_size, proposal_count, self.poses_num, self.state_size)

    def forward(self, features):
        """Generate the candidate pool and rank it with the scorer."""
        if not self.switches["looped_trajectory"]:
            return super().forward(features)  # DrivoR's trajectory decoder with the looped encoder
        ego_status = features["ego_status"].flatten(-2) if self._config.full_history_status else features["ego_status"][:, -1]
        ego_token = self.hist_encoding(ego_status)[:, None]
        traj_tokens = ego_token + self.init_feature.weight[None]
        B = ego_status.shape[0]
        scene_features = self.encode_scene(features, B)
        K = self.train_k if self.training else self.infer_k
        proposals = self.decode(traj_tokens, scene_features, K)
        output = dict(proposals=proposals, proposal_list=[proposals], scene_features=scene_features, ego_token=ego_token)
        N = proposals.shape[1]
        tr_out = self.scorer_attention(self.pos_embed(proposals.reshape(B, N, -1).detach()), scene_features) + ego_token
        pred_logit, pred_logit2, pas, pal, bev, ags, agl = self.scorer(proposals, tr_out)
        output.update(pred_logit=pred_logit, pred_logit2=pred_logit2, pred_agents_states=pas, pred_area_logit=pal,
                      bev_semantic_map=bev, agent_states=ags, agent_labels=agl)
        c = self._config
        pdm_score = (c.noc * pred_logit['no_at_fault_collisions'].sigmoid().log() + c.dac * pred_logit['drivable_area_compliance'].sigmoid().log()
                     + c.ddc * pred_logit['driving_direction_compliance'].sigmoid().log()
                     + (c.ttc * pred_logit['time_to_collision_within_bound'].sigmoid() + c.ep * pred_logit['ego_progress'].sigmoid()
                        + c.comfort * pred_logit['comfort'].sigmoid()).log())
        output["trajectory"] = proposals[torch.arange(B, device=proposals.device), torch.argmax(pdm_score, dim=1)]
        output["pdm_score"] = pdm_score
        return output
