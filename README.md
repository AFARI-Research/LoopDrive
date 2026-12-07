<div align="center">
<img src="assets/loopdrive-wordmark.png" alt="LoopDrive" width="500">

<h1>LoopDrive: Compact End-to-End Autonomous Driving with Selectively Looped Transformers</h1>

<strong>Haodi Weng<sup>1,6,&#42;</sup></strong>, <strong>Bohan Li<sup>2,6,&#42;</sup></strong>, <strong>Tong Zhao<sup>3,6,&#42;</sup></strong>, <strong>Dongcheng Luo<sup>4,6,&#42;</sup></strong>, <strong>Zhenxin Diao<sup>5,6,&#42;</sup></strong>, <strong>Xiwu Chen<sup>6</sup></strong>, <strong>Feiyang Tan<sup>6</sup></strong>, <strong>Hangning Zhou<sup>6</sup></strong>, <strong>Hao Zhao<sup>7,✉</sup></strong>

<sup>1</sup>The Hong Kong Polytechnic University &nbsp;&nbsp; <sup>2</sup>Shanghai Jiao Tong University &nbsp;&nbsp; <sup>3</sup>Tongji University &nbsp;&nbsp; <sup>4</sup>Communication University of China<br>
<sup>5</sup>Beijing Institute of Technology &nbsp;&nbsp; <sup>6</sup>Afari Intelligent Drive &nbsp;&nbsp; <sup>7</sup>Tsinghua University

<sup>&#42;</sup>Work done during an internship at Afari Intelligent Drive. &nbsp;&nbsp; <sup>✉</sup>Corresponding author.<br>
Contact: Haodi Weng (hello@vweng.org), Hao Zhao (zhaohao@air.tsinghua.edu.cn)

[![arXiv](https://img.shields.io/badge/arXiv-2612.06316-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.06316)
[![Project Page](https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-2C5282?style=flat)](https://victorvv-1024.github.io/LoopDrive/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-FFD21E?style=flat)](https://huggingface.co/AFARI-Research/LoopDrive)
[![ModelScope](https://img.shields.io/badge/ModelScope-Weights-624AFF?style=flat)](https://modelscope.cn/models/AFARI/LoopDrive)
</div>

LoopDrive is a compact camera-based end-to-end planner built on DrivoR.

- **Selective looping**: the perception encoder and trajectory decoder are looped with shared blocks; the scorer keeps DrivoR's separate layers.
- **Two-stage training**: the looped encoder is distilled from DINOv2 on ImageNet, then adapted to driving with LoRA.
- **Compact**: 48% fewer parameters and 16.5% less compute than DrivoR.

![LoopDrive framework showing the looped encoder and trajectory decoder and the independent trajectory scorer](assets/framework.png)

## Installation

```bash
git clone https://github.com/AFARI-Research/LoopDrive.git
cd LoopDrive
conda env create -f environment.yml
conda activate loopdrive
bash scripts/setup_navsim.sh

export LOOPDRIVE_ROOT="$PWD"
export NAVSIM_DEVKIT_ROOT="$LOOPDRIVE_ROOT/.deps/navsim-navtest"
```

## Data and weights

Download the NAVSIM data as described in the [NAVSIM installation guide](https://github.com/autonomousvision/navsim/blob/main/docs/install.md), and set the data paths:

```bash
export OPENSCENE_DATA_ROOT=/path/to/dataset
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NAVSIM_EXP_ROOT="$LOOPDRIVE_ROOT/outputs/navsim"
```

Download the DINOv2 ViT-S weights and set `DINO_WEIGHTS` to the printed path:

```bash
python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("timm/vit_small_patch14_reg4_dinov2.lvd142m", "model.safetensors", revision="eaffc35d4892ea5e5be5c2d7d1fbf0d27b50890b"))'
```

Download the LoopDrive checkpoints from [Hugging Face](https://huggingface.co/AFARI-Research/LoopDrive) or [ModelScope](https://modelscope.cn/models/AFARI/LoopDrive):

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("AFARI-Research/LoopDrive", local_dir="checkpoints")'
```

## Training

Distill the looped encoder on ImageNet:

```bash
torchrun --nproc-per-node=8 -m navsim.planning.script.distill_loopdrive \
  --config configs/imagenet.yaml --imagenet /path/to/imagenet \
  --dino "$DINO_WEIGHTS" --output outputs/distillation
```

Train the planner ([data layout](configs/README.md#training-inputs)):

```bash
python -m navsim.planning.script.manifest_loopdrive \
  --split trainval --logs "$OPENSCENE_DATA_ROOT/navsim_logs/trainval" \
  --output outputs/manifests/trainval.json

python -m navsim.planning.script.cache_loopdrive \
  --config configs/navtest.yaml --recipe trainval \
  --data /path/to/train-layout.yaml --output outputs/train-metrics

python -m navsim.planning.script.train_loopdrive \
  --config configs/navtest.yaml --recipe trainval \
  --data /path/to/train-layout.yaml --dino "$DINO_WEIGHTS" \
  --student outputs/distillation/student.pt --output outputs/navtest-trainval
```

Recipes are in `configs/navtest.yaml` (NAVSIM v1) and `configs/navhard.yaml` (NAVSIM v2).

## Evaluation

Build the metric caches ([evaluation layout](configs/README.md#evaluation-inputs)):

```bash
# navtest (NAVSIM v1)
NAVSIM_V1="$LOOPDRIVE_ROOT/.deps/navsim-navtest"
PYTHONPATH="$NAVSIM_V1:$NAVSIM_V1/nuplan-devkit" python "$NAVSIM_V1/navsim/planning/script/run_metric_caching.py" \
  train_test_split=navtest cache.cache_path=/path/to/navtest-metric-cache

# navhard (NAVSIM v2)
NAVSIM_V2="$LOOPDRIVE_ROOT/.deps/navsim-navhard"
PYTHONPATH="$NAVSIM_V2:$NAVSIM_V2/nuplan-devkit" python "$NAVSIM_V2/navsim/planning/script/run_metric_caching.py" \
  train_test_split=navhard_two_stage metric_cache_path=/path/to/navhard-metric-cache
```

Evaluate a checkpoint:

```bash
export EVAL_LAYOUT=/path/to/eval-layout.yaml
export CKPT_DIR="$LOOPDRIVE_ROOT/checkpoints/weights"

bash scripts/eval_navtest.sh --data "$EVAL_LAYOUT" --dino "$DINO_WEIGHTS" \
  --checkpoint "$CKPT_DIR/navtest-trainval-best.ckpt" --output outputs/navtest-eval

bash scripts/eval_navhard.sh --data "$EVAL_LAYOUT" --dino "$DINO_WEIGHTS" \
  --checkpoint "$CKPT_DIR/navhard-navtrain-best.ckpt" --output outputs/navhard-eval
```

For HUGSIM, see [hugsim/README.md](hugsim/README.md). For parameters, latency and GFLOPs, use `scripts/benchmark_efficiency.sh`.

## Results and checkpoints

### NAVSIM v1 · navtest

| Training data | PDMS | Checkpoint |
| :--- | ---: | :--- |
| navtrain | 93.0 | [`navtest-navtrain-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-navtrain-best.ckpt) |
| trainval | 93.8 | [`navtest-trainval-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-trainval-best.ckpt) |
| trainval + SimScale 65k | 94.2 | [`navtest-simscale65k-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale65k-best.ckpt) |
| trainval + SimScale 134k | **94.4** | [`navtest-simscale134k-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale134k-best.ckpt) |

### NAVSIM v2 · navhard

| Training data | EPDMS | Checkpoint |
| :--- | ---: | :--- |
| navtrain | 48.6 | [`navhard-navtrain-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-navtrain-best.ckpt) |
| navtrain + SimScale 65k | 52.8 | [`navhard-simscale65k-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale65k-best.ckpt) |
| navtrain + SimScale 134k | **54.0** | [`navhard-simscale134k-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale134k-best.ckpt) |

Navhard EPDMS varies across seeds and epochs, as also observed for DrivoR ([issue #31](https://github.com/valeoai/DrivoR/issues/31)).

### Ablations

Trained on navtrain and evaluated on navval (navtrain scenes from the official validation logs).

| Variant | `--variant` | navval PDMS | Checkpoint |
| :--- | :--- | ---: | :--- |
| LoopDrive | `main` | **91.5** | [`navhard-navtrain-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-navtrain-best.ckpt) |
| Loop the trajectory decoder only (12-layer ViT-S encoder) | `loop-trajectory` | 91.0 | [`ablation-loop-trajectory-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/ablation-loop-trajectory-best.ckpt) |
| Loop the encoder only (DrivoR trajectory decoder) | `loop-encoder` | 91.0 | [`ablation-loop-encoder-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/ablation-loop-encoder-best.ckpt) |
| Loop the encoder, trajectory decoder and scorer | `loop-all` | 90.9 | [`ablation-loop-all-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/ablation-loop-all-best.ckpt) |
| No distillation | `no-distill` | 87.5 | [`ablation-no-distill-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/ablation-no-distill-best.ckpt) |
| Frozen encoder, no LoRA | `frozen-encoder` | 86.3 | [`ablation-frozen-encoder-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/ablation-frozen-encoder-best.ckpt) |
| Full fine-tuning, no LoRA | `full-finetune` | 89.5 | [`ablation-full-finetune-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/ablation-full-finetune-best.ckpt) |
| Fixed loop counts | `fixed-counts` | 91.0 | [`ablation-fixed-counts-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/ablation-fixed-counts-best.ckpt) |
| No interval conditioning | `no-interval-cond` | 90.3 | [`ablation-no-interval-cond-best.ckpt`](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/ablation-no-interval-cond-best.ckpt) |

```bash
NAVSIM_V1="$LOOPDRIVE_ROOT/.deps/navsim-navtest"
python -m navsim.planning.script.navval_split --output outputs/navval-split
PYTHONPATH="$NAVSIM_V1:$NAVSIM_V1/nuplan-devkit" python "$NAVSIM_V1/navsim/planning/script/run_metric_caching.py" \
  "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$LOOPDRIVE_ROOT/outputs/navval-split]" \
  train_test_split=navval cache.cache_path=/path/to/navval-metric-cache

bash scripts/eval_navval.sh --data "$EVAL_LAYOUT" --dino "$DINO_WEIGHTS" --variant loop-encoder \
  --checkpoint "$CKPT_DIR/ablation-loop-encoder-best.ckpt" --output outputs/navval-loop-encoder
```

### Encoder loop counts

S / M / L / Max run the encoder 8 / 10 / 12 / 15 times (234.9 / 292.4 / 350.0 / 436.3 GFLOPs). M is the default; for the others set `encoder_count` in `configs/navtest.yaml` or `configs/navhard.yaml`. Scores link to the checkpoints.

| Benchmark | Training data | S | M | L | Max |
| :--- | :--- | ---: | ---: | ---: | ---: |
| navtest | navtrain | [92.7](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-navtrain-s-best.ckpt) | [93.0](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-navtrain-best.ckpt) | [93.1](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-navtrain-best.ckpt) | [93.1](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-navtrain-max-best.ckpt) |
| navtest | trainval | [93.8](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-trainval-best.ckpt) | [93.8](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-trainval-best.ckpt) | [94.0](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-trainval-best.ckpt) | [94.0](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-trainval-max-best.ckpt) |
| navtest | trainval + SimScale 65k | [93.9](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale65k-best.ckpt) | [94.2](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale65k-best.ckpt) | [94.4](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale65k-l-best.ckpt) | [94.3](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale65k-best.ckpt) |
| navtest | trainval + SimScale 134k | [94.1](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale134k-best.ckpt) | [94.4](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale134k-best.ckpt) | [94.4](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale134k-best.ckpt) | [94.4](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navtest-simscale134k-max-best.ckpt) |
| navhard | navtrain | [48.0](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-navtrain-s-best.ckpt) | [48.6](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-navtrain-best.ckpt) | [48.4](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-navtrain-l-best.ckpt) | [48.0](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-navtrain-max-best.ckpt) |
| navhard | navtrain + SimScale 65k | [51.1](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale65k-s-best.ckpt) | [52.8](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale65k-best.ckpt) | [52.6](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale65k-l-best.ckpt) | [53.2](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale65k-max-best.ckpt) |
| navhard | navtrain + SimScale 134k | [53.0](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale134k-s-best.ckpt) | [54.0](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale134k-best.ckpt) | [54.2](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale134k-l-best.ckpt) | [54.5](https://huggingface.co/AFARI-Research/LoopDrive/resolve/main/weights/navhard-simscale134k-max-best.ckpt) |

## Qualitative results

DrivoR is shown on the left and LoopDrive on the right.

**navtest, sharp right turn.** DrivoR's selected plan leaves the drivable area; LoopDrive's stays on the road.

![Selected plans and candidate trajectories at a sharp right turn](assets/navtest-sharp-right-turn.gif)

**navtest, bend with a parked car.** DrivoR's selected plan hits the parked vehicle; LoopDrive's clears it.

![Selected plans and candidate trajectories around a bend with a parked car](assets/navtest-bend-with-parked-car.gif)

**navhard stage 1, along the kerb.** DrivoR's plan collides with a roadside object; LoopDrive's clears it.

![Top-down view of the selected Stage 1 plans near a roadside object](assets/navhard-stage-1-roadside-object.gif)

**navhard stage 2, curve from a perturbed start.** DrivoR's plan leaves the drivable area; LoopDrive's stays on the road.

![Top-down view of the selected Stage 2 plans from a perturbed start on a curve](assets/navhard-stage-2-perturbed-curve.gif)

**HUGSIM, lead car slowing down.** DrivoR rear-ends the red sedan; LoopDrive brakes and completes the route.

![Closed-loop comparison as a red sedan ahead slows down](assets/hugsim-lead-car-braking.gif)

**HUGSIM, stopped lead car.** Both planners eventually collide, but LoopDrive drives farther along the route.

![Closed-loop comparison showing the initial rear-end collision and LoopDrive farther along the route](assets/hugsim-later-collision.gif)

## BibTeX

```bibtex
@misc{weng2026loopdrive,
  title={LoopDrive: Compact End-to-End Autonomous Driving with Selectively Looped Transformers},
  author={Weng, Haodi and Li, Bohan and Zhao, Tong and Luo, Dongcheng and Diao, Zhenxin and Chen, Xiwu and Tan, Feiyang and Zhou, Hangning and Zhao, Hao},
  year={2026},
  eprint={2612.06316},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```

## Acknowledgement

We thank the [NAVSIM](https://github.com/autonomousvision/navsim) and [HUGSIM](https://github.com/valeoai/HUGSIM_garage) teams for releasing their benchmarks and evaluation tools.

LoopDrive builds on [DrivoR](https://github.com/valeoai/DrivoR). We also acknowledge [DINOv2](https://github.com/facebookresearch/dinov2) and [SimScale](https://github.com/OpenDriveLab/SimScale).
