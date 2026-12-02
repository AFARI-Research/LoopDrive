# Evaluation scripts

Run these scripts after the [installation](../README.md#installation). Checkpoint filenames are listed in [Results and checkpoints](../README.md#results-and-checkpoints).

| Script | Evaluation |
| --- | --- |
| `eval_navtest.sh` | NAVSIM navtest |
| `eval_navhard.sh` | NAVSIM navhard |
| `eval_navval.sh` | navval ablations. Pass the checkpoint's `--variant`. |
| `eval_hugsim.sh` | HUGSIM. Pass the Garage worker slots, such as `0:1`. |
| `benchmark_efficiency.sh` | Inference compute, latency, and memory |

HUGSIM and efficiency use `navtest-trainval-best.ckpt`.
