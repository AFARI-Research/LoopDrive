# HUGSIM

This directory connects LoopDrive to Garage's closed-loop simulator. The simulator provides the DrivoR camera preprocessing and the controller. `configs/hugsim.yaml` specifies the HUGSIM selector.

Check out the [pinned Garage revision](https://github.com/valeoai/HUGSIM_garage/tree/c18814c0ef2b1cfdeabe33506a5d345cfbb83cbc) and prepare its `prechallenge345` dataset. Install the bridge into `$GARAGE/agents/loopdrive` and add `"loopdrive"` to `AGENTS` in Garage's `agents/_navsim/__init__.py`.

```bash
export GARAGE=/path/to/HUGSIM_garage
mkdir -p "$GARAGE/agents/loopdrive"
cp "$LOOPDRIVE_ROOT/hugsim/spec.py" "$LOOPDRIVE_ROOT/hugsim/launch.sh" "$GARAGE/agents/loopdrive/"
chmod +x "$GARAGE/agents/loopdrive/launch.sh"

export GARAGE LOOPDRIVE_ROOT
export HUGSIM_AD_LOOPDRIVE="$GARAGE/agents/loopdrive/launch.sh"
export LOOPDRIVE_NAVSIM_ROOT="$LOOPDRIVE_ROOT/.deps/navsim-navtest"
export LOOPDRIVE_HUGSIM_CONFIG="$LOOPDRIVE_ROOT/configs/hugsim.yaml"
export LOOPDRIVE_DINO_WEIGHTS="$DINO_WEIGHTS"
export LOOPDRIVE_PYTHON=/path/to/loopdrive/bin/python
export HUGSIM_AGENT_CKPTS=/path/to/garage-checkpoints
export HUGSIM_DATA=/path/to/garage-data
export HUGSIM_OUT=/path/to/garage-output
mkdir -p "$HUGSIM_AGENT_CKPTS/loopdrive"
ln -s "$CKPT_DIR/navtest-trainval-best.ckpt" "$HUGSIM_AGENT_CKPTS/loopdrive/model.ckpt"

bash "$LOOPDRIVE_ROOT/scripts/eval_hugsim.sh" 0:1
```

The aggregator reads RC and HD-Score from each official scenario and reports the four difficulty means. The overall value averages all 345 episodes. Garage's controller uses a wall-clock budget and some traffic routes are sampled, so RC and HD-Score can vary substantially between runs.
