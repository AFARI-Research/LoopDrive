# loopdrive

`agent.py` loads the training checkpoint and exposes NAVSIM inference. `model.py` connects the perception encoder, trajectory decoder, and trajectory scorer using `planner.yaml`, and builds the ablation variants from one set of switches. `encoder.py` contains the five segments and driving LoRA. `trajectory_decoder.py` contains the shared decoder block's interval conditioning and repeat schedule, and the looped scorer and constant gate used by the ablations.
