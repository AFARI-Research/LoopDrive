# DrivoR

The baseline planner, feature and target builders, image encoder, decoder, and driving loss are included from the [public DrivoR source](https://github.com/valeoai/DrivoR/tree/fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a) under the included [Apache 2.0 license](LICENSE). `agent.yaml` contains the baseline configuration. `scenes.py` adapts official NAVSIM scene loading to the SimScale training shards.

LoopDrive uses these components and keeps its own planner settings in [`planner.yaml`](../loopdrive/planner.yaml). Local adaptations expose the image backbone for distillation, handle the four-second SimScale targets, and use the official NAVSIM simulator interfaces.
