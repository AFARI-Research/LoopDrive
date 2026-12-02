# Configurations

`imagenet.yaml`: distillation. `navtest.yaml`, `navhard.yaml`: driving recipes. `navval.yaml`: ablation evaluation. `hugsim.yaml`: HUGSIM evaluation.

## Training inputs

```yaml
metric_paths: /data/metric-paths.json
navtrain:
  manifest: /data/navtrain.json
  logs: /data/navsim_logs/trainval
  sensors: /data/sensor_blobs/trainval
trainval:
  manifest: /data/trainval.json
  logs: /data/navsim_logs/trainval
  sensors: /data/sensor_blobs/trainval
simscale_65k:
  manifest: /data/simscale/shard0-65k.json
  logs: /data/simscale/shard0/logs
  sensors: /data/simscale/shard0/sensors
simscale_134k:
  shards:
    - manifest: /data/simscale/shard0.json
      logs: /data/simscale/shard0/logs
      sensors: /data/simscale/shard0/sensors
    - manifest: /data/simscale/shard1.json
      logs: /data/simscale/shard1/logs
      sensors: /data/simscale/shard1/sensors
    - manifest: /data/simscale/shard2.json
      logs: /data/simscale/shard2/logs
      sensors: /data/simscale/shard2/sensors
```

Create the manifests with `manifest_loopdrive.py` and `metric_paths` with `cache_loopdrive.py`. SimScale 65k uses shard 0; 134k uses shards 0–2, with the [camera exclusions](https://github.com/valeoai/DrivoR/releases/download/Scaling/invalid_tokens_0.yaml) applied to shard 0 (`--exclude`).

## Evaluation inputs

```yaml
navtest:
  dataset_root: /data
  metric_cache: /data/navtest-metric-cache
  logs: /data/navsim_logs/test
  sensors: /data/sensor_blobs/test
navhard_two_stage:
  dataset_root: /data
  metric_cache: /data/navhard-metric-cache
  logs: /data/navhard/navsim_logs
  sensors: /data/navhard/sensor_blobs
  synthetic_scenes: /data/navhard/synthetic_scene_pickles
  synthetic_sensors: /data/navhard/synthetic_sensor_blobs
navval:
  dataset_root: /data
  metric_cache: /data/navval-metric-cache
  logs: /data/navsim_logs/trainval
  sensors: /data/sensor_blobs/trainval
```
