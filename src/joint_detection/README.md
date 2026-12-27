# joint_detection

## Overview

Detections with an optional embedding and pose of each, from configured models run concurrently.

## Components

| Component | Description |
| --------- | ----------- |
| [configuration.py](./configuration.py) | `JointDetectionConfig`, built from a Hydra config: which models run and how. It refuses impossible combinations and builds the detector. |
| [detector.py](./detector.py) | `JointDetector`, the object an application calls with images. |
| [outputs.py](./outputs.py) | `JointOutputs`, whether embeddings and poses are produced. |
| [extra.py](./extra.py) | `Extra`, the optional packages, checked when a configuration names their models. |
| [settings/](./settings/README.md) | Where boxes, embeddings and poses come from. |
| [models/](./models/README.md) | The loaded models behind two interfaces. |
| [execution/](./execution/README.md) | Running the models over a stream, sequentially or pipelined. |
| [results/](./results/README.md) | What a frame gives. |
| [config/](./config/README.md) | Hydra groups. |
