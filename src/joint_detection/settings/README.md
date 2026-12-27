# settings

## Overview

The `source`, `embedding` and `pose` sections of a configuration. Each holds the settings of the model it names, a class of the package owning the model; without one, there is no embedding or pose. Only `pose` has a `backend`, since poses may also come from the source.

## Components

| Component | Description |
| --------- | ----------- |
| [source.py](./source.py) | `SourceSettings`, with the class set and classes of the boxes. |
| [embedding.py](./embedding.py) | `EmbeddingSettings`, with the classes that get an embedding and whether it is scaled to unit length. |
| [pose_backend.py](./pose_backend.py) | `PoseBackend`: none, from the source, or a top-down estimator. |
| [pose.py](./pose.py) | `PoseSettings`, with the classes that get a pose. |
