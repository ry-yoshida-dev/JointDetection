# settings

## Overview

The `source`, `embedding` and `pose` sections of a configuration. Each has a `backend`, which says where the output comes from, and holds the settings of the model that backend needs, a class of the package owning the model.

## Components

| Component | Description |
| --------- | ----------- |
| [source_backend.py](./source_backend.py) | `SourceBackend`: detector or bottom-up pose estimator, and what each gives besides boxes. |
| [source.py](./source.py) | `SourceSettings`, with the label set and classes of the boxes. |
| [embedding_backend.py](./embedding_backend.py) | `EmbeddingBackend`: none, from the source, or an encoder. |
| [embedding.py](./embedding.py) | `EmbeddingSettings`, with the classes that get an embedding. |
| [pose_backend.py](./pose_backend.py) | `PoseBackend`: none, from the source, or a top-down estimator. |
| [pose.py](./pose.py) | `PoseSettings`, with the classes that get a pose. |
