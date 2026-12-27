# models

## Overview

The loaded models behind two interfaces: a box source finds detections in images, and a region describer gives a row of numbers, an embedding or keypoints, for each detection. Images are uploaded once per device and boxes stay there between models.

## Components

| Component | Description |
| --------- | ----------- |
| [box_source.py](./box_source.py) | `BoxSource`, the interface of models that find boxes. |
| [box_sources/](./box_sources/README.md) | Its implementations. |
| [region_describer.py](./region_describer.py) | `RegionDescriber`, the interface of models that give one row per box. |
| [region_describers/](./region_describers/README.md) | Its implementations. |
| [region_stage.py](./region_stage.py) | `RegionStage`: runs a region describer on the detections of its classes and aligns the rows with all detections. |
| [shared_images.py](./shared_images.py) | `SharedImages`: images uploaded once to each device. |
| [keypoint_values.py](./keypoint_values.py) | Poses as one (N, K, 3) tensor without NaN. |
| [joint_models.py](./joint_models.py) | `JointModels`: the loaded models of one configuration, which an executor runs. |
| [loader.py](./loader.py) | `ModelLoader`: loads what a configuration names, importing only the packages it needs. |
