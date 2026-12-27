# region_describers

## Overview

The models that describe the region inside each box. Each is imported only when a configuration names it.

## Components

| Component | Description |
| --------- | ----------- |
| [top_down.py](./top_down.py) | `TopDownRegionDescriber`: keypoints from PoseEstimation top-down estimators. |
| [encoder.py](./encoder.py) | `EncoderRegionDescriber`: embeddings of the crops from ImageEncoding encoders. |
