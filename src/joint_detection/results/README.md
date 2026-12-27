# results

## Overview

Detections with aligned rows of embeddings and keypoints, on the device or as NumPy arrays. Every form has the same attributes.

## Components

| Component | Description |
| --------- | ----------- |
| [fields.py](./fields.py) | `JointDetectionFields`, the attributes every form shares. |
| [tensors.py](./tensors.py) | `JointDetectionTensors`: consecutive images on the device, as the detector gives them. |
| [batch.py](./batch.py) | `JointDetectionBatch`: the same as NumPy arrays, a sequence of images. |
| [image.py](./image.py) | `JointDetectionResult`: one image of a batch. |
| [aligned_rows.py](./aligned_rows.py) | `AlignedRows`: values with one row per detection, and which rows are present. |
