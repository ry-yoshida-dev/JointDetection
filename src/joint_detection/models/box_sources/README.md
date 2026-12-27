# box_sources

## Overview

The models that find boxes. Each is imported only when a configuration names it.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `DetectorBoxSource`: ObjectDetection detectors. |
| [bottom_up.py](./bottom_up.py) | `BottomUpBoxSource`: PoseEstimation bottom-up estimators, whose persons come with poses. |
