# tiny_models

## Overview

Models of ObjectDetection and PoseEstimation without weights, whose outputs follow the brightest pixel or are fixed.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `OneBoxDetector`: one car in every image. |
| [rtmo.py](./rtmo.py) | `DotRtmo`: an RTMO graph with one person around the brightest pixel. |
| [rtmpose.py](./rtmpose.py) | `DotRtmPose`: an RTMPose graph with its peaks at the brightest pixel. |
