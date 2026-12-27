# tiny_models

## Overview

Models of ObjectDetection, ImageEncoding and PoseEstimation with random or no weights, written to files and loaded like real ones.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `tiny_detector`: a YOLOS checkpoint with random weights. `OneBoxDetector`: one car in every image, without a file. |
| [encoder.py](./encoder.py) | `tiny_encoder`: a ResNet checkpoint with random weights. |
| [rtmo.py](./rtmo.py) | `dot_rtmo`: an RTMO model with one person around the brightest pixel. |
| [rtmpose.py](./rtmpose.py) | `dot_rtmpose`: an RTMPose model with its peaks at the brightest pixel. |
