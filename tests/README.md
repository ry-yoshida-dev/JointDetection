# tests

## Overview

Tests on stub models of known duration and on tiny modules, without real weights. After every test, no pipeline thread may be left.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The check for threads left behind. |
| [stub_models/](./stub_models/README.md) | Models of known duration, for testing execution. |
| [tiny_models/](./tiny_models/README.md) | Models of the other packages without weights, for testing the adapters. |
| [scene.py](./scene.py) | Images with one bright dot each, and boxes around the dots. |
| [test_detector.py](./test_detector.py) | `JointDetector`: dividing images among batches, and the images it refuses. |
| [test_execution.py](./test_execution.py) | Every combination of outputs in both modes, order, concurrency, batching, errors and early closing. |
| [test_channel.py](./test_channel.py) | The queue between threads. |
| [test_results.py](./test_results.py) | Results on the device and the host, rows without a value, and outputs that were not configured. |
| [test_configuration.py](./test_configuration.py) | Every Hydra group, impossible combinations and optional packages. |
| [test_loading.py](./test_loading.py) | Every kind of model loaded from a configuration, and the licenses of the weights. |
| [test_box_and_pose_adapters.py](./test_box_and_pose_adapters.py) | ObjectDetection and PoseEstimation behind the interfaces. |
| [test_encoder_adapter.py](./test_encoder_adapter.py) | ImageEncoding behind the interface. |
