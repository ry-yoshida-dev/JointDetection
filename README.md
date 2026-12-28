# JointDetection

## Overview

`joint_detection` gives a tracker everything it associates objects by: for each frame, the detections and, when configured, an appearance embedding and a pose of every detection. One object runs all of it. The application passes images or a video and never calls a detector itself.

Three choices are independent, each a Hydra group:

| Group | Choices |
| ----- | ------- |
| `source`: finds the boxes | a detector of [ObjectDetection](https://github.com/ry-yoshida-dev/ObjectDetection) (`d_fine`, `rf_detr`, `yolox`, `rtmdet`, `ultralytics`, ...), or `rtmo`, which finds persons and their poses in one pass |
| `embedding` | `none`, or an encoder of ImageEncoding (`osnet`, `clip_reid`, `dinov2`) |
| `pose` | `none`, a top-down estimator of [PoseEstimation](https://github.com/ry-yoshida-dev/PoseEstimation) (`vitpose`, `rtmpose`, `rtmw`, `dwpose`), or `from_source` |

What is `none` costs nothing: its package is neither needed nor imported, no model is loaded and no thread waits for it. A combination that cannot work, such as `from_source` with a detector that gives only boxes, is refused before any weights are loaded.

The fourth group, `execution`, says how the models run. `pipelined` runs them at the same time: embedding and pose of a frame side by side while the source works on the next frames. `sequential` runs one after another and gives the same results.

The package holds no models, tracking or drawing.

## Installation

```bash
uv pip install "joint-detection[pose,embedding]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

`[pose]` installs PoseEstimation, for `pose` and for the `rtmo` source; `[embedding]` installs ImageEncoding. The sources `yolox` and `rtmdet` also need `object-detection[onnx]`, and `ultralytics` needs `object-detection[ultralytics]`, whose library and weights are under AGPL-3.0. Leave out what is not used. From a checkout, use `uv pip install ".[pose,embedding]"`.

## Usage

Detection and pose:

```yaml
# conf/config.yaml
defaults:
  - source: rf_detr
  - embedding: none
  - pose: vitpose
  - execution: pipelined
  - _self_

hydra:
  searchpath: [pkg://joint_detection.config, pkg://object_detection, pkg://pose_estimation]
```

Detection and embedding:

```yaml
defaults:
  - source: rf_detr
  - embedding: osnet
  - pose: none
  - execution: pipelined
  - _self_

hydra:
  searchpath: [pkg://joint_detection.config, pkg://object_detection, pkg://image_encoding]
```

For all three, name both and list all four packages in `searchpath`. The application is the same for each:

```python
from contextlib import closing

import hydra
from omegaconf import DictConfig

from joint_detection import JointDetectionConfig


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    detector = JointDetectionConfig.from_config(cfg).build()  # loads the configured models
    with closing(detector.iter_detect(video_frames)) as results:  # any iterable of images, read lazily
        for result in results:  # JointDetectionTensors, on the device, in frame order
            for frame in result.to_batch():  # NumPy, one JointDetectionResult per frame
                print(len(frame.detections), frame.keypoints.shape)
```

`detector.detect_images(images)` gives one result for a list of images of any sizes, processed as many at a time as `execution.batch_size` of the source. Everything is switched from the command line:

```bash
python app.py source=d_fine config/detr/d_fine@source=nano_coco source.detector.post_processing.confidence_threshold=0.3
python app.py source.detector.weights.name=/models/rf_detr source.detector.execution.device=cpu
python app.py source=rtmo pose=from_source
python app.py execution=sequential
```

The model sections (`source.detector`, `source.bottom_up`, `embedding.encoder`, `pose.top_down`) are the settings of the packages that own the models, so every field of theirs can be overridden, and their presets are chosen by name as above. An optional `model_downloader` section (with `hub_settings`) and `use_policy` section apply to every model.

`embedding.class_names` and `pose.class_names` say which classes the model runs on, `[person]` in the pose and Re-ID presets and all classes when empty. `embedding.is_l2_normalized` scales the embeddings of the encoder to unit length, as the Re-ID presets do, and is refused without one.

### Results

A result has one row per detection:

| Attribute | Value |
| --------- | ----- |
| `detections` | ObjectDetection's boxes, confidences, classes and image sizes |
| `embeddings`, `is_embedded` | (N, D) float32, and which rows have one |
| `keypoints`, `is_pose_estimated` | (N, K, 3) x, y in image pixels and confidence, and which rows have a pose |
| `keypoint_layout` | meaning of the K keypoints |
| `outputs` | `is_embedding_produced`, `is_pose_produced` |

Reading `embeddings` or `keypoints` that were not configured raises `LookupError`. A detection of a class the model does not run on has a row of zeros and False in the mask. A keypoint that was not located is zero with confidence 0. No value is NaN.

### Tracking

A frame goes into the `Detections` of SingleCameraTracker as it is; with embedding and pose configured:

```python
found = frame.detections
tracker.update(Detections(found.xyxy, found.confidences, found.class_indices, frame.embeddings, frame.keypoints))
```

`detector.outputs` says beforehand what frames will carry, to compare with what the tracker needs. `detector.licenses` holds the license of the weights of each loaded model.

### Speed

Pipelined execution reaches the rate of the slowest model instead of the sum of all, as long as the models do not wait for the same processor. With stages of fixed duration (detector 20 ms, embedding 15 ms, pose 25 ms) it gives 35 frames per second instead of 14, and frames arriving at 30 per second leave after 58 ms, while sequential execution falls behind without limit. Models sharing one GPU compete for it, so the gain there is only the time the GPU would otherwise idle, and can be nothing. On Apple Silicon (MPS) `pipelined` runs the models one after another like `sequential`, because PyTorch aborts when several threads use MPS; for the same reason, run one stream at a time there. When frames come faster than the models run, the queues fill and each frame waits longer than in sequential execution: read a live camera at a rate the models reach. Embedding and pose run once on the detections of all frames that already wait for them, as many as fit in one call of the model (its `execution.batch_size`, half of it with the flip test); `execution.parameters.is_region_batched=false` turns this off. `execution.parameters.max_batch_size` lets the source take frames that already wait together too, up to the `execution.batch_size` of the detector, which is 1 in some presets. Neither ever waits for more frames.

The presets `rf_detr_fast`, `osnet_fast` and `vitpose_fast` run in float16, which needs a GPU, and `vitpose_fast` skips the flip test:

```bash
python app.py source=rf_detr_fast embedding=osnet_fast pose=vitpose_fast
```

Together they halve the time of a frame with 10 detections, from 333 to about 160 ms on an Apple M4 (RF-DETR nano, OSNet, ViTPose base-simple). On 400 images of COCO val2017:

| Model | Usual | Fast |
| ----- | ----- | ---- |
| ViTPose base-simple, keypoint AP in true boxes | 79.5 | 78.9 |
| ViTPose++ base, keypoint AP in true boxes | 81.4 | 80.8 |
| RF-DETR nano, person box AP | 61.2 | 61.2 |
| OSNet, mean cosine similarity to the usual embedding | 1 | 0.99998 |

The loss in pose comes from the flip test; float16 alone changes at most 0.1 AP. For any other model that PyTorch runs, set `execution.precision=float16` in its section, and `pose.top_down.is_flip_test=false` for any top-down estimator.

On Apple Silicon, RTMPose runs on the CPU unless told otherwise. `rtmpose_coreml` runs it with Core ML, always 16 crops at a time, since Core ML prepares anew whenever the number of crops changes:

```bash
python app.py source=rf_detr_fast embedding=osnet_fast pose=rtmpose_coreml
```

On an Apple M4, with photos of COCO val2017 as frames (5 detections on average, RTMPose-m), it takes 63 ms per frame instead of 123, with the same keypoint AP of 78.0. Crops missing to 16 are computed all the same, so the CPU can be faster where only one or two persons are visible. For another model or crowd size, set `pose.top_down.execution.onnx_runtime.accelerator=coreml` and `coreml.fixed_batch_size` next to it.
