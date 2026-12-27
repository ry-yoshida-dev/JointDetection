# config

## Overview

Hydra groups, found with `pkg://joint_detection.config` in `hydra.searchpath`. The files name a preset of the package that owns the model and add only what this package needs, so add `pkg://object_detection`, `pkg://pose_estimation` and `pkg://image_encoding` for the models used.

## Components

| Component | Description |
| --------- | ----------- |
| [source/](./source) | One file per detector family of ObjectDetection, and `rtmo`. |
| [embedding/](./embedding) | `none`, `from_source`, the person Re-ID encoders `osnet` and `clip_reid`, and `dinov2` for any class. |
| [pose/](./pose) | `none`, `from_source`, and the top-down estimators `vitpose`, `rtmpose`, `rtmw` and `dwpose`. |
| [execution/](./execution) | `pipelined` and `sequential`. |

## Examples

Another preset of the same family is chosen by its path in the owning package:

```bash
python app.py source=d_fine config/detr/d_fine@source=nano_coco
python app.py pose=rtmpose config/top_down/rtmpose@pose=l_body7_384x288
```
