"""Images with one bright dot each, and boxes around the dots."""

import numpy as np
import torch
from array_type import UInt8Array
from geometry import Box2DFormat, Boxes2D
from image_container import ArrayImageContainer, ChannelOrder, ImageBatch
from image_tools import ImageSize
from inference_engine import TensorRowGroups
from object_detection import PackedDetectionTensors
from object_detection_format import Coco80Class

from joint_detection.models import SharedImages

# (width, height) of each image and the position of its one bright dot.
SIZES: tuple[tuple[int, int], ...] = ((320, 240), (160, 200))
DOTS: tuple[tuple[int, int], ...] = ((250, 60), (30, 170))


def shared_images() -> SharedImages:
    batches: list[ImageBatch] = []
    for (width, height), (x, y) in zip(SIZES, DOTS, strict=True):
        pixels: UInt8Array = np.zeros((height, width, 3), dtype=np.uint8)
        pixels[y - 1 : y + 2, x - 1 : x + 2] = 255
        batches.append(ImageBatch.from_inputs([ArrayImageContainer(pixels, ChannelOrder.RGB)]))
    return SharedImages(batches)


def boxes_around_dots(counts: tuple[int, ...] = (1, 1)) -> PackedDetectionTensors:
    corners: list[list[float]] = [
        [x - 50.0, y - 50.0, x + 50.0, y + 50.0] for (x, y), count in zip(DOTS, counts, strict=True) if count
    ]
    total: int = len(corners)
    return PackedDetectionTensors(
        boxes=Boxes2D(torch.tensor(corners, dtype=torch.float64).reshape(-1, 4), Box2DFormat.XYXY),
        confidences=torch.ones(total),
        class_indices=torch.zeros(total, dtype=torch.int64),
        class_set=Coco80Class,
        image_sizes=tuple(ImageSize(width=width, height=height) for width, height in SIZES),
        row_groups=TensorRowGroups.from_counts(torch.tensor(counts), total),
    )
