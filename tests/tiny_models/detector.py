from collections.abc import Sequence
from pathlib import Path
from typing import override

import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from object_detection import (
    DetectorBackend,
    DetectorSettings,
    ObjectDetector,
    PaddedDetectionTensors,
    PostProcessing,
)
from object_detection_format import Coco80Class
from PIL import Image
from transformers import YolosConfig, YolosForObjectDetection, YolosImageProcessor


class OneBoxDetector(ObjectDetector):
    """Finds one car of a fixed size in each image, and pads with a row that is no detection."""

    @property
    @override
    def device(self) -> torch.device:
        return torch.device("cpu")

    @override
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> PaddedDetectionTensors:
        count: int = len(images)
        return PaddedDetectionTensors(
            boxes=Boxes2D(torch.tensor([[1.0, 2.0, 11.0, 22.0]] * 2).expand(count, 2, 4), Box2DFormat.XYXY),
            confidences=torch.full((count, 2), 0.75),
            class_indices=torch.full((count, 2), int(Coco80Class.CAR)),
            class_set=self.class_set,
            image_sizes=tuple(image_sizes),
            is_valid=torch.tensor([[True, False]]).expand(count, 2),
        )


def tiny_detector(directory: Path) -> DetectorSettings:
    """Save a YOLOS checkpoint with random weights and two classes, and give settings that return all its boxes."""
    torch.manual_seed(0)
    YolosForObjectDetection(
        YolosConfig(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            image_size=[64, 64],
            patch_size=16,
            num_detection_tokens=6,
            id2label={0: "person", 1: "car"},
        )
    ).save_pretrained(directory)
    YolosImageProcessor(size={"shortest_edge": 48, "longest_edge": 96}).save_pretrained(directory)
    return DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": "yolos"},
        weights=WeightsSettings(name=str(directory)),
        post_processing=PostProcessing(confidence_threshold=0.0),
        execution=RuntimeSettings(device=Device.CPU),
    )
