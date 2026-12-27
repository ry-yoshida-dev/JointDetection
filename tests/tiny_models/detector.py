from collections.abc import Sequence
from typing import override

import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize
from object_detection import (
    DetectionTensors,
    LabelSet,
    ObjectDetector,
    PostProcessing,
)
from object_detection_format import Coco80Class
from PIL import Image


class OneBoxDetector(ObjectDetector):
    """Finds one car of a fixed size in each image, and pads with a row that is no detection."""

    @property
    @override
    def label_set(self) -> LabelSet:
        return Coco80Class

    @override
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> DetectionTensors:
        count: int = len(images)
        return DetectionTensors(
            boxes=Boxes2D(torch.tensor([[1.0, 2.0, 11.0, 22.0]] * 2).expand(count, 2, 4), Box2DFormat.XYXY),
            confidences=torch.full((count, 2), 0.75),
            class_indices=torch.full((count, 2), int(Coco80Class.CAR)),
            label_set=self.label_set,
            image_sizes=tuple(image_sizes),
            is_valid=torch.tensor([[True, False]]).expand(count, 2),
        )
