import time
from typing import override

import torch
from geometry import Box2DFormat, Boxes2D
from image_container import ImageBatch
from image_size import ImageSize
from inference_engine import TensorRowGroups
from license_kit import UseAssessment
from object_detection import LabelSet, PackedDetectionTensors
from object_detection_format import Coco80Class
from pose_estimation import COCO_17

from joint_detection import AlignedRows, JointDetectionTensors
from joint_detection.models import BoxSource, SharedImages


class StubBoxSource(BoxSource):
    """Finds as many boxes in an image as its first pixel says, alternately a person and a car."""

    def __init__(self, *, seconds: float = 0.0, is_joint: bool = False, failing_value: int | None = None) -> None:
        self.seconds: float = seconds
        self.is_joint: bool = is_joint
        self.failing_value: int | None = failing_value
        self.batch_sizes: list[int] = []

    @property
    @override
    def label_set(self) -> LabelSet:
        return Coco80Class

    @property
    @override
    def use_assessment(self) -> UseAssessment | None:
        return None

    @override
    def detect(self, images: SharedImages) -> JointDetectionTensors:
        tensors: list[torch.Tensor] = self._pixels(images.on(torch.device("cpu")))
        self.batch_sizes.append(len(tensors))
        time.sleep(self.seconds)
        counts: list[int] = [int(image[0, 0, 0]) for image in tensors]
        if self.failing_value in counts:
            raise RuntimeError("source failed")
        total: int = sum(counts)
        rows: torch.Tensor = torch.cat([torch.arange(count) for count in counts])
        corners: torch.Tensor = torch.stack((rows, rows, rows + 4, rows + 6), dim=1).double()
        detections: PackedDetectionTensors = PackedDetectionTensors(
            boxes=Boxes2D(corners, Box2DFormat.XYXY),
            confidences=1.0 / (1.0 + rows.double()),
            class_indices=torch.where(rows % 2 == 0, int(Coco80Class.PERSON), int(Coco80Class.CAR)),
            label_set=self.label_set,
            image_sizes=tuple(ImageSize(width=int(i.shape[2]), height=int(i.shape[1])) for i in tensors),
            row_groups=TensorRowGroups.from_counts(torch.tensor(counts), total),
        )
        if not self.is_joint:
            return JointDetectionTensors(detections=detections)
        is_present: torch.Tensor = torch.ones(total, dtype=torch.bool)
        return JointDetectionTensors(
            detections=detections,
            embedding_rows=AlignedRows(rows.float().unsqueeze(1) + 1, is_present),
            keypoint_rows=AlignedRows(corners.unsqueeze(1).expand(-1, 17, -1)[..., :3] + 1, is_present),
            keypoint_layout=COCO_17,
        )

    @staticmethod
    def _pixels(images: ImageBatch) -> list[torch.Tensor]:
        return [images[position].value for position in range(len(images))]
