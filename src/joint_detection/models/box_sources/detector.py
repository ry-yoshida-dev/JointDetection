from dataclasses import dataclass
from typing import override

import torch
from image_container import ImageBatch
from license_kit import LicenseExpression
from object_detection import ClassSet, ObjectDetector, PaddedDetectionTensors

from ...results import JointDetectionTensors
from ..box_source import BoxSource
from ..shared_images import SharedImages


@dataclass(frozen=True)
class DetectorBoxSource(BoxSource):
    """
    Finds boxes with an ObjectDetection detector.

    Attributes
    ----------
    detector : ObjectDetector
        Loaded detector.
    """

    detector: ObjectDetector

    @property
    @override
    def device(self) -> torch.device:
        """Device of the detector."""
        return self.detector.device

    @property
    @override
    def class_set(self) -> ClassSet:
        """Class set of the detector."""
        return self.detector.class_set

    @property
    @override
    def license(self) -> LicenseExpression:
        """License of the detector's weights."""
        return self.detector.license

    @property
    @override
    def batch_size(self) -> int:
        """Most images the detector takes in one call."""
        return self.detector.settings.execution.batch_size

    @override
    def detect(self, images: SharedImages) -> JointDetectionTensors:
        """Find the boxes. The host waits once, for the number of detections."""
        batch: ImageBatch = images.on(self.device)
        candidates: PaddedDetectionTensors = self.detector.detect_tensors(
            [batch[position].value for position in range(len(batch))]
        )
        return JointDetectionTensors(detections=candidates.pack(candidates.valid_rows()))
