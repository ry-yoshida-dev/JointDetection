from typing import override

import torch
from image_container import ImageBatch
from inference_engine import RuntimeKind, TorchRuntime
from license_kit import UseAssessment
from object_detection import DetectionTensors, LabelSet, ObjectDetector

from ...result import JointDetectionTensors
from ..box_source import BoxSource
from ..shared_images import SharedImages


class DetectorBoxSource(BoxSource):
    """
    Finds boxes with an ObjectDetection detector.

    Parameters
    ----------
    detector : ObjectDetector
        Loaded detector.
    """

    def __init__(self, detector: ObjectDetector) -> None:
        self._detector: ObjectDetector = detector
        # Other runtimes take images where they are, which leaves them on the host for ONNX Runtime on the CPU.
        self._device: torch.device | None = (
            TorchRuntime(detector.settings.device, detector.settings.precision).device
            if detector.settings.runtime is RuntimeKind.PYTORCH
            else None
        )

    @property
    @override
    def label_set(self) -> LabelSet:
        """Label set of the detector."""
        return self._detector.label_set

    @property
    @override
    def use_assessment(self) -> UseAssessment | None:
        """Assessment of the detector's weights."""
        return self._detector.use_assessment

    @override
    def detect(self, images: SharedImages) -> JointDetectionTensors:
        """Find the boxes. The host waits once, for the number of detections."""
        batch: ImageBatch = images.on(self._device)
        candidates: DetectionTensors = self._detector.detect_tensors(
            [batch[position].value for position in range(len(batch))]
        )
        return JointDetectionTensors(detections=candidates.pack(candidates.valid_rows()))
