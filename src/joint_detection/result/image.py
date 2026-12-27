from dataclasses import dataclass

from array_type import BoolArray, Float32Array, Float64Array
from object_detection import DetectionResult

from .fields import JointDetectionFields


@dataclass(frozen=True, eq=False, kw_only=True)
class JointDetectionResult(JointDetectionFields[DetectionResult, Float32Array, Float64Array, BoolArray]):
    """Joint detections of one image on the host, one element of a ``JointDetectionBatch``."""

    def __len__(self) -> int:
        return len(self.detections)
