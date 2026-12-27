import time
from typing import override

import torch
from image_container import ImageBatch
from license_kit import License, LicenseExpression
from object_detection import PackedDetectionTensors

from joint_detection.models import RegionDescriber


class StubRegionDescriber(RegionDescriber):
    """Repeats the image's first pixel and the box's left edge into rows of a given shape."""

    def __init__(self, shape: tuple[int, ...], *, seconds: float = 0.0, failing_value: int | None = None) -> None:
        self.shape: tuple[int, ...] = shape
        self.seconds: float = seconds
        self.failing_value: int | None = failing_value
        self.spans: list[tuple[float, float]] = []

    @property
    @override
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    @override
    def license(self) -> LicenseExpression:
        return License.MIT

    @override
    def describe(self, images: ImageBatch, detections: PackedDetectionTensors) -> torch.Tensor:
        start: float = time.perf_counter()
        time.sleep(self.seconds)
        self.spans.append((start, time.perf_counter()))
        firsts: torch.Tensor = torch.stack(
            [images[position].value[0, 0, 0] for position in range(len(images))]
        ).double()
        if self.failing_value is not None and bool((firsts == self.failing_value).any()):
            raise RuntimeError("region describer failed")
        values: torch.Tensor = 100.0 * firsts[detections.image_indices.cpu()] + detections.boxes.value[:, 0].cpu() + 1.0
        return values.reshape(-1, *(1 for _ in self.shape)).expand(-1, *self.shape).clone()
