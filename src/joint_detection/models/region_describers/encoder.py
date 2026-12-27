from typing import override

import torch
from array_type import Int64Array
from geometry import Box2DFormat
from image_container import ImageBatch
from image_encoding import ImageEncoder
from inference_engine import RuntimeKind, TorchRuntime
from license_kit import UseAssessment
from object_detection import PackedDetectionTensors

from ..region_describer import RegionDescriber


class EncoderRegionDescriber(RegionDescriber):
    """
    Gives the global feature of each box, shape (M, D), with an ImageEncoding encoder.

    The host waits for the boxes once per call, to cut the crops out of the images on their device. One blank image is
    encoded on construction, to learn D for images without detections.

    Parameters
    ----------
    encoder : ImageEncoder
        Loaded encoder.
    """

    def __init__(self, encoder: ImageEncoder) -> None:
        self._encoder: ImageEncoder = encoder
        self._device: torch.device | None = (
            TorchRuntime(encoder.settings.device, encoder.settings.precision).device
            if encoder.settings.runtime is RuntimeKind.PYTORCH
            else None
        )
        blank: torch.Tensor = torch.zeros((3, 64, 64), dtype=torch.uint8, device=self._device)
        self._no_rows: torch.Tensor = encoder.encode_tensors([blank]).global_feature[:0]

    @property
    @override
    def device(self) -> torch.device | None:
        """Device of the encoder."""
        return self._device

    @property
    @override
    def use_assessment(self) -> UseAssessment | None:
        """Assessment of the encoder's weights."""
        return self._encoder.use_assessment

    @override
    def describe(self, images: ImageBatch, detections: PackedDetectionTensors) -> torch.Tensor:
        """Encode the crop of every box."""
        if len(detections) == 0:
            return self._no_rows
        corners: torch.Tensor = detections.boxes.to_format(Box2DFormat.XYXY)
        edges: tuple[torch.Tensor, ...] = (corners[:, :2].floor().long(), corners[:, 2:].ceil().long())
        table: Int64Array = torch.cat((detections.image_indices.unsqueeze(1), *edges), dim=1).cpu().numpy()
        crops: list[torch.Tensor] = []
        for row in range(len(table)):
            position, x1, y1, x2, y2 = (int(table[row, column]) for column in range(5))
            image: torch.Tensor = images[position].value
            left: int = min(max(x1, 0), int(image.shape[2]) - 1)
            top: int = min(max(y1, 0), int(image.shape[1]) - 1)
            crops.append(image[:, top : max(y2, top + 1), left : max(x2, left + 1)])
        return self._encoder.encode_tensors(crops).global_feature
