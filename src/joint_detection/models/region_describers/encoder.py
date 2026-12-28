from typing import override

import torch
from image_container import ImageBatch
from image_encoding import ImageEncoder, ImageFeatures
from license_kit import LicenseExpression
from object_detection import PackedDetectionTensors

from ..region_describer import RegionDescriber


class EncoderRegionDescriber(RegionDescriber):
    """
    Gives the global feature of each box, shape (M, D), with an ImageEncoding encoder.

    The host waits for the boxes once per call, to crop the images on their device. One blank image is
    encoded on construction, to learn D for images without detections.

    Parameters
    ----------
    encoder : ImageEncoder
        Loaded encoder.
    is_l2_normalized : bool
        Whether the features are scaled to unit length.
    """

    def __init__(self, encoder: ImageEncoder, *, is_l2_normalized: bool) -> None:
        self._encoder: ImageEncoder = encoder
        self._is_l2_normalized: bool = is_l2_normalized
        blank: torch.Tensor = torch.zeros((3, 64, 64), dtype=torch.uint8, device=self.device)
        self._no_rows: torch.Tensor = self._select(encoder.encode_tensors([blank]))[:0]

    @property
    @override
    def device(self) -> torch.device:
        """Device of the encoder."""
        return self._encoder.model.tensor_device

    @property
    @override
    def license(self) -> LicenseExpression:
        """License of the encoder's weights."""
        return self._encoder.license

    @property
    @override
    def batch_size(self) -> int:
        """Most crops the encoder takes in one call."""
        return self._encoder.settings.execution.batch_size

    @override
    def describe(self, images: ImageBatch, detections: PackedDetectionTensors) -> torch.Tensor:
        """Encode the crop of every box."""
        if len(detections) == 0:
            return self._no_rows
        return self._select(self._encoder.encode_box_tensors(images, detections.boxes, detections.image_indices))

    def _select(self, features: ImageFeatures[torch.Tensor]) -> torch.Tensor:
        return features.l2_normalized_global_feature if self._is_l2_normalized else features.global_feature
