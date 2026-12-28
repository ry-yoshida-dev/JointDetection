from abc import ABC, abstractmethod

import torch
from image_container import ImageBatch
from license_kit import LicenseExpression
from object_detection import PackedDetectionTensors


class RegionDescriber(ABC):
    """Model that describes the regions of images inside given boxes, one row of numbers per box."""

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """
        Device the model reads images on.

        Returns
        -------
        torch.device
            Device of the model, or the CPU when what runs the model takes images from the host.
        """

    @property
    @abstractmethod
    def license(self) -> LicenseExpression:
        """
        License of the weights.

        Returns
        -------
        LicenseExpression
            With the terms of their training datasets.
        """

    @property
    @abstractmethod
    def batch_size(self) -> int:
        """
        Most boxes the model takes in one call; more are divided among several calls.

        Returns
        -------
        int
            ``execution.batch_size`` of the model's settings, or less if the model takes a box several times.
        """

    @abstractmethod
    def describe(self, images: ImageBatch, detections: PackedDetectionTensors) -> torch.Tensor:
        """
        Describe the region of every detection.

        Parameters
        ----------
        images : ImageBatch
            RGB images on ``device``.
        detections : PackedDetectionTensors
            Boxes in these images; there may be none.

        Returns
        -------
        torch.Tensor
            One row per detection, shape (M, ...); without detections, of the same trailing shape.
        """
