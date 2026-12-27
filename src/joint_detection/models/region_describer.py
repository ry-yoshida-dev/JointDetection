from abc import ABC, abstractmethod

import torch
from image_container import ImageBatch
from license_kit import UseAssessment
from object_detection import PackedDetectionTensors


class RegionDescriber(ABC):
    """Model that describes the regions of images inside given boxes, one row of numbers per box."""

    @property
    @abstractmethod
    def device(self) -> torch.device | None:
        """
        Device the model reads images on.

        Returns
        -------
        torch.device | None
            None when it takes them where they are.
        """

    @property
    @abstractmethod
    def use_assessment(self) -> UseAssessment | None:
        """
        Assessment of the intended use of the weights.

        Returns
        -------
        UseAssessment | None
            Its requirements, such as attribution, are the application's to fulfil; None without a use policy.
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
