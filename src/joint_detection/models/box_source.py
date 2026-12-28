from abc import ABC, abstractmethod

import torch
from license_kit import LicenseExpression
from object_detection import ClassSet

from ..results import JointDetectionTensors
from .shared_images import SharedImages


class BoxSource(ABC):
    """Model that finds the boxes of whole images, possibly with a pose of each."""

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """
        Device of the model.

        Returns
        -------
        torch.device
            Where it reads images and leaves its detections.
        """

    @property
    @abstractmethod
    def class_set(self) -> ClassSet:
        """
        Class set of the detections.

        Returns
        -------
        ClassSet
            Classes a detection may have.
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
        Most images the model takes in one call; more are divided among several calls.

        Returns
        -------
        int
            ``execution.batch_size`` of the model's settings.
        """

    @abstractmethod
    def detect(self, images: SharedImages) -> JointDetectionTensors:
        """
        Find the boxes.

        Parameters
        ----------
        images : SharedImages
            Images of any sizes.

        Returns
        -------
        JointDetectionTensors
            Detections of every image, with their poses if the configuration takes them from this model.
        """
