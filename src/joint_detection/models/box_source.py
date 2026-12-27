from abc import ABC, abstractmethod

from license_kit import UseAssessment
from object_detection import LabelSet

from ..result import JointDetectionTensors
from .shared_images import SharedImages


class BoxSource(ABC):
    """Model that finds the boxes of whole images, possibly with an embedding or a pose of each."""

    @property
    @abstractmethod
    def label_set(self) -> LabelSet:
        """
        Label set of the detections.

        Returns
        -------
        LabelSet
            Classes a detection may have.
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
            Detections of every image, with the embeddings and poses the configuration takes from this model.
        """
