from dataclasses import dataclass
from typing import TYPE_CHECKING

from object_detection import DatasetLabelSet, DetectorSettings, LabelSet
from object_detection_format import PersonClass

from .source_backend import SourceBackend

if TYPE_CHECKING:
    from pose_estimation import BottomUpSettings


@dataclass(frozen=True, kw_only=True)
class SourceSettings:
    """
    The model that finds the boxes: the ``source`` section of a configuration.

    Attributes
    ----------
    backend : SourceBackend
        Kind of model, which names the one section that must be given.
    detector : DetectorSettings | None
        Settings of an ObjectDetection detector.
    bottom_up : BottomUpSettings | None
        Settings of a PoseEstimation bottom-up estimator.

    Raises
    ------
    ValueError
        If the section of ``backend`` is missing or another one is given.
    """

    backend: SourceBackend
    detector: DetectorSettings | None = None
    bottom_up: "BottomUpSettings | None" = None

    def __post_init__(self) -> None:
        is_detector: bool = self.backend is SourceBackend.DETECTOR
        if (self.detector is not None) != is_detector or (self.bottom_up is not None) == is_detector:
            raise ValueError(f"source backend {self.backend} needs exactly its own section, {self.backend}.")

    @property
    def label_set(self) -> LabelSet | None:
        """
        Label set of the detections, as far as the settings tell.

        Returns
        -------
        LabelSet | None
            ``PersonClass`` for bottom-up estimators, which find persons only; None for a detector that takes the
            classes of its checkpoint.
        """
        if self.detector is None:
            return PersonClass
        dataset: DatasetLabelSet | None = self.detector.dataset_label_set
        return None if dataset is None else dataset.class_type

    @property
    def class_names(self) -> tuple[str, ...]:
        """
        Classes the source is restricted to.

        Returns
        -------
        tuple[str, ...]
            Names in the label set; empty when it finds every class.
        """
        return () if self.detector is None else self.detector.post_processing.class_names
