from dataclasses import dataclass
from typing import TYPE_CHECKING

from object_detection import ClassSet, DatasetClassSet, DetectorSettings
from object_detection_format import PersonClass

if TYPE_CHECKING:
    from pose_estimation import BottomUpSettings


@dataclass(frozen=True, kw_only=True)
class SourceSettings:
    """
    The model that finds the boxes: the ``source`` section of a configuration, which holds exactly one model.

    Attributes
    ----------
    detector : DetectorSettings | None
        Settings of an ObjectDetection detector, which gives boxes only.
    bottom_up : BottomUpSettings | None
        Settings of a PoseEstimation bottom-up estimator, which gives boxes of persons and their poses.

    Raises
    ------
    ValueError
        If not exactly one of ``detector`` and ``bottom_up`` is given.
    """

    detector: DetectorSettings | None = None
    bottom_up: "BottomUpSettings | None" = None

    def __post_init__(self) -> None:
        if (self.detector is None) == (self.bottom_up is None):
            raise ValueError("the source needs exactly one of the sections detector and bottom_up.")

    @property
    def class_set(self) -> ClassSet | None:
        """
        Class set of the detections, as far as the settings tell.

        Returns
        -------
        ClassSet | None
            ``PersonClass`` for bottom-up estimators, which find persons only; None for a detector that takes the
            classes of its checkpoint.
        """
        if self.detector is None:
            return PersonClass
        dataset: DatasetClassSet | None = self.detector.dataset_class_set
        return None if dataset is None else dataset.class_type

    @property
    def class_names(self) -> tuple[str, ...]:
        """
        Classes the source is restricted to.

        Returns
        -------
        tuple[str, ...]
            Names in the class set; empty when it finds every class.
        """
        return () if self.detector is None else self.detector.post_processing.class_names
