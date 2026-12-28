from dataclasses import dataclass
from typing import override

import torch
from image_tools import ImageSize
from license_kit import LicenseExpression
from object_detection import ClassSet, PackedDetectionTensors
from object_detection_format import PersonClass
from pose_estimation import PoseTensors, RtmoPoseEstimator

from ...results import AlignedRows, JointDetectionTensors
from ..box_source import BoxSource
from ..keypoint_values import keypoint_values
from ..shared_images import SharedImages


@dataclass(frozen=True, kw_only=True)
class BottomUpBoxSource(BoxSource):
    """
    Finds persons with a PoseEstimation bottom-up estimator, which gives their poses too.

    Attributes
    ----------
    estimator : RtmoPoseEstimator
        Loaded estimator.
    is_pose_kept : bool
        Whether the results carry its poses.
    """

    estimator: RtmoPoseEstimator
    is_pose_kept: bool

    @property
    @override
    def device(self) -> torch.device:
        """Device of the estimator."""
        return self.estimator.device

    @property
    @override
    def class_set(self) -> ClassSet:
        """Persons, the only class the estimator finds."""
        return PersonClass

    @property
    @override
    def license(self) -> LicenseExpression:
        """License of the estimator's weights."""
        return self.estimator.license

    @property
    @override
    def batch_size(self) -> int:
        """Most images the estimator takes in one call."""
        return self.estimator.settings.execution.batch_size

    @override
    def detect(self, images: SharedImages) -> JointDetectionTensors:
        """Find the persons. The host waits once, for their number."""
        poses: PoseTensors = self.estimator.estimate_image_tensors(images.on(self.device))
        if poses.boxes is None or poses.person_scores is None:
            raise ValueError("a bottom-up estimator must give the box and score of each person.")
        count: int = len(poses)
        detections: PackedDetectionTensors = PackedDetectionTensors(
            boxes=poses.boxes,
            confidences=poses.person_scores,
            class_indices=torch.full((count,), int(PersonClass.PERSON), dtype=torch.int64, device=poses.device),
            class_set=self.class_set,
            image_sizes=tuple(ImageSize(width=int(space.width), height=int(space.height)) for space in poses.spaces),
            row_groups=poses.row_groups,
        )
        if not self.is_pose_kept:
            return JointDetectionTensors(detections=detections)
        is_present: torch.Tensor = torch.ones(count, dtype=torch.bool, device=poses.device)
        return JointDetectionTensors(
            detections=detections,
            keypoint_rows=AlignedRows(keypoint_values(poses), is_present),
            keypoint_layout=poses.layout,
        )
