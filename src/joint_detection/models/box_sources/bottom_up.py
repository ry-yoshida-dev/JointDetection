from dataclasses import dataclass
from typing import override

import torch
from image_size import ImageSize
from license_kit import UseAssessment
from object_detection import LabelSet, PackedDetectionTensors
from object_detection_format import PersonClass
from pose_estimation import PoseTensors, RtmoPoseEstimator

from ...result import AlignedRows, JointDetectionTensors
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
    def label_set(self) -> LabelSet:
        """Persons, the only class the estimator finds."""
        return PersonClass

    @property
    @override
    def use_assessment(self) -> UseAssessment | None:
        """Assessment of the estimator's weights."""
        return self.estimator.use_assessment

    @override
    def detect(self, images: SharedImages) -> JointDetectionTensors:
        """Find the persons. The host waits once, for their number."""
        poses: PoseTensors = self.estimator.estimate_image_tensors(images.on(self.estimator.device))
        if poses.boxes is None or poses.person_scores is None:
            raise ValueError("a bottom-up estimator must give the box and score of each person.")
        count: int = len(poses)
        detections: PackedDetectionTensors = PackedDetectionTensors(
            boxes=poses.boxes,
            confidences=poses.person_scores,
            class_indices=torch.full((count,), int(PersonClass.PERSON), dtype=torch.int64, device=poses.device),
            label_set=self.label_set,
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
