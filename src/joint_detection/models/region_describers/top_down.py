from dataclasses import dataclass
from typing import override

import torch
from image_container import ImageBatch
from license_kit import LicenseExpression
from object_detection import PackedDetectionTensors
from pose_estimation import PoseTensors, TopDownPoseEstimator

from ..keypoint_values import keypoint_values
from ..region_describer import RegionDescriber


@dataclass(frozen=True)
class TopDownRegionDescriber(RegionDescriber):
    """
    Gives the keypoints of each box, shape (M, K, 3), with a PoseEstimation top-down estimator.

    Attributes
    ----------
    estimator : TopDownPoseEstimator
        Loaded estimator.
    """

    estimator: TopDownPoseEstimator

    @property
    @override
    def device(self) -> torch.device:
        """Device of the estimator."""
        return self.estimator.device

    @property
    @override
    def license(self) -> LicenseExpression:
        """License of the estimator's weights."""
        return self.estimator.license

    @property
    @override
    def batch_size(self) -> int:
        """Most boxes the estimator takes in one call; the flip test gives it two crops of each."""
        size: int = self.estimator.settings.execution.batch_size
        return size // 2 if self.estimator.settings.is_flip_test else size

    @override
    def describe(self, images: ImageBatch, detections: PackedDetectionTensors) -> torch.Tensor:
        """Estimate the pose in every box, without the host waiting for the device."""
        poses: PoseTensors = self.estimator.estimate_box_tensors(images, detections.boxes, detections.row_groups)
        return keypoint_values(poses)
