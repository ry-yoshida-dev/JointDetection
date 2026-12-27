"""The adapters of ObjectDetection and PoseEstimation, on tiny modules whose outputs follow the brightest pixel."""

import pytest
import torch
from geometry import Box2DFormat
from image_size import ImageSize
from inference_engine import Device, Precision, TorchGraphRuntime, TorchRuntime
from object_detection import (
    DETECTOR_PRESETS,
    ObjectDetector,
)
from object_detection_format import Coco80Class, PersonClass
from pose_estimation import (
    COCO_17,
    CropSettings,
    PixelNormalization,
    RtmoPoseEstimator,
    RtmPoseParameters,
    TopDownPoseEstimator,
)
from scene import DOTS, SIZES, boxes_around_dots, shared_images
from tiny_models import DotRtmo, DotRtmPose, OneBoxDetector

from joint_detection import JointDetectionTensors
from joint_detection.models.box_sources.bottom_up import BottomUpBoxSource
from joint_detection.models.box_sources.detector import DetectorBoxSource
from joint_detection.models.region_describers.top_down import TopDownRegionDescriber

CPU: TorchRuntime = TorchRuntime(Device.CPU, Precision.FLOAT32)


def test_detector_packs_valid_rows() -> None:
    detector: ObjectDetector = OneBoxDetector(DETECTOR_PRESETS.load("detr/rf_detr/nano"))
    found: JointDetectionTensors = DetectorBoxSource(detector).detect(shared_images())
    assert found.detections.image_sizes == tuple(ImageSize(width=width, height=height) for width, height in SIZES)
    assert found.detections.image_indices.tolist() == [0, 1]
    assert found.detections.class_indices.tolist() == [Coco80Class.CAR] * 2


@pytest.mark.parametrize("is_pose_kept", [True, False])
def test_bottom_up_source_gives_boxes_and_poses(is_pose_kept: bool) -> None:
    estimator: RtmoPoseEstimator = RtmoPoseEstimator(
        graph=TorchGraphRuntime(DotRtmo(), CPU, ("pixels",), ("dets", "keypoints")),
        layout=COCO_17,
        input_width=320,
        input_height=320,
        normalization=PixelNormalization(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
        nms_score_threshold=0.05,
    )
    found: JointDetectionTensors = BottomUpBoxSource(estimator=estimator, is_pose_kept=is_pose_kept).detect(
        shared_images()
    )
    assert found.detections.class_indices.tolist() == [PersonClass.PERSON] * 2
    assert found.detections.image_sizes == tuple(ImageSize(width=width, height=height) for width, height in SIZES)
    centers: torch.Tensor = found.detections.boxes.to_format(Box2DFormat.CXCYWH)[:, :2]
    torch.testing.assert_close(centers, torch.tensor(DOTS, dtype=centers.dtype), atol=2.0, rtol=0.0)
    assert found.outputs.is_pose_produced == is_pose_kept
    if is_pose_kept:
        assert found.keypoint_layout is COCO_17
        expected: torch.Tensor = torch.tensor(DOTS, dtype=found.keypoints.dtype)
        torch.testing.assert_close(found.keypoints[:, 3, :2], expected, atol=2.0, rtol=0.0)


def test_top_down_keypoints_are_in_image_pixels() -> None:
    model: TopDownRegionDescriber = TopDownRegionDescriber(
        TopDownPoseEstimator(
            graph=TorchGraphRuntime(DotRtmPose(), CPU, ("pixels",), ("simcc_x", "simcc_y")),
            decoder=RtmPoseParameters().build_decoder(100, 100),
            layout=COCO_17,
            input_width=100,
            input_height=100,
            normalization=PixelNormalization(),
            cropping=CropSettings(padding=1.0),
        )
    )
    keypoints: torch.Tensor = model.describe(shared_images().on(model.device), boxes_around_dots())
    assert keypoints.shape == (2, COCO_17.size, 3)
    torch.testing.assert_close(keypoints[:, 0, :2], torch.tensor(DOTS, dtype=keypoints.dtype), atol=2.0, rtol=0.0)
    assert (keypoints[:, 0, 2] == 0.5).all()
    assert (keypoints[:, -1] == 0.0).all()
    assert model.describe(shared_images().on(model.device), boxes_around_dots((0, 0))).shape == (0, 17, 3)
