"""``JointDetector`` on stub models."""

import numpy as np
import pytest
from image_container import ArrayImageContainer, ChannelOrder, ImageBatch
from object_detection import DETECTOR_PRESETS
from PIL import Image
from stub_models import StubBoxSource
from test_execution import joint_models

from joint_detection import (
    ExecutionMode,
    ExecutionSettings,
    JointDetectionBatch,
    JointDetectionConfig,
    JointDetector,
    SourceSettings,
)


def joint_detector(source: StubBoxSource, mode: ExecutionMode) -> JointDetector:
    config: JointDetectionConfig = JointDetectionConfig(
        source=SourceSettings(detector=DETECTOR_PRESETS.load("detr/rf_detr/nano")),
        execution=ExecutionSettings(mode=mode),
    )
    return JointDetector(joint_models(True, True, source=source), config)


def image(value: int) -> ArrayImageContainer:
    # Every image has a size of its own.
    return ArrayImageContainer(np.full((20 + value, 40 - value, 3), value, dtype=np.uint8), ChannelOrder.RGB)


@pytest.mark.parametrize("mode", ExecutionMode)
@pytest.mark.parametrize("is_batch", [False, True], ids=["images", "batch"])
def test_images_are_divided_by_the_batch_size_of_the_source(mode: ExecutionMode, is_batch: bool) -> None:
    values: list[int] = [3, 0, 5, 1, 2]
    images: list[ArrayImageContainer] = [image(value) for value in values]
    whole: StubBoxSource = StubBoxSource(batch_size=5)
    divided: StubBoxSource = StubBoxSource(batch_size=2)
    expected: JointDetectionBatch = joint_detector(whole, mode).detect_images(images).to_batch()
    actual: JointDetectionBatch = (
        joint_detector(divided, mode).detect_images(ImageBatch.from_inputs(images) if is_batch else images).to_batch()
    )
    assert whole.batch_sizes == [5]
    assert divided.batch_sizes == [2, 2, 1]
    assert [len(result) for result in actual] == values
    assert actual.detections.image_sizes == expected.detections.image_sizes
    assert actual.keypoint_layout is expected.keypoint_layout
    for mine, other in (
        (actual.detections.xyxy, expected.detections.xyxy),
        (actual.embeddings, expected.embeddings),
        (actual.is_embedded, expected.is_embedded),
        (actual.keypoints, expected.keypoints),
        (actual.is_pose_estimated, expected.is_pose_estimated),
    ):
        np.testing.assert_array_equal(mine, other)


@pytest.mark.parametrize("mode", ExecutionMode)
def test_no_images_are_refused(mode: ExecutionMode) -> None:
    with pytest.raises(ValueError, match="at least one image"):
        joint_detector(StubBoxSource(), mode).detect_images([])


@pytest.mark.parametrize("mode", ExecutionMode)
def test_images_of_high_bit_depth_are_refused(mode: ExecutionMode) -> None:
    # Values from 0 to 1 would all become black or almost black.
    depths: Image.Image = Image.fromarray(np.linspace(0.0, 1.0, 600, dtype=np.float32).reshape(20, 30))
    with pytest.raises(ValueError, match="high-bit-depth"):
        joint_detector(StubBoxSource(), mode).detect_images([depths])
    with pytest.raises(ValueError, match="high-bit-depth"):
        list(joint_detector(StubBoxSource(), mode).iter_detect([depths]))
