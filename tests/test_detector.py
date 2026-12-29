"""``JointDetector`` on stub models."""

from collections.abc import Iterator, Sequence
from typing import overload, override

import numpy as np
import pytest
import torch
from image_container import ArrayImageContainer, ChannelOrder, ImageBatch, TensorImageContainer
from object_detection import DETECTOR_PRESETS
from PIL import Image
from stub_models import StubBoxSource, StubRegionDescriber
from test_execution import EMBEDDING, joint_models

from joint_detection import (
    ExecutionMode,
    ExecutionSettings,
    JointDetectionBatch,
    JointDetectionConfig,
    JointDetectionTensors,
    JointDetector,
    SourceSettings,
)
from joint_detection.models import JointModels, RegionStage, SharedImages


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


def test_waiting_images_never_exceed_the_batch_size_of_the_source() -> None:
    source: StubBoxSource = StubBoxSource(batch_size=4, seconds=0.02)
    config: JointDetectionConfig = JointDetectionConfig(
        source=SourceSettings(detector=DETECTOR_PRESETS.load("detr/rf_detr/nano")),
        execution=ExecutionSettings(parameters={"queue_size": 4, "max_batch_size": 4}),
    )
    detector: JointDetector = JointDetector(joint_models(True, True, source=source), config)
    assert len(detector.detect_images([image(1)] * 24)) == 24
    assert source.batch_sizes == [4] * 6


def test_a_refused_image_is_named_before_any_model_runs() -> None:
    source: StubBoxSource = StubBoxSource(batch_size=1)
    deep: Image.Image = Image.fromarray(np.zeros((20, 30), dtype=np.uint16))
    with pytest.raises(ValueError, match="image 2 is a high-bit-depth image"):
        joint_detector(source, ExecutionMode.SEQUENTIAL).detect_images([image(1), image(2), deep])
    assert source.batch_sizes == []


def test_an_image_without_pixels_is_named_before_any_model_runs() -> None:
    source: StubBoxSource = StubBoxSource(batch_size=1)
    with pytest.raises(ValueError, match="image 1 has no pixels"):
        joint_detector(source, ExecutionMode.SEQUENTIAL).detect_images([image(1), Image.new("RGB", (0, 5))])
    assert source.batch_sizes == []


class LoadingImages(Sequence[ArrayImageContainer]):
    """Makes an image each time it is asked for one, as a dataset reads files, and takes no slices, as a deque."""

    def __init__(self, values: Sequence[int]) -> None:
        self.values: Sequence[int] = values
        self.read_values: list[int] = []

    @overload
    def __getitem__(self, index: int) -> ArrayImageContainer: ...

    @overload
    def __getitem__(self, index: slice) -> "LoadingImages": ...

    @override
    def __getitem__(self, index: int | slice) -> "ArrayImageContainer | LoadingImages":
        if isinstance(index, slice):
            raise TypeError("sequence index must be integer, not 'slice'")
        self.read_values.append(self.values[index])
        return image(self.values[index])

    @override
    def __len__(self) -> int:
        return len(self.values)


def test_images_are_read_once_from_a_sequence_without_slices() -> None:
    source: StubBoxSource = StubBoxSource(batch_size=2)
    images: LoadingImages = LoadingImages([1, 2, 3])
    results: JointDetectionTensors = joint_detector(source, ExecutionMode.SEQUENTIAL).detect_images(images)
    assert [len(result) for result in results.to_batch()] == [1, 2, 3]
    assert images.read_values == [1, 2, 3]
    assert source.batch_sizes == [2, 1]


@pytest.mark.parametrize("mode", ExecutionMode)
@pytest.mark.parametrize("order", [ChannelOrder.RGB, ChannelOrder.BGR])
def test_a_frame_buffer_may_be_filled_again(mode: ExecutionMode, order: ChannelOrder) -> None:
    buffer: torch.Tensor = torch.zeros((3, 20, 30), dtype=torch.uint8)

    def frames() -> Iterator[TensorImageContainer]:
        for value in range(1, 9):
            buffer.fill_(value)
            yield TensorImageContainer(buffer, order)

    detector: JointDetector = joint_detector(StubBoxSource(seconds=0.01), mode)
    results: list[JointDetectionBatch] = [result.to_batch() for result in detector.iter_detect(frames())]
    assert [len(result.detections.class_indices) for result in results] == list(range(1, 9))
    assert [float(result.embeddings[0, 0]) for result in results] == [100.0 * value + 1.0 for value in range(1, 9)]


@pytest.mark.parametrize(("batch_size", "queue_size", "most"), [(4, 4, 4), (2, 4, 4), (1, 3, 3), (8, 2, 8)])
def test_images_described_together_are_bounded(batch_size: int, queue_size: int, most: int) -> None:
    # Few detections, so that the batch size of the region describer alone would let every waiting image through.
    model: StubRegionDescriber = StubRegionDescriber(EMBEDDING, seconds=0.02)
    models: JointModels = JointModels(StubBoxSource(batch_size=batch_size), RegionStage(model, ()))
    config: JointDetectionConfig = JointDetectionConfig(
        source=SourceSettings(detector=DETECTOR_PRESETS.load("detr/rf_detr/nano")),
        execution=ExecutionSettings(parameters={"queue_size": queue_size}),
    )
    images: list[ArrayImageContainer] = [image(position % 2) for position in range(32)]
    batch: JointDetectionBatch = JointDetector(models, config).detect_images(images).to_batch()
    assert [len(result) for result in batch] == [position % 2 for position in range(32)]
    assert sum(model.image_counts) == 32
    assert max(model.image_counts) == most


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device")
def test_images_on_several_devices_share_a_batch() -> None:
    on_device: TensorImageContainer = TensorImageContainer(
        torch.ones((3, 21, 39), dtype=torch.uint8, device="mps"), ChannelOrder.RGB
    )
    images: list[ArrayImageContainer | TensorImageContainer] = [image(2), on_device, image(3)]
    source: StubBoxSource = StubBoxSource()
    batch: JointDetectionBatch = joint_detector(source, ExecutionMode.SEQUENTIAL).detect_images(images).to_batch()
    assert source.batch_sizes == [3]
    assert [len(result) for result in batch] == [2, 1, 3]
    joined: ImageBatch = SharedImages([ImageBatch.from_inputs([one]) for one in images]).on(torch.device("cpu"))
    assert [int(joined[position].value[0, 0, 0]) for position in range(3)] == [2, 1, 3]
