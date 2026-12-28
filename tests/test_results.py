from dataclasses import replace

import numpy as np
import pytest
import torch
from geometry import Boxes2D
from image_container import ImageBatch
from inference_engine import TensorRowGroups
from object_detection import PackedDetectionTensors
from stub_models import StubBoxSource, StubRegionDescriber
from test_execution import frame, joint_models

from joint_detection import AlignedRows, JointDetectionBatch, JointDetectionTensors
from joint_detection.models import JointModels, RegionStage, SharedImages


def detected(values: list[int]) -> JointDetectionTensors:
    images: list[ImageBatch] = [frame(value) for value in values]
    found: JointDetectionTensors = StubBoxSource(is_posed=True).detect(SharedImages(images))
    count: int = sum(values)
    embeddings: torch.Tensor = torch.arange(2.0 * count).reshape(count, 2)
    return replace(found, embedding_rows=AlignedRows(embeddings, torch.ones(count, dtype=torch.bool)))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a device without float64")
def test_poses_from_the_cpu_join_detections_on_a_device_without_float64() -> None:
    images: SharedImages = SharedImages([frame(3)])
    found: PackedDetectionTensors = StubBoxSource().detect(images).detections
    mps: torch.device = torch.device("mps")
    moved: PackedDetectionTensors = PackedDetectionTensors(
        boxes=Boxes2D(found.boxes.value.float().to(mps), found.boxes.box_format),
        confidences=found.confidences.float().to(mps),
        class_indices=found.class_indices.to(mps),
        class_set=found.class_set,
        image_sizes=found.image_sizes,
        row_groups=TensorRowGroups(found.row_groups.offsets.to(mps), len(found)),
    )
    rows: AlignedRows[torch.Tensor, torch.Tensor] = RegionStage(StubRegionDescriber((17, 3)), ()).run(images, moved)
    assert rows.values.device.type == "mps"
    assert rows.values.shape == (3, 17, 3)


def test_batch_is_the_sequence_of_its_images() -> None:
    batch: JointDetectionBatch = detected([2, 0, 3]).to_batch()
    assert [len(result) for result in batch] == [2, 0, 3]
    np.testing.assert_array_equal(batch[-1].embeddings, batch.embeddings[2:])
    np.testing.assert_array_equal(batch[2].keypoints, batch.keypoints[2:])
    assert batch[0].keypoints.base is not None
    part: JointDetectionBatch = batch[1:]
    assert len(part) == 2
    np.testing.assert_array_equal(part.embeddings, batch.embeddings[2:])
    for outside in (3, -4):
        with pytest.raises(IndexError):
            batch[outside]


def test_batch_shares_no_memory_with_the_tensors() -> None:
    tensors: JointDetectionTensors = detected([2])
    batch: JointDetectionBatch = tensors.to_batch()
    assert batch.embeddings.dtype == np.float32
    assert batch.keypoints.dtype == np.float64
    for copied, source in (
        (batch.embeddings, tensors.embeddings),
        (batch.is_embedded, tensors.is_embedded),
        (batch.keypoints, tensors.keypoints),
        (batch.is_pose_estimated, tensors.is_pose_estimated),
    ):
        np.testing.assert_array_equal(copied, source.numpy())
        assert not np.shares_memory(copied, source.numpy())


def test_asking_for_what_is_not_configured() -> None:
    models: JointModels = joint_models(False, False)
    tensors: JointDetectionTensors = models.detect(SharedImages([frame(2)]))
    for result in (tensors, tensors.to_batch(), tensors.to_batch()[0]):
        assert not result.outputs.is_embedding_produced
        assert not result.outputs.is_pose_produced
        with pytest.raises(LookupError, match="no embeddings"):
            _ = result.embeddings
        with pytest.raises(LookupError, match="no embeddings"):
            _ = result.is_embedded
        with pytest.raises(LookupError, match="no keypoints"):
            _ = result.keypoints
        with pytest.raises(LookupError, match="no keypoints"):
            _ = result.is_pose_estimated


def test_images_are_uploaded_once_per_device() -> None:
    images: SharedImages = SharedImages([frame(1), frame(2)])
    meta: torch.device = torch.device("meta")
    assert images.on(meta) is images.on(meta)
    assert images.on(torch.device("meta", 0)) is images.on(meta)
    assert len(images.on(meta)) == 2
