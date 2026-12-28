"""Loading every kind of model through ``JointDetectionConfig.build``, from tiny local files."""

from dataclasses import replace
from pathlib import Path

import pytest
from image_container import ArrayImageContainer, ChannelOrder
from image_encoding import EncoderSettings
from license_kit import UNDECLARED_LICENSE, License
from numpy import full, uint8
from object_detection import DetectorSettings
from pose_estimation import TopDownSettings
from tiny_models import dot_rtmo, dot_rtmpose, tiny_detector, tiny_encoder

from joint_detection import (
    EmbeddingSettings,
    JointDetectionConfig,
    JointDetectionResult,
    JointDetector,
    PoseBackend,
    PoseSettings,
    SourceSettings,
)

IMAGE: ArrayImageContainer = ArrayImageContainer(full((120, 160, 3), 90, dtype=uint8), ChannelOrder.RGB)


def test_detector_encoder_and_top_down_estimator(tmp_path: Path) -> None:
    encoder_settings: EncoderSettings = tiny_encoder(tmp_path / "encoder")
    top_down_settings: TopDownSettings = dot_rtmpose(tmp_path)
    detector: JointDetector = JointDetectionConfig(
        source=SourceSettings(detector=tiny_detector(tmp_path / "detector")),
        embedding=EmbeddingSettings(
            encoder=replace(encoder_settings, weights=replace(encoder_settings.weights, license=License.MIT)),
            class_names=(),
        ),
        pose=PoseSettings(
            backend=PoseBackend.TOP_DOWN,
            top_down=replace(top_down_settings, weights=replace(top_down_settings.weights, license=License.APACHE_2_0)),
            class_names=(),
        ),
    ).build()
    assert detector.licenses == (UNDECLARED_LICENSE, License.MIT, License.APACHE_2_0)
    result: JointDetectionResult = detector.detect_images([IMAGE]).to_batch()[0]
    count: int = len(result)
    assert count > 0
    assert result.embeddings.shape == (count, 16)
    assert result.keypoints.shape == (count, 17, 3)


def test_classes_a_checkpoint_never_finds_are_refused(tmp_path: Path) -> None:
    source: DetectorSettings = tiny_detector(tmp_path / "detector")
    config: JointDetectionConfig = JointDetectionConfig(
        source=SourceSettings(
            detector=replace(source, post_processing=replace(source.post_processing, class_names=("car",)))
        ),
        embedding=EmbeddingSettings(encoder=tiny_encoder(tmp_path / "encoder"), class_names=("person",)),
    )
    with pytest.raises(ValueError, match="finds only"):
        config.build()


def test_bottom_up_estimator(tmp_path: Path) -> None:
    detector: JointDetector = JointDetectionConfig(
        source=SourceSettings(bottom_up=dot_rtmo(tmp_path)),
        pose=PoseSettings(backend=PoseBackend.FROM_SOURCE),
    ).build()
    assert detector.licenses == (UNDECLARED_LICENSE,)
    result: JointDetectionResult = detector.detect_images([IMAGE]).to_batch()[0]
    assert result.keypoints.shape == (1, 17, 3)
