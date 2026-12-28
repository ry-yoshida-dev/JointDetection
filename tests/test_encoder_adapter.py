"""The adapter of ImageEncoding, on a tiny checkpoint with random weights."""

from pathlib import Path

import pytest
import torch
from image_container import ImageBatch
from image_encoding import EncoderLoader, ImageEncoder, ImageFeatures
from scene import DOTS, boxes_around_dots, shared_images
from tiny_models import tiny_encoder

from joint_detection.models.region_describers.encoder import EncoderRegionDescriber


@pytest.mark.parametrize("is_l2_normalized", [False, True])
def test_encoder_encodes_the_crop_of_each_box(is_l2_normalized: bool, tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_encoder(tmp_path))
    model: EncoderRegionDescriber = EncoderRegionDescriber(encoder, is_l2_normalized=is_l2_normalized)
    images: ImageBatch = shared_images().on(model.device)
    features: torch.Tensor = model.describe(images, boxes_around_dots())
    assert len(features) == len(DOTS)
    for position, (x, y) in enumerate(DOTS):
        # The second box reaches beyond the left and the bottom edge of its image.
        crop: torch.Tensor = images[position].value[:, y - 50 : y + 50, max(x - 50, 0) : x + 50]
        expected: ImageFeatures[torch.Tensor] = encoder.encode_tensors([crop])
        torch.testing.assert_close(
            features[position : position + 1],
            expected.l2_normalized_global_feature if is_l2_normalized else expected.global_feature,
        )
    assert model.describe(images, boxes_around_dots((0, 0))).shape == (0, 16)
