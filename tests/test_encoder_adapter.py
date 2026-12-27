"""The adapter of ImageEncoding, on a tiny checkpoint with random weights."""

from pathlib import Path

import torch
from image_container import ImageBatch
from image_encoding import EncoderBackend, EncoderSettings, ImageEncoder
from inference_engine import Device
from scene import DOTS, boxes_around_dots, shared_images
from transformers import BitImageProcessor, ResNetConfig, ResNetModel

from joint_detection.models.region_describers.encoder import EncoderRegionDescriber


def test_encoder_encodes_the_crop_of_each_box(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config: ResNetConfig = ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic")
    ResNetModel(config).save_pretrained(tmp_path)
    BitImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}).save_pretrained(tmp_path)
    encoder: ImageEncoder = EncoderSettings(
        backend=EncoderBackend.CONVOLUTIONAL, weights=str(tmp_path), device=Device.CPU
    ).build()
    model: EncoderRegionDescriber = EncoderRegionDescriber(encoder)
    images: ImageBatch = shared_images().on(model.device)
    features: torch.Tensor = model.describe(images, boxes_around_dots())
    x, y = DOTS[0]
    crop: torch.Tensor = images[0].value[:, y - 50 : y + 50, x - 50 : x + 50]
    torch.testing.assert_close(features[:1], encoder.encode_tensors([crop]).global_feature)
    assert model.describe(images, boxes_around_dots((0, 0))).shape == (0, 16)
