from pathlib import Path

import torch
from image_encoding import EncoderBackend, EncoderSettings
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from transformers import BitImageProcessor, ResNetConfig, ResNetModel


def tiny_encoder(directory: Path) -> EncoderSettings:
    """Save a ResNet checkpoint with random weights, whose global feature has 16 values."""
    torch.manual_seed(0)
    config: ResNetConfig = ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic")
    ResNetModel(config).save_pretrained(directory)
    BitImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}).save_pretrained(directory)
    return EncoderSettings(
        backend=EncoderBackend.RESNET,
        weights=WeightsSettings(name=str(directory)),
        execution=RuntimeSettings(device=Device.CPU),
    )
