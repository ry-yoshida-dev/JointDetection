from pathlib import Path

import torch
from inference_engine import Device, OnnxExporter, RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings
from pose_estimation import COCO_17, BottomUpSettings


class DotRtmo(torch.nn.Module):
    """Finds one person around the brightest pixel, all keypoints on it."""

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat: torch.Tensor = pixels.mean(dim=1).flatten(1).argmax(dim=1)
        width: int = pixels.shape[3]
        dot: torch.Tensor = torch.stack((flat % width, flat // width), dim=1).to(pixels.dtype)
        score: torch.Tensor = torch.full_like(dot[:, :1], 0.9)
        boxes: torch.Tensor = torch.cat((dot - 10, dot + 10, score), dim=1)
        return boxes[:, None], torch.cat((dot, score), dim=1)[:, None, None].expand(-1, 1, COCO_17.size, -1)


def dot_rtmo(directory: Path) -> BottomUpSettings:
    """Write ``DotRtmo`` as an ONNX model taking 320 x 320 pixels."""
    path: Path = directory / "rtmo.onnx"
    OnnxExporter().export(
        DotRtmo(), {"pixels": torch.rand(2, 3, 320, 320)}, ("dets", "keypoints"), {"pixels": {0: "batch"}}, path
    )
    return BottomUpSettings(
        weights=WeightsSettings(name=str(path)),
        input_width=320,
        input_height=320,
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX, device=Device.CPU),
    )
