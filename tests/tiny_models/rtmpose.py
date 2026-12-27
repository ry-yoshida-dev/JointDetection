from pathlib import Path

import torch
from inference_engine import Device, OnnxExporter, RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings
from pose_estimation import COCO_17, CropSettings, StandardLayout, TopDownBackend, TopDownSettings


class DotRtmPose(torch.nn.Module):
    """Peaks at the column and row of the brightest pixel for every keypoint but the last, which it never finds."""

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        columns: torch.Tensor = pixels.mean(dim=1).amax(dim=1)
        rows: torch.Tensor = pixels.mean(dim=1).amax(dim=2)
        return self._bins(columns), self._bins(rows)

    @staticmethod
    def _bins(profile: torch.Tensor) -> torch.Tensor:
        is_peak: torch.Tensor = torch.arange(2 * profile.shape[1]) == 2 * profile.argmax(dim=1, keepdim=True)
        heights: torch.Tensor = torch.tensor([0.5] * (COCO_17.size - 1) + [0.0])
        return is_peak.to(profile.dtype)[:, None] * heights[:, None]


def dot_rtmpose(directory: Path) -> TopDownSettings:
    """Write ``DotRtmPose`` as an ONNX model taking 100 x 100 pixels."""
    path: Path = directory / "rtmpose.onnx"
    OnnxExporter().export(
        DotRtmPose(), {"pixels": torch.rand(2, 3, 100, 100)}, ("simcc_x", "simcc_y"), {"pixels": {0: "batch"}}, path
    )
    return TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        weights=WeightsSettings(name=str(path)),
        layout=StandardLayout.COCO_17,
        input_width=100,
        input_height=100,
        cropping=CropSettings(padding=1.0),
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX, device=Device.CPU),
    )
