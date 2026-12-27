import torch
from pose_estimation import (
    COCO_17,
)


class DotRtmo(torch.nn.Module):
    """Finds one person around the brightest pixel, all keypoints on it."""

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat: torch.Tensor = pixels.mean(dim=1).flatten(1).argmax(dim=1)
        width: int = pixels.shape[3]
        dot: torch.Tensor = torch.stack((flat % width, flat // width), dim=1).to(pixels.dtype)
        score: torch.Tensor = torch.full_like(dot[:, :1], 0.9)
        boxes: torch.Tensor = torch.cat((dot - 10, dot + 10, score), dim=1)
        return boxes[:, None], torch.cat((dot, score), dim=1)[:, None, None].expand(-1, 1, COCO_17.size, -1)
