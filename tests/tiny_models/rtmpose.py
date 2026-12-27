import torch
from pose_estimation import (
    COCO_17,
)


class DotRtmPose(torch.nn.Module):
    """Peaks at the column and row of the brightest pixel for every keypoint but the last, which it never finds."""

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        columns: torch.Tensor = pixels.mean(dim=1).amax(dim=1)
        rows: torch.Tensor = pixels.mean(dim=1).amax(dim=2)
        return self._bins(columns), self._bins(rows)

    @staticmethod
    def _bins(profile: torch.Tensor) -> torch.Tensor:
        peaks: torch.Tensor = torch.zeros(len(profile), COCO_17.size, 2 * profile.shape[1])
        peaks[torch.arange(len(profile)), :-1, 2 * profile.argmax(dim=1)] = 0.5
        return peaks
