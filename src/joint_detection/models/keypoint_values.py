from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from pose_estimation import PoseTensors


def keypoint_values(poses: "PoseTensors") -> torch.Tensor:
    """
    Join the coordinates and scores of poses, with zeros for keypoints that were not located.

    Parameters
    ----------
    poses : PoseTensors
        Poses of any PoseEstimation estimator.

    Returns
    -------
    torch.Tensor
        x, y and confidence, shape (N, K, 3), in the dtype of the coordinates.
    """
    values: torch.Tensor = torch.cat((poses.coordinates, poses.scores.to(poses.coordinates.dtype).unsqueeze(2)), dim=2)
    return values.masked_fill(~poses.is_valid.unsqueeze(2), 0.0)
