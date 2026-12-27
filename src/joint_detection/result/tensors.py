from dataclasses import dataclass

import torch
from object_detection import PackedDetectionTensors

from .aligned_rows import AlignedRows
from .batch import JointDetectionBatch
from .fields import JointDetectionFields


@dataclass(frozen=True, eq=False, kw_only=True)
class JointDetectionTensors(JointDetectionFields[PackedDetectionTensors, torch.Tensor, torch.Tensor, torch.Tensor]):
    """Joint detections of one or more consecutive images on the device that found them, as the detector gives them."""

    def __len__(self) -> int:
        return len(self.detections.image_sizes)

    def to_batch(self) -> JointDetectionBatch:
        """
        Copy the result to the host.

        Returns
        -------
        JointDetectionBatch
            The same rows as NumPy arrays.
        """
        embeddings: AlignedRows[torch.Tensor, torch.Tensor] | None = self.embedding_rows
        keypoints: AlignedRows[torch.Tensor, torch.Tensor] | None = self.keypoint_rows
        return JointDetectionBatch(
            detections=self.detections.to_batch(),
            embedding_rows=None
            if embeddings is None
            else AlignedRows(embeddings.values.cpu().float().numpy(), embeddings.is_present.cpu().numpy()),
            keypoint_rows=None
            if keypoints is None
            else AlignedRows(keypoints.values.cpu().double().numpy(), keypoints.is_present.cpu().numpy()),
            keypoint_layout=self.keypoint_layout,
        )
