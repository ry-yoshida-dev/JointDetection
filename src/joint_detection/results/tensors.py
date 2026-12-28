from collections.abc import Sequence
from dataclasses import dataclass

import torch
from inference_engine import HostDownloader
from object_detection import PackedDetectionTensors

from .aligned_rows import AlignedRows
from .batch import JointDetectionBatch
from .fields import JointDetectionFields


@dataclass(frozen=True, eq=False, kw_only=True)
class JointDetectionTensors(JointDetectionFields[PackedDetectionTensors, torch.Tensor, torch.Tensor, torch.Tensor]):
    """Joint detections of one or more consecutive images on the device that found them, as the detector gives them."""

    def __len__(self) -> int:
        return len(self.detections.image_sizes)

    @classmethod
    def concatenate(cls, parts: Sequence["JointDetectionTensors"]) -> "JointDetectionTensors":
        """
        Join the results of one detector.

        Parameters
        ----------
        parts : Sequence[JointDetectionTensors]
            Results on one device, at least one.

        Returns
        -------
        JointDetectionTensors
            The images of all parts, in order.

        Raises
        ------
        ValueError
            If there are no parts, or they do not carry the same outputs.
        """
        if len(parts) == 1:
            return parts[0]
        return cls(
            detections=PackedDetectionTensors.concatenate([part.detections for part in parts]),
            embedding_rows=cls._joined([part.embedding_rows for part in parts]),
            keypoint_rows=cls._joined([part.keypoint_rows for part in parts]),
            keypoint_layout=parts[0].keypoint_layout,
        )

    def to_batch(self) -> JointDetectionBatch:
        """
        Copy the result to the host.

        Returns
        -------
        JointDetectionBatch
            The same rows as NumPy arrays, which share no memory with this result.
        """
        embeddings: AlignedRows[torch.Tensor, torch.Tensor] | None = self._copied(self.embedding_rows)
        keypoints: AlignedRows[torch.Tensor, torch.Tensor] | None = self._copied(self.keypoint_rows)
        return JointDetectionBatch(
            detections=self.detections.to_batch(),
            embedding_rows=None
            if embeddings is None
            else AlignedRows(embeddings.values.float().numpy(), embeddings.is_present.numpy()),
            keypoint_rows=None
            if keypoints is None
            else AlignedRows(keypoints.values.double().numpy(), keypoints.is_present.numpy()),
            keypoint_layout=self.keypoint_layout,
        )

    @staticmethod
    def _copied(rows: AlignedRows[torch.Tensor, torch.Tensor] | None) -> AlignedRows[torch.Tensor, torch.Tensor] | None:
        # Tensor.cpu copies nothing on the CPU.
        return None if rows is None else AlignedRows(*HostDownloader.tensors([rows.values, rows.is_present]))

    @staticmethod
    def _joined(
        parts: Sequence[AlignedRows[torch.Tensor, torch.Tensor] | None],
    ) -> AlignedRows[torch.Tensor, torch.Tensor] | None:
        given: list[AlignedRows[torch.Tensor, torch.Tensor]] = [part for part in parts if part is not None]
        if not given:
            return None
        if len(given) != len(parts):
            raise ValueError("parts must carry the same outputs.")
        return AlignedRows(torch.cat([part.values for part in given]), torch.cat([part.is_present for part in given]))
