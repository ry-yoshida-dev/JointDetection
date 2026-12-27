from dataclasses import dataclass, field, replace
from threading import Lock
from typing import TYPE_CHECKING

import torch

from ..result import AlignedRows, JointDetectionTensors
from .box_source import BoxSource
from .region_stage import RegionStage
from .shared_images import SharedImages

if TYPE_CHECKING:
    from pose_estimation import KeypointLayout


@dataclass(frozen=True)
class JointModels:
    """
    The loaded models of a configuration, for an executor to run.

    Attributes
    ----------
    source : BoxSource
        Finds the boxes.
    embedding : RegionStage | None
        Computes embeddings; None when they come from the source or are not configured.
    pose : RegionStage | None
        Computes keypoints; None when they come from the source or are not configured.
    pose_layout : KeypointLayout | None
        Layout of the keypoints ``pose`` computes.
    """

    source: BoxSource
    embedding: RegionStage | None = None
    pose: RegionStage | None = None
    pose_layout: "KeypointLayout | None" = None
    _source_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def detect(self, images: SharedImages) -> JointDetectionTensors:
        """
        Run the source, by one thread at a time.

        Parameters
        ----------
        images : SharedImages
            Images of any sizes.

        Returns
        -------
        JointDetectionTensors
            Detections, with the embeddings and poses taken from the source.
        """
        with self._source_lock:
            return self.source.detect(images)

    def combine(
        self,
        found: JointDetectionTensors,
        embeddings: AlignedRows[torch.Tensor, torch.Tensor] | None,
        keypoints: AlignedRows[torch.Tensor, torch.Tensor] | None,
    ) -> JointDetectionTensors:
        """
        Complete the result of the source with what the region describers computed.

        Parameters
        ----------
        found : JointDetectionTensors
            Result of the source.
        embeddings : AlignedRows[torch.Tensor, torch.Tensor] | None
            Result of ``embedding``; None without it.
        keypoints : AlignedRows[torch.Tensor, torch.Tensor] | None
            Result of ``pose``; None without it.

        Returns
        -------
        JointDetectionTensors
            Everything the configuration asks for.
        """
        if embeddings is not None:
            found = replace(found, embedding_rows=embeddings)
        if keypoints is not None:
            found = replace(found, keypoint_rows=keypoints, keypoint_layout=self.pose_layout)
        return found
