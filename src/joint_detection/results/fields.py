from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..outputs import JointOutputs
from .aligned_rows import AlignedRows

if TYPE_CHECKING:
    from pose_estimation import KeypointLayout


@dataclass(frozen=True, eq=False, kw_only=True)
class JointDetectionFields[DetectionsT, EmbeddingsT, KeypointsT, MaskT]:
    """
    Detections with an embedding and a pose of each, in arrays with the same rows: what every form of result shares.

    ``outputs`` says whether embeddings and poses were configured; asking for one that was not is an error. A
    detection a configured model did not run on, for its class, has a row of zeros and False in ``is_embedded`` or
    ``is_pose_estimated``. No value is ever NaN.

    Attributes
    ----------
    detections : DetectionsT
        Boxes, confidences and classes, as ObjectDetection gives them.
    embedding_rows : AlignedRows[EmbeddingsT, MaskT] | None
        Embeddings and which rows have one; None when not configured.
    keypoint_rows : AlignedRows[KeypointsT, MaskT] | None
        Keypoints and which rows have them; None when not configured.
    keypoint_layout : KeypointLayout | None
        Meaning of each keypoint; None when no pose is configured.
    """

    detections: DetectionsT
    embedding_rows: AlignedRows[EmbeddingsT, MaskT] | None = None
    keypoint_rows: AlignedRows[KeypointsT, MaskT] | None = None
    keypoint_layout: "KeypointLayout | None" = None

    @property
    def outputs(self) -> JointOutputs:
        """
        What this result carries besides detections.

        Returns
        -------
        JointOutputs
            Whether embeddings and poses are here.
        """
        return JointOutputs(
            is_embedding_produced=self.embedding_rows is not None, is_pose_produced=self.keypoint_rows is not None
        )

    @property
    def embeddings(self) -> EmbeddingsT:
        """
        Appearance embedding of each detection.

        Returns
        -------
        EmbeddingsT
            float32 values, of unit length if the configuration asks for it, shape (N, D); zeros where
            ``is_embedded`` is False.

        Raises
        ------
        LookupError
            If no embedding is configured.
        """
        return self._embedding_rows().values

    @property
    def is_embedded(self) -> MaskT:
        """
        Whether each detection has an embedding.

        Returns
        -------
        MaskT
            bool, shape (N,).

        Raises
        ------
        LookupError
            If no embedding is configured.
        """
        return self._embedding_rows().is_present

    @property
    def keypoints(self) -> KeypointsT:
        """
        Keypoints of each detection.

        Returns
        -------
        KeypointsT
            x, y in pixels of the image and confidence, shape (N, K, 3); all three are zero for a keypoint that was
            not located and where ``is_pose_estimated`` is False.

        Raises
        ------
        LookupError
            If no pose is configured.
        """
        return self._keypoint_rows().values

    @property
    def is_pose_estimated(self) -> MaskT:
        """
        Whether a pose was estimated for each detection.

        Returns
        -------
        MaskT
            bool, shape (N,).

        Raises
        ------
        LookupError
            If no pose is configured.
        """
        return self._keypoint_rows().is_present

    def _embedding_rows(self) -> AlignedRows[EmbeddingsT, MaskT]:
        if self.embedding_rows is None:
            raise LookupError("this result has no embeddings: the configuration has no encoder.")
        return self.embedding_rows

    def _keypoint_rows(self) -> AlignedRows[KeypointsT, MaskT]:
        if self.keypoint_rows is None:
            raise LookupError("this result has no keypoints: the pose backend of the configuration is none.")
        return self.keypoint_rows
