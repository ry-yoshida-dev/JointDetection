from collections.abc import Sequence
from dataclasses import dataclass
from typing import overload, override

from array_type import BoolArray, Float32Array, Float64Array, Int64Array
from object_detection import DetectionBatch

from .aligned_rows import AlignedRows
from .fields import JointDetectionFields
from .image import JointDetectionResult


@dataclass(frozen=True, eq=False, kw_only=True)
class JointDetectionBatch(
    JointDetectionFields[DetectionBatch, Float32Array, Float64Array, BoolArray], Sequence[JointDetectionResult]
):
    """
    Joint detections of one or more consecutive images on the host.

    Like ``DetectionBatch``, it is the ``Sequence`` of its images' results, which view the arrays without copying.
    """

    @override
    def __len__(self) -> int:
        return len(self.detections)

    @overload
    def __getitem__(self, index: int) -> JointDetectionResult: ...

    @overload
    def __getitem__(self, index: slice) -> "JointDetectionBatch": ...

    @override
    def __getitem__(self, index: int | slice) -> "JointDetectionResult | JointDetectionBatch":
        """
        Give the result of one image, or the batch of a range of images.

        Parameters
        ----------
        index : int | slice
            Image position, negative from the end, or a slice of positions.

        Returns
        -------
        JointDetectionResult | JointDetectionBatch
            For an integer, views of the arrays of this batch; for a slice, a batch of those images.
        """
        if isinstance(index, slice):
            rows, detections = self.detections.select_images(range(len(self))[index])
            return JointDetectionBatch(
                detections=detections,
                embedding_rows=self._taken(self.embedding_rows, rows),
                keypoint_rows=self._taken(self.keypoint_rows, rows),
                keypoint_layout=self.keypoint_layout,
            )
        view: slice = self.detections.row_groups.rows_of(index + len(self) if index < 0 else index)
        return JointDetectionResult(
            detections=self.detections[index],
            embedding_rows=self._taken(self.embedding_rows, view),
            keypoint_rows=self._taken(self.keypoint_rows, view),
            keypoint_layout=self.keypoint_layout,
        )

    @staticmethod
    def _taken[ValuesT: (Float32Array, Float64Array)](
        source: AlignedRows[ValuesT, BoolArray] | None, rows: slice | Int64Array
    ) -> AlignedRows[ValuesT, BoolArray] | None:
        return None if source is None else AlignedRows(source.values[rows], source.is_present[rows])
