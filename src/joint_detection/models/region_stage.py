from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import accumulate, pairwise
from threading import Lock

import torch
from inference_engine import widest_float_dtype
from license_kit import LicenseExpression
from object_detection import PackedDetectionTensors

from ..results import AlignedRows
from .region_describer import RegionDescriber
from .shared_images import SharedImages


@dataclass(frozen=True, eq=False)
class RegionStage:
    """
    Runs a region describer on the detections of its classes and aligns what it gives with all detections.

    Attributes
    ----------
    model : RegionDescriber
        Model to run, by one thread at a time.
    class_names : tuple[str, ...]
        Classes it runs on; empty for every class.
    """

    model: RegionDescriber
    class_names: tuple[str, ...]
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    @property
    def license(self) -> LicenseExpression:
        """
        License of the model's weights.

        Returns
        -------
        LicenseExpression
            With the terms of their training datasets.
        """
        return self.model.license

    def run(self, images: SharedImages, detections: PackedDetectionTensors) -> AlignedRows[torch.Tensor, torch.Tensor]:
        """
        Describe the detections of the classes, on their device.

        Parameters
        ----------
        images : SharedImages
            Images of the detections.
        detections : PackedDetectionTensors
            Every detection of the images.

        Returns
        -------
        AlignedRows[torch.Tensor, torch.Tensor]
            One row per detection, zeros and not present for other classes.
        """
        rows: torch.Tensor | None = detections.rows_of_classes(self.class_names) if self.class_names else None
        if rows is not None and len(rows) == len(detections):
            rows = None
        selected: PackedDetectionTensors = detections if rows is None else detections.select(rows)
        with self._lock:
            values: torch.Tensor = self.model.describe(images.on(self.model.device), selected)
        if len(values) != len(selected):
            raise ValueError(f"the model described {len(values)} of {len(selected)} detections.")
        if values.dtype == torch.float64:  # Not every device of the detections has it, e.g. MPS.
            values = values.to(widest_float_dtype(detections.device))
        values = values.to(detections.device)
        is_present: torch.Tensor = torch.ones(len(selected), dtype=torch.bool, device=values.device)
        if rows is None:
            return AlignedRows(values, is_present)
        shape: tuple[int, ...] = (len(detections), *values.shape[1:])
        return AlignedRows(
            values.new_zeros(shape).index_copy(0, rows, values),
            is_present.new_zeros(len(detections)).index_copy(0, rows, is_present),
        )

    def run_together(
        self, images: Sequence[SharedImages], detections: Sequence[PackedDetectionTensors]
    ) -> list[AlignedRows[torch.Tensor, torch.Tensor]]:
        """
        Describe the detections of several batches in one run of the model.

        Parameters
        ----------
        images : Sequence[SharedImages]
            Images of each batch.
        detections : Sequence[PackedDetectionTensors]
            Every detection of each batch, on one device.

        Returns
        -------
        list[AlignedRows[torch.Tensor, torch.Tensor]]
            What ``run`` gives for each batch, up to rounding.
        """
        if len(images) == 1:
            return [self.run(images[0], detections[0])]
        described: AlignedRows[torch.Tensor, torch.Tensor] = self.run(
            SharedImages([batch.on(self.model.device) for batch in images]),
            PackedDetectionTensors.concatenate(detections),
        )
        ends: list[int] = list(accumulate(len(part) for part in detections))
        return [
            AlignedRows(described.values[start:end], described.is_present[start:end])
            for start, end in pairwise([0, *ends])
        ]
