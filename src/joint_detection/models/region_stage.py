from threading import Lock

import torch
from inference_engine import WidestFloat
from license_kit import UseAssessment
from object_detection import PackedDetectionTensors

from ..result import AlignedRows
from .region_describer import RegionDescriber
from .shared_images import SharedImages


class RegionStage:
    """
    Runs a region describer on the detections of its classes and aligns what it gives with all detections.

    Parameters
    ----------
    model : RegionDescriber
        Model to run, by one thread at a time.
    class_names : tuple[str, ...]
        Classes it runs on; empty for every class.
    """

    def __init__(self, model: RegionDescriber, class_names: tuple[str, ...]) -> None:
        self._model: RegionDescriber = model
        self._class_names: tuple[str, ...] = class_names
        self._lock: Lock = Lock()

    @property
    def use_assessment(self) -> UseAssessment | None:
        """
        Assessment of the intended use of the model's weights.

        Returns
        -------
        UseAssessment | None
            None without a use policy.
        """
        return self._model.use_assessment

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
        rows: torch.Tensor | None = detections.rows_of_classes(self._class_names) if self._class_names else None
        is_every: bool = rows is None or len(rows) == len(detections)
        selected: PackedDetectionTensors = detections if rows is None or is_every else detections.select(rows)
        with self._lock:
            values: torch.Tensor = self._model.describe(images.on(self._model.device), selected)
        if len(values) != len(selected):
            raise ValueError(f"the model described {len(values)} of {len(selected)} detections.")
        if values.dtype == torch.float64:  # Not every device of the detections has it, e.g. MPS.
            values = values.to(WidestFloat.of(detections.device))
        values = values.to(detections.device)
        is_present: torch.Tensor = torch.ones(len(selected), dtype=torch.bool, device=values.device)
        if rows is None or is_every:
            return AlignedRows(values, is_present)
        shape: tuple[int, ...] = (len(detections), *values.shape[1:])
        return AlignedRows(
            values.new_zeros(shape).index_copy(0, rows, values),
            is_present.new_zeros(len(detections)).index_copy(0, rows, is_present),
        )
