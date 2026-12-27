from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class AlignedRows[ValuesT, MaskT]:
    """
    What a model says about each detection, as an array or tensor with the rows of the detections.

    Attributes
    ----------
    values : ValuesT
        One row per detection, shape (N, ...); zeros, never NaN, where the model did not run.
    is_present : MaskT
        Whether the model ran on each detection, bool, shape (N,).
    """

    values: ValuesT
    is_present: MaskT
