from enum import StrEnum


class PoseBackend(StrEnum):
    """
    Where the pose of each detection comes from.

    Attributes
    ----------
    NONE : str
        No pose.
    FROM_SOURCE : str
        The model that finds the boxes gives it.
    TOP_DOWN : str
        A PoseEstimation top-down estimator computes it from the box.
    """

    NONE = "none"
    FROM_SOURCE = "from_source"
    TOP_DOWN = "top_down"
