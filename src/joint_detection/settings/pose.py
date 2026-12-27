from dataclasses import dataclass
from typing import TYPE_CHECKING

from .pose_backend import PoseBackend

if TYPE_CHECKING:
    from pose_estimation import TopDownSettings


@dataclass(frozen=True, kw_only=True)
class PoseSettings:
    """
    Where poses come from: the ``pose`` section of a configuration.

    Attributes
    ----------
    backend : PoseBackend
        None, the source, or a top-down estimator.
    top_down : TopDownSettings | None
        Settings of the PoseEstimation estimator for ``TOP_DOWN``.
    class_names : tuple[str, ...]
        Classes that get a pose, by name in the label set of the source; empty for every class. Detections of other
        classes stay in the result, marked as having none.

    Raises
    ------
    ValueError
        If ``top_down`` is not given exactly for ``TOP_DOWN``.
    """

    backend: PoseBackend = PoseBackend.NONE
    top_down: "TopDownSettings | None" = None
    class_names: tuple[str, ...] = ("person",)

    def __post_init__(self) -> None:
        if (self.top_down is not None) != (self.backend is PoseBackend.TOP_DOWN):
            raise ValueError(f"the top_down section belongs to pose backend top_down. got backend {self.backend}")
