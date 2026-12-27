from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from ..parameters import ExecutionParameters

if TYPE_CHECKING:
    from ...models import JointModels
    from .executor import PipelinedExecutor


@dataclass(frozen=True, kw_only=True)
class PipelinedParameters(ExecutionParameters):
    """
    Queues and batching of pipelined execution.

    Attributes
    ----------
    queue_size : int
        Most items waiting in front of each model and of the caller. Longer queues even out models of varying
        duration, but let a reader faster than the models run further ahead, which adds latency.
    max_batch_size : int
        Most consecutive frames the source takes at once. Only frames already waiting are taken together, so a live
        stream the models keep up with is never delayed; embedding and pose then work on the same batch. Batching
        changes the arithmetic of a model by rounding, which can move a keypoint of very low confidence far.

    Raises
    ------
    ValueError
        If a size is not positive, or ``max_batch_size`` exceeds ``queue_size``, so that no batch could be that large.
    """

    queue_size: int = 2
    max_batch_size: int = 1

    def __post_init__(self) -> None:
        if self.queue_size <= 0 or self.max_batch_size <= 0:
            raise ValueError(f"sizes must be positive. got {self.queue_size} and {self.max_batch_size}")
        if self.max_batch_size > self.queue_size:
            raise ValueError(f"max_batch_size {self.max_batch_size} exceeds queue_size {self.queue_size}.")

    @override
    def build_executor(self, models: "JointModels") -> "PipelinedExecutor":
        """Build the executor."""
        from .executor import PipelinedExecutor

        return PipelinedExecutor(models, self)
