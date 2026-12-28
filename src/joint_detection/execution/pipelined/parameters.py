from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from inference_engine import Device

from ..parameters import ExecutionParameters

if TYPE_CHECKING:
    from ...models import JointModels
    from ..executor import Executor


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
        stream the models keep up with is never delayed. The source never takes more than the
        ``execution.batch_size`` of its own settings, which has to be raised as well where it is 1. If a model fails on
        one of the frames taken together, none of them gives a result.
    is_region_batched : bool
        Whether embedding and pose, each on its own, run once on the detections of the frames that already wait in
        front of them, as many as fit in one call of the model: its ``execution.batch_size``, or half of it for a pose
        model with the flip test, counting detections of every class. No more images are taken together than the
        ``execution.batch_size`` of the source or ``queue_size``, whichever is larger. No frame waits for others to
        arrive.

    Notes
    -----
    A model on MPS makes the execution sequential, without threads, queues or batching of waiting frames: PyTorch cannot
    take MPS work from several threads, and models that share the one GPU gain nothing from them.

    Batching changes the arithmetic of a model by rounding, which can move a keypoint of very low confidence far, and
    which frames wait depends on timing. For results that repeat exactly, keep ``max_batch_size`` 1 and set
    ``is_region_batched`` to False.

    Raises
    ------
    ValueError
        If a size is not positive, or ``max_batch_size`` exceeds ``queue_size``, so that no batch could be that large.
    """

    queue_size: int = 2
    max_batch_size: int = 1
    is_region_batched: bool = True

    def __post_init__(self) -> None:
        if self.queue_size <= 0 or self.max_batch_size <= 0:
            raise ValueError(f"sizes must be positive. got {self.queue_size} and {self.max_batch_size}")
        if self.max_batch_size > self.queue_size:
            raise ValueError(f"max_batch_size {self.max_batch_size} exceeds queue_size {self.queue_size}.")

    @override
    def build_executor(self, models: "JointModels") -> "Executor":
        """Build the executor, a sequential one if a model runs on MPS."""
        # PyTorch aborts the process when two threads issue MPS work at once, and the caller copying a result is one.
        if any(device.type == Device.MPS for device in models.devices):
            from ..sequential.executor import SequentialExecutor

            return SequentialExecutor(models)
        from .executor import PipelinedExecutor

        return PipelinedExecutor(models, self)
