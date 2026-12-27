from enum import StrEnum

from .parameters import ExecutionParameters
from .pipelined import PipelinedParameters
from .sequential import SequentialParameters


class ExecutionMode(StrEnum):
    """
    How the configured models run, with the same results either way.

    Attributes
    ----------
    SEQUENTIAL : str
        One after another in the thread of the caller, one frame at a time.
    PIPELINED : str
        Each in its own thread: embedding and pose at the same time, while the source works on later frames.
    """

    SEQUENTIAL = "sequential"
    PIPELINED = "pipelined"

    @property
    def parameters_type(self) -> type[ExecutionParameters]:
        """
        Dataclass of the ``parameters`` section.

        Returns
        -------
        type[ExecutionParameters]
            Parameters of this mode.
        """
        match self:
            case ExecutionMode.SEQUENTIAL:
                return SequentialParameters
            case ExecutionMode.PIPELINED:
                return PipelinedParameters
