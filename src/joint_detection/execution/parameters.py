from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import JointModels
    from .executor import Executor


class ExecutionParameters(ABC):
    """Parameters of one execution mode, which build its executor."""

    @abstractmethod
    def build_executor(self, models: "JointModels") -> "Executor":
        """
        Build the executor of the mode.

        Parameters
        ----------
        models : JointModels
            Loaded models to run.

        Returns
        -------
        Executor
            The executor; it starts no thread until it runs.
        """
