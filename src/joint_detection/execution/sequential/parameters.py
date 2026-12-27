from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from ..parameters import ExecutionParameters

if TYPE_CHECKING:
    from ...models import JointModels
    from .executor import SequentialExecutor


@dataclass(frozen=True, kw_only=True)
class SequentialParameters(ExecutionParameters):
    """Sequential execution, which has nothing to configure."""

    @override
    def build_executor(self, models: "JointModels") -> "SequentialExecutor":
        """Build the executor."""
        from .executor import SequentialExecutor

        return SequentialExecutor(models)
