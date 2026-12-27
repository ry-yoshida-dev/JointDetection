from dataclasses import dataclass, field

from dataclass_initializer import DataclassInitializer

from .mode import ExecutionMode
from .parameters import ExecutionParameters


@dataclass(frozen=True, kw_only=True)
class ExecutionSettings:
    """
    How the configured models run together: the ``execution`` section of a configuration.

    Attributes
    ----------
    mode : ExecutionMode
        Sequential or pipelined, with the same results.
    parameters : dict[str, object | None]
        Fields of the mode's parameter dataclass; missing ones take their defaults. Not compared.
    mode_parameters : ExecutionParameters
        The dataclass built from ``parameters``, compared in their place; not a section field.

    Raises
    ------
    ValueError
        If a parameter is unknown or invalid for the mode.
    TypeError
        If a parameter has a value of another type.
    """

    mode: ExecutionMode = ExecutionMode.PIPELINED
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None], compare=False)
    mode_parameters: ExecutionParameters = field(init=False)

    def __post_init__(self) -> None:
        parameters: ExecutionParameters = DataclassInitializer.build(self.mode.parameters_type, self.parameters)
        object.__setattr__(self, "mode_parameters", parameters)
