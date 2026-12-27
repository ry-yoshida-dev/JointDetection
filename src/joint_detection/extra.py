from enum import StrEnum
from importlib.util import find_spec


class Extra(StrEnum):
    """
    Optional dependencies of the distribution, each the package of a model a configuration may name.

    Attributes
    ----------
    POSE : str
        PoseEstimation: top-down estimators and the bottom-up source.
    EMBEDDING : str
        ImageEncoding: appearance encoders.
    """

    POSE = "pose"
    EMBEDDING = "embedding"

    @property
    def module(self) -> str:
        """
        Import name of the package.

        Returns
        -------
        str
            Module installed by the extra.
        """
        match self:
            case Extra.POSE:
                return "pose_estimation"
            case Extra.EMBEDDING:
                return "image_encoding"

    def require(self) -> None:
        """
        Check that the package is installed, without importing it.

        Raises
        ------
        ModuleNotFoundError
            If it is not installed.
        """
        if find_spec(self.module) is None:
            raise ModuleNotFoundError(
                f"this configuration needs {self.module}; install joint-detection[{self.value}].", name=self.module
            )
