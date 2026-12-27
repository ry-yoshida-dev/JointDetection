from abc import ABC, abstractmethod
from collections.abc import Generator, Iterable
from dataclasses import dataclass

from image_container import ImageBatch

from ..models import JointModels
from ..results import JointDetectionTensors


@dataclass(frozen=True)
class Executor(ABC):
    """
    Runs the models over a stream of image batches, giving results in the order of the batches.

    Attributes
    ----------
    models : JointModels
        Loaded models to run.
    """

    models: JointModels

    @abstractmethod
    def run(self, batches: Iterable[ImageBatch]) -> Generator[JointDetectionTensors]:
        """
        Run every configured model on every batch.

        Parameters
        ----------
        batches : Iterable[ImageBatch]
            Images, read lazily.

        Yields
        ------
        JointDetectionTensors
            Results of one or more consecutive batches. An error of the iterable or of a model is raised here, after
            the results before it.
        """
