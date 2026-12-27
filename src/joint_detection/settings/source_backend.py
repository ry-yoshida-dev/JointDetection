from enum import StrEnum


class SourceBackend(StrEnum):
    """
    Kind of model that finds the boxes, by the section of ``source`` that configures it.

    Attributes
    ----------
    DETECTOR : str
        An ObjectDetection detector: boxes only.
    BOTTOM_UP : str
        A bottom-up pose estimator of PoseEstimation: boxes of persons and their poses in the same pass.
    """

    DETECTOR = "detector"
    BOTTOM_UP = "bottom_up"

    @property
    def is_embedding_given(self) -> bool:
        """
        Whether the model gives an appearance embedding of each box in the same pass.

        Returns
        -------
        bool
            False for every current source.
        """
        match self:
            case SourceBackend.DETECTOR | SourceBackend.BOTTOM_UP:
                return False

    @property
    def is_pose_given(self) -> bool:
        """
        Whether the model gives a pose of each box in the same pass.

        Returns
        -------
        bool
            True for bottom-up estimators.
        """
        match self:
            case SourceBackend.DETECTOR:
                return False
            case SourceBackend.BOTTOM_UP:
                return True
