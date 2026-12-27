from dataclasses import dataclass


@dataclass(frozen=True)
class JointOutputs:
    """
    What every result carries besides detections, known from the configuration alone.

    An application compares it with what its tracker needs before any weights are loaded.

    Attributes
    ----------
    is_embedding_produced : bool
        Whether results carry appearance embeddings.
    is_pose_produced : bool
        Whether results carry keypoints.
    """

    is_embedding_produced: bool
    is_pose_produced: bool
