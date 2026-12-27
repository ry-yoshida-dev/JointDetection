import torch

from ...models import SharedImages
from ...results import AlignedRows, JointDetectionTensors
from .channel import Channel

type Found = tuple[SharedImages, JointDetectionTensors]
type Rows = AlignedRows[torch.Tensor, torch.Tensor]


class RegionLane:
    """
    Channels around the thread of one region describer.

    Parameters
    ----------
    capacity : int
        Most items waiting in each channel.

    Attributes
    ----------
    found : Channel[Found]
        Images with their detections, from the source.
    rows : Channel[Rows]
        What the model computed for the detections of each item, to the caller.
    """

    def __init__(self, capacity: int) -> None:
        self.found: Channel[Found] = Channel(capacity)
        self.rows: Channel[Rows] = Channel(capacity)
