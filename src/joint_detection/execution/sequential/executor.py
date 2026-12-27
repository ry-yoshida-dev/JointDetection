from collections.abc import Generator, Iterable
from dataclasses import dataclass
from typing import override

from image_container import ImageBatch

from ...models import RegionStage, SharedImages
from ...results import JointDetectionTensors
from ..executor import Executor


@dataclass(frozen=True)
class SequentialExecutor(Executor):
    """Runs one model after another in the thread of the caller, finishing a batch before reading the next."""

    @override
    def run(self, batches: Iterable[ImageBatch]) -> Generator[JointDetectionTensors]:
        """Run every configured model on every batch."""
        for batch in batches:
            images: SharedImages = SharedImages([batch])
            found: JointDetectionTensors = self.models.detect(images)
            embedding: RegionStage | None = self.models.embedding
            pose: RegionStage | None = self.models.pose
            yield self.models.combine(
                found,
                None if embedding is None else embedding.run(images, found.detections),
                None if pose is None else pose.run(images, found.detections),
            )
