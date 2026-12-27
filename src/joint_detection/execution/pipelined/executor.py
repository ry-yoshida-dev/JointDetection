from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from threading import Thread
from typing import TYPE_CHECKING, override

from image_container import ImageBatch

from ...models import RegionStage, SharedImages
from ...results import JointDetectionTensors
from ..executor import Executor
from .channel import Channel
from .region_lane import Found, RegionLane, Rows

if TYPE_CHECKING:
    from .parameters import PipelinedParameters

type AnyChannel = Channel[ImageBatch] | Channel[Found] | Channel[Rows]


@dataclass(frozen=True)
class PipelinedExecutor(Executor):
    """
    Runs the reader, the source and each configured region describer in a thread of its own, joined by bounded channels.

    The source sends what it found to the region describers and to the caller, and goes on with the next frames. Every
    thread keeps the order of its input, so the caller only takes one item from each channel to complete a result. A
    model that is not configured has no thread and no channel.

    Every thread issues its work on the default CUDA stream, which PyTorch gives to all threads, so the work of one
    model is ordered after the work its inputs come from without further synchronization.

    Attributes
    ----------
    models : JointModels
        Loaded models to run.
    parameters : PipelinedParameters
        Sizes of the queues and batches.
    """

    parameters: "PipelinedParameters"

    @override
    def run(self, batches: Iterable[ImageBatch]) -> Generator[JointDetectionTensors]:
        """
        Run every configured model on every batch.

        Closing the generator, an error, or its end stops and joins every thread. A thread waiting in ``batches`` for
        the next frame, e.g. of a camera, is joined once that frame arrives.
        """
        size: int = self.parameters.queue_size
        read: Channel[ImageBatch] = Channel(size)
        found: Channel[Found] = Channel(size)
        embedding: RegionLane | None = None if self.models.embedding is None else RegionLane(size)
        pose: RegionLane | None = None if self.models.pose is None else RegionLane(size)
        lanes: list[RegionLane] = [lane for lane in (embedding, pose) if lane is not None]
        inboxes: list[Channel[Found]] = [lane.found for lane in lanes]
        threads: list[Thread] = [
            self._thread(lambda: self._read(batches, read), None, [read]),
            self._thread(lambda: self._detect(read, [*inboxes, found]), read, [*inboxes, found]),
        ]
        for stage, lane in ((self.models.embedding, embedding), (self.models.pose, pose)):
            if stage is not None and lane is not None:
                threads.append(self._thread(partial(self._describe, stage, lane), lane.found, [lane.rows]))
        for thread in threads:
            thread.start()
        try:
            while items := found.take():
                yield self.models.combine(
                    items[0][1],
                    None if embedding is None else embedding.rows.take()[0],
                    None if pose is None else pose.rows.take()[0],
                )
        finally:
            read.cancel()
            found.cancel()
            for lane in lanes:
                lane.found.cancel()
                lane.rows.cancel()
            for thread in threads:
                thread.join()

    @staticmethod
    def _thread(work: Callable[[], None], inbox: AnyChannel | None, outboxes: Sequence[AnyChannel]) -> Thread:
        def guarded() -> None:
            error: BaseException | None = None
            try:
                work()
            except BaseException as raised:  # Whatever it is, it belongs to the caller, not to this thread.
                error = raised
            for outbox in outboxes:
                outbox.finish(error)
            if inbox is not None:
                inbox.cancel()

        # Daemonic, so that a result generator nobody closed does not keep the interpreter from exiting.
        return Thread(target=guarded, name="joint-detection", daemon=True)

    @staticmethod
    def _read(batches: Iterable[ImageBatch], read: Channel[ImageBatch]) -> None:
        for batch in batches:
            if not read.put(batch):
                return

    def _detect(self, read: Channel[ImageBatch], outboxes: Sequence[Channel[Found]]) -> None:
        while batches := read.take(self.parameters.max_batch_size):
            images: SharedImages = SharedImages(batches)
            item: Found = (images, self.models.detect(images))
            if not all(outbox.put(item) for outbox in outboxes):
                return

    @staticmethod
    def _describe(stage: RegionStage, lane: RegionLane) -> None:
        while items := lane.found.take():
            images, result = items[0]
            if not lane.rows.put(stage.run(images, result.detections)):
                return
