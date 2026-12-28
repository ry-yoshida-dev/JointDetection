from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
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

type AnyChannel = Channel[ImageBatch] | Channel[Found] | Channel[JointDetectionTensors] | Channel[Rows]


@dataclass(frozen=True)
class PipelinedExecutor(Executor):
    """
    Runs the reader, the source and each configured region describer in a thread of its own, joined by bounded channels.

    The source sends what it found to the region describers and to the caller, and goes on with the next frames. Every
    thread keeps the order of its input. A region describer gives one item for each it took, even if it ran the model
    on several at once, so the caller only takes one item from each channel to complete a result. A model that is not
    configured has no thread and no channel.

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
        found: Channel[JointDetectionTensors] = Channel(size)
        embedding: RegionLane | None = None if self.models.embedding is None else RegionLane(size)
        pose: RegionLane | None = None if self.models.pose is None else RegionLane(size)
        lanes: list[RegionLane] = [lane for lane in (embedding, pose) if lane is not None]
        inboxes: list[Channel[Found]] = [lane.found for lane in lanes]
        threads: list[Thread] = [
            self._thread(lambda: self._read(batches, read), None, [read]),
            self._thread(lambda: self._detect(read, inboxes, found), read, [*inboxes, found]),
        ]
        for stage, lane in ((self.models.embedding, embedding), (self.models.pose, pose)):
            if stage is not None and lane is not None:
                threads.append(self._thread(partial(self._describe, stage, lane), lane.found, [lane.rows]))
        started: list[Thread] = []
        try:
            for thread in threads:
                thread.start()
                started.append(thread)
            while results := found.take():
                yield self.models.combine(
                    results[0],
                    None if embedding is None else embedding.rows.take()[0],
                    None if pose is None else pose.rows.take()[0],
                )
            for lane in lanes:
                lane.rows.take()  # Empty by now, but raises an error that came after the last rows.
        finally:
            read.cancel()
            found.cancel()
            for lane in lanes:
                lane.found.cancel()
                lane.rows.cancel()
            for thread in started:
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

    def _detect(
        self, read: Channel[ImageBatch], inboxes: Sequence[Channel[Found]], found: Channel[JointDetectionTensors]
    ) -> None:
        # The source would run on more images one part after another, and the first would only wait for the last.
        limit: int = min(self.parameters.max_batch_size, self.models.source.batch_size)
        while batches := read.take(limit, len):
            images: SharedImages = SharedImages(batches)
            result: JointDetectionTensors = self.models.detect(images)
            # The caller gets no images, so that what waits for it does not keep them on the device.
            if not (all(inbox.put((images, result)) for inbox in inboxes) and found.put(result)):
                return

    def _describe(self, stage: RegionStage, lane: RegionLane) -> None:
        while items := self._take_regions(stage, lane):
            if not all(lane.rows.put(rows) for rows in self._described(stage, items)):
                return

    def _take_regions(self, stage: RegionStage, lane: RegionLane) -> list[Found]:
        if not self.parameters.is_region_batched:
            return lane.found.take()
        # Together, the images are copied and padded to one size, so detections alone must not set their number.
        most_images: int = max(self.models.source.batch_size, self.parameters.queue_size)
        # Detections of every class count: the number the model runs on is known only on their device.
        return lane.found.take(
            stage.model.batch_size,
            lambda item: len(item[1].detections),
            lambda items: sum(len(result) for _, result in items) <= most_images,
        )

    @staticmethod
    def _described(stage: RegionStage, items: Sequence[Found]) -> Iterator[Rows]:
        try:
            together: list[Rows] = stage.run_together(
                [images for images, _ in items], [result.detections for _, result in items]
            )
        except Exception as raised:
            if len(items) == 1:
                raise
            error: Exception = raised
        else:
            yield from together
            return
        # One item at a time, so that those before the failing one still reach the caller.
        for images, result in items:
            yield stage.run(images, result.detections)
        # No single item is at fault, so running them together is: hiding that would silently lose the batching.
        raise error
