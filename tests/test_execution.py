import threading
import time
import weakref
from collections.abc import Callable, Generator, Iterable, Iterator
from itertools import count, pairwise
from typing import override

import numpy as np
import pytest
from array_type import BoolArray, Float64Array, UInt8Array
from image_container import ArrayImageContainer, ChannelOrder, ImageBatch
from object_detection_format import Coco80Class
from pose_estimation import COCO_17
from stub_models import StubBoxSource, StubRegionDescriber

from joint_detection import (
    ExecutionMode,
    ExecutionSettings,
    JointDetectionBatch,
    JointDetectionResult,
    JointDetectionTensors,
    JointOutputs,
)
from joint_detection.execution import Executor
from joint_detection.execution.sequential.executor import SequentialExecutor
from joint_detection.models import JointModels, RegionStage, SharedImages

EMBEDDING: tuple[int, ...] = (8,)
POSE: tuple[int, ...] = (17, 3)
PERSONS: tuple[str, ...] = ("person",)


def frame(value: int) -> ImageBatch:
    pixels: UInt8Array = np.full((20, 30, 3), value, dtype=np.uint8)
    return ImageBatch.from_inputs([ArrayImageContainer(pixels, ChannelOrder.RGB)])


def joint_models(
    is_embedded: bool,
    is_posed: bool,
    *,
    is_source_posed: bool = False,
    seconds: float = 0.0,
    source: StubBoxSource | None = None,
) -> JointModels:
    return JointModels(
        source=StubBoxSource(seconds=seconds, is_posed=is_source_posed) if source is None else source,
        embedding=RegionStage(StubRegionDescriber(EMBEDDING, seconds=seconds), PERSONS) if is_embedded else None,
        pose=RegionStage(StubRegionDescriber(POSE, seconds=seconds), PERSONS) if is_posed else None,
        pose_layout=COCO_17 if is_posed else None,
    )


def sequential_frames(models: JointModels, values: Iterable[int]) -> list[JointDetectionResult]:
    return frames_of(executor(models, ExecutionMode.SEQUENTIAL).run(map(frame, values)))


def endless(models: JointModels) -> Generator[JointDetectionTensors]:
    return pipelined(models).run(frame(1) for _ in count())


def executor(models: JointModels, mode: ExecutionMode, **parameters: int) -> Executor:
    return ExecutionSettings(mode=mode, parameters=dict(parameters)).mode_parameters.build_executor(models)


def pipelined(models: JointModels, **parameters: int) -> Executor:
    return executor(models, ExecutionMode.PIPELINED, **parameters)


def frames_of(results: Iterator[JointDetectionTensors]) -> list[JointDetectionResult]:
    batches: list[JointDetectionBatch] = [result.to_batch() for result in results]
    return [result for batch in batches for result in batch]


def assert_same(actual: list[JointDetectionResult], expected: list[JointDetectionResult]) -> None:
    assert len(actual) == len(expected)
    for one, other in zip(actual, expected, strict=True):
        assert one.outputs == other.outputs
        np.testing.assert_array_equal(one.detections.xyxy, other.detections.xyxy)
        np.testing.assert_array_equal(one.detections.confidences, other.detections.confidences)
        np.testing.assert_array_equal(one.detections.class_indices, other.detections.class_indices)
        if one.outputs.is_embedding_produced:
            np.testing.assert_array_equal(one.embeddings, other.embeddings)
            np.testing.assert_array_equal(one.is_embedded, other.is_embedded)
        if one.outputs.is_pose_produced:
            np.testing.assert_array_equal(one.keypoints, other.keypoints)
            np.testing.assert_array_equal(one.is_pose_estimated, other.is_pose_estimated)


@pytest.mark.parametrize("mode", ExecutionMode)
@pytest.mark.parametrize("is_source_posed", [False, True], ids=["boxes", "boxes-and-poses"])
@pytest.mark.parametrize("is_posed", [False, True], ids=["no-pose", "pose"])
@pytest.mark.parametrize("is_embedded", [False, True], ids=["no-embedding", "embedding"])
def test_every_combination(is_embedded: bool, is_posed: bool, is_source_posed: bool, mode: ExecutionMode) -> None:
    values: list[int] = [3, 0, 5, 1, 2, 0]
    models: JointModels = joint_models(is_embedded, is_posed, is_source_posed=is_source_posed)
    results: list[JointDetectionResult] = frames_of(executor(models, mode).run(map(frame, values)))
    assert [len(result) for result in results] == values
    for value, result in zip(values, results, strict=True):
        assert result.outputs == JointOutputs(is_embedded, is_posed or is_source_posed)
        is_person: BoolArray = result.detections.class_indices == Coco80Class.PERSON
        described: Float64Array = 100.0 * value + result.detections.xyxy[:, 0] + 1.0
        if is_embedded:
            assert result.embeddings.shape == (value, 8)
            assert result.embeddings.dtype == np.float32
            np.testing.assert_array_equal(result.is_embedded, is_person)
            np.testing.assert_array_equal(result.embeddings[:, 0], np.where(is_person, described, 0.0))
        if is_posed:
            assert result.keypoints.shape == (value, 17, 3)
            assert result.keypoint_layout is COCO_17
            np.testing.assert_array_equal(result.is_pose_estimated, is_person)
            np.testing.assert_array_equal(result.keypoints[:, 0, 0], np.where(is_person, described, 0.0))
        if is_source_posed and not is_posed:
            assert result.is_pose_estimated.all()


@pytest.mark.parametrize("batching", [1, 4])
def test_pipelined_equals_sequential(batching: int) -> None:
    values: list[int] = [index % 7 for index in range(60)]
    models: JointModels = joint_models(True, True)
    expected: list[JointDetectionResult] = frames_of(executor(models, ExecutionMode.SEQUENTIAL).run(map(frame, values)))
    actual: list[JointDetectionResult] = frames_of(
        pipelined(models, queue_size=4, max_batch_size=batching).run(map(frame, values))
    )
    assert_same(actual, expected)


@pytest.mark.parametrize("mode", ExecutionMode)
def test_no_frames(mode: ExecutionMode) -> None:
    assert list(executor(joint_models(True, True), mode).run([])) == []


def test_only_configured_models_get_a_thread() -> None:
    for is_embedded, is_posed, expected in ((False, False, 2), (True, False, 3), (False, True, 3), (True, True, 4)):
        results: Generator[JointDetectionTensors] = pipelined(joint_models(is_embedded, is_posed)).run(
            frame(1) for _ in count()
        )
        next(results)
        assert sum(thread.name == "joint-detection" for thread in threading.enumerate()) == expected
        results.close()


def test_embedding_and_pose_overlap_within_a_frame() -> None:
    embedding: StubRegionDescriber = StubRegionDescriber(EMBEDDING, seconds=0.1)
    pose: StubRegionDescriber = StubRegionDescriber(POSE, seconds=0.1)
    models: JointModels = JointModels(StubBoxSource(), RegionStage(embedding, ()), RegionStage(pose, ()), COCO_17)
    list(pipelined(models).run([frame(1)]))
    assert max(embedding.spans[0][0], pose.spans[0][0]) < min(embedding.spans[0][1], pose.spans[0][1])


def test_source_works_ahead() -> None:
    models: JointModels = joint_models(True, True, seconds=0.03)
    start: float = time.perf_counter()
    assert len(list(pipelined(models).run(frame(1) for _ in range(20)))) == 20
    # Sequentially, three models of 30 ms take 1.8 s for 20 frames; pipelined, one takes 0.6 s.
    assert time.perf_counter() - start < 1.3


def test_waiting_frames_are_batched_in_order() -> None:
    source: StubBoxSource = StubBoxSource(seconds=0.02)
    values: list[int] = [1, 2, 3, 0, 2, 1, 4, 1, 2, 3, 1, 1]
    executing: Executor = pipelined(joint_models(True, False, source=source), queue_size=4, max_batch_size=4)
    assert [len(result) for result in frames_of(executing.run(map(frame, values)))] == values
    assert max(source.batch_sizes) > 1
    assert max(source.batch_sizes) <= 4


def test_source_takes_no_more_frames_than_its_model() -> None:
    source: StubBoxSource = StubBoxSource(seconds=0.01, batch_size=2)
    executing: Executor = pipelined(joint_models(False, False, source=source), queue_size=4, max_batch_size=4)
    assert len(frames_of(executing.run(frame(1) for _ in range(12)))) == 12
    assert max(source.batch_sizes) == 2


def test_waiting_detections_are_described_together() -> None:
    values: list[int] = [2, 3, 0, 1, 7, 2, 2, 0, 1, 3, 2, 1]
    model: StubRegionDescriber = StubRegionDescriber(EMBEDDING, seconds=0.03, batch_size=5)
    models: JointModels = JointModels(StubBoxSource(), RegionStage(model, ()))
    results: list[JointDetectionResult] = frames_of(pipelined(models, queue_size=4).run(map(frame, values)))
    assert sum(model.image_counts) == len(values)
    assert max(model.image_counts) > 1
    # Only the frame of seven, which is over the limit by itself, exceeds it.
    assert [count for count in model.box_counts if count > 5] == [7]
    assert_same(results, sequential_frames(models, values))


def test_detections_are_described_per_frame_when_asked() -> None:
    model: StubRegionDescriber = StubRegionDescriber(EMBEDDING, seconds=0.01)
    models: JointModels = JointModels(StubBoxSource(), RegionStage(model, ()))
    list(pipelined(models, queue_size=4, is_region_batched=False).run(map(frame, range(8))))
    assert model.image_counts == [1] * 8


def test_error_of_describing_together_alone_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> None:
        raise AttributeError("no concatenate")

    monkeypatch.setattr("object_detection.PackedDetectionTensors.concatenate", fail)
    model: StubRegionDescriber = StubRegionDescriber(EMBEDDING, seconds=0.03)
    models: JointModels = JointModels(StubBoxSource(), RegionStage(model, ()))
    with pytest.raises(AttributeError, match="no concatenate"):
        list(pipelined(models, queue_size=8).run(map(frame, [1] * 8)))


@pytest.mark.parametrize("devices", [("mps", "cpu", "cpu"), ("cpu", "mps", "cpu"), ("cpu", "cpu", "mps")])
def test_a_model_on_mps_makes_execution_sequential(devices: tuple[str, str, str]) -> None:
    source, embedding, pose = devices
    models: JointModels = JointModels(
        StubBoxSource(device=source),
        RegionStage(StubRegionDescriber(EMBEDDING, device=embedding), ()),
        RegionStage(StubRegionDescriber(POSE, device=pose), ()),
        COCO_17,
    )
    assert isinstance(pipelined(models), SequentialExecutor)


def test_error_in_detections_described_together_follows_the_results_before_it() -> None:
    model: StubRegionDescriber = StubRegionDescriber(EMBEDDING, seconds=0.03, failing_value=5)
    models: JointModels = JointModels(StubBoxSource(), RegionStage(model, ()))
    results: list[int] = []
    with pytest.raises(RuntimeError, match="failed"):
        for result in pipelined(models, queue_size=8).run(map(frame, range(1, 9))):
            results.append(len(result.detections))
    assert results == [1, 2, 3, 4]
    assert max(model.image_counts) > 1


def test_live_stream_is_never_held_back() -> None:
    source: StubBoxSource = StubBoxSource()
    arrived: list[float] = []

    def live() -> Iterator[ImageBatch]:
        for _ in range(5):
            time.sleep(0.1)
            arrived.append(time.perf_counter())
            yield frame(1)

    latencies: list[float] = []
    for result in pipelined(joint_models(True, True, source=source), queue_size=8, max_batch_size=8).run(live()):
        latencies.append(time.perf_counter() - arrived[len(latencies)])
        assert len(result) == 1
    assert source.batch_sizes == [1] * 5
    # A frame that waited for the next one would take 100 ms.
    assert max(latencies) < 0.08


def test_fast_reader_is_held_back() -> None:
    read: list[int] = []

    def reader() -> Iterator[ImageBatch]:
        for index in count():
            read.append(index)
            yield frame(1)

    results: Generator[JointDetectionTensors] = pipelined(joint_models(True, True), queue_size=2).run(reader())
    next(results)
    time.sleep(0.2)
    waiting: int = len(read)
    time.sleep(0.1)
    assert len(read) == waiting < 20
    results.close()


@pytest.mark.parametrize("mode", ExecutionMode)
@pytest.mark.parametrize("failing", ["reader", "source", "embedding", "pose"])
def test_error_follows_the_results_before_it(mode: ExecutionMode, failing: str) -> None:
    def reader() -> Iterator[ImageBatch]:
        for value in count(1):
            if failing == "reader" and value == 5:
                raise OSError("reader failed")
            yield frame(value)

    models: JointModels = JointModels(
        StubBoxSource(failing_value=5 if failing == "source" else None),
        RegionStage(StubRegionDescriber(EMBEDDING, failing_value=5 if failing == "embedding" else None), ()),
        RegionStage(StubRegionDescriber(POSE, failing_value=5 if failing == "pose" else None), ()),
        COCO_17,
    )
    results: list[int] = []
    with pytest.raises((RuntimeError, OSError), match="failed"):
        for result in executor(models, mode).run(reader()):
            results.append(len(result.detections))
    assert results == [1, 2, 3, 4]


@pytest.mark.parametrize("consumed", [0, 1, 3])
def test_closing_early_stops_every_thread(consumed: int) -> None:
    results: Generator[JointDetectionTensors] = pipelined(joint_models(True, True, seconds=0.01)).run(
        frame(1) for _ in count()
    )
    for _ in range(consumed):
        next(results)
    results.close()


def test_dropping_the_results_stops_every_thread() -> None:
    results: Generator[JointDetectionTensors] = endless(joint_models(True, True))
    next(results)
    del results


def test_streams_share_the_models() -> None:
    models: JointModels = joint_models(True, True, seconds=0.001)
    executing: Executor = pipelined(models)
    expected: list[JointDetectionResult] = frames_of(
        executor(models, ExecutionMode.SEQUENTIAL).run(map(frame, range(10)))
    )
    outcomes: dict[int, list[JointDetectionResult]] = {}

    def consume(stream: int) -> None:
        outcomes[stream] = frames_of(executing.run(map(frame, range(10))))

    threads: list[threading.Thread] = [threading.Thread(target=consume, args=(stream,)) for stream in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    for stream in range(3):
        assert_same(outcomes[stream], expected)


def test_a_region_describer_runs_one_call_at_a_time() -> None:
    model: StubRegionDescriber = StubRegionDescriber(EMBEDDING, seconds=0.005)
    executing: Executor = pipelined(JointModels(StubBoxSource(), RegionStage(model, ())), is_region_batched=False)
    threads: list[threading.Thread] = [
        threading.Thread(target=lambda: list(executing.run(map(frame, range(5))))) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    spans: list[tuple[float, float]] = sorted(model.spans)
    assert len(spans) == 15
    assert all(earlier[1] <= later[0] for earlier, later in pairwise(spans))


@pytest.mark.parametrize("parameters", [{"queue_size": 0}, {"max_batch_size": 0}, {"max_batch_size": 3}, {"depth": 1}])
def test_invalid_parameters(parameters: dict[str, object | None]) -> None:
    with pytest.raises(ValueError):
        ExecutionSettings(mode=ExecutionMode.PIPELINED, parameters=parameters)


def test_images_wait_no_longer_than_the_models_need_them() -> None:
    kept: list[weakref.ref[SharedImages]] = []

    class RememberingBoxSource(StubBoxSource):
        @override
        def detect(self, images: SharedImages) -> JointDetectionTensors:
            kept.append(weakref.ref(images))
            return super().detect(images)

    models: JointModels = joint_models(True, True, source=RememberingBoxSource())
    results: Generator[JointDetectionTensors] = pipelined(models, queue_size=3).run(map(frame, [1] * 4))
    next(results)
    time.sleep(0.3)
    # Everything is computed and waits for the caller, who gets no images. Each thread may still hold its last frame.
    assert len(kept) == 4
    assert [reference() is None for reference in kept[:3]] == [True] * 3
    results.close()


def test_a_thread_that_cannot_start_leaves_none_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    start: Callable[[threading.Thread], None] = threading.Thread.start
    started: list[threading.Thread] = []

    def start_two(thread: threading.Thread) -> None:
        if len(started) == 2:
            raise RuntimeError("can't start new thread")
        started.append(thread)
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", start_two)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        next(endless(joint_models(True, True)))
    assert not any(thread.is_alive() for thread in started)
