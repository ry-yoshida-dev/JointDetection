import threading

import pytest

from joint_detection.execution.pipelined.channel import Channel


def test_take_gives_only_what_waits() -> None:
    channel: Channel[int] = Channel(4)
    for item in range(3):
        assert channel.put(item)
    assert channel.take(2) == [0, 1]
    assert channel.take(5) == [2]


def test_take_keeps_to_a_total_size() -> None:
    channel: Channel[int] = Channel(6)
    for item in (9, 2, 0, 3, 1):
        assert channel.put(item)
    assert channel.take(5, lambda item: item) == [9]
    assert channel.take(5, lambda item: item) == [2, 0, 3]
    assert channel.take(5, lambda item: item) == [1]


def test_take_keeps_to_what_is_allowed_together() -> None:
    channel: Channel[int] = Channel(6)
    for item in (9, 2, 3, 1):
        assert channel.put(item)
    assert channel.take(6, is_allowed=lambda items: sum(items) <= 5) == [9]
    assert channel.take(6, is_allowed=lambda items: sum(items) <= 5) == [2, 3]
    assert channel.take(6, is_allowed=lambda items: sum(items) <= 5) == [1]


def test_error_arrives_after_the_items_before_it() -> None:
    channel: Channel[int] = Channel(4)
    channel.put(1)
    channel.finish(OSError("camera"))
    assert channel.take() == [1]
    with pytest.raises(OSError, match="camera"):
        channel.take()


def test_finish_ends_the_stream() -> None:
    channel: Channel[int] = Channel(1)
    channel.finish()
    assert channel.take() == []


def test_cancel_wakes_a_blocked_sender_and_receiver() -> None:
    full: Channel[int] = Channel(1)
    full.put(0)
    empty: Channel[int] = Channel(1)
    sent: list[bool] = []
    taken: list[list[int]] = []
    threads: list[threading.Thread] = [
        threading.Thread(target=lambda: sent.append(full.put(1))),
        threading.Thread(target=lambda: taken.append(empty.take())),
    ]
    for thread in threads:
        thread.start()
    full.cancel()
    empty.cancel()
    for thread in threads:
        thread.join(timeout=5)
    assert sent == [False]
    assert taken == [[]]
