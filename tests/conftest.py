import threading
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def no_thread_left() -> Iterator[None]:
    """Every test must leave no pipeline thread behind."""
    yield
    assert [thread.name for thread in threading.enumerate() if thread.name.startswith("joint-detection")] == []
