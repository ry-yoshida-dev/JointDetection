from collections import deque
from collections.abc import Callable, Sequence
from threading import Condition


class Channel[T]:
    """
    Bounded queue from one thread to another that also carries how the stream ends.

    The sender ends it with ``finish``, optionally with the error that stopped it, which the receiver gets after the
    items sent before. The receiver ends it with ``cancel``, which wakes and stops the sender. ``queue.Queue``
    carries no error and cannot take several waiting items at once.

    Parameters
    ----------
    capacity : int
        Most items waiting.
    """

    def __init__(self, capacity: int) -> None:
        self._capacity: int = capacity
        self._items: deque[T] = deque()
        self._changed: Condition = Condition()
        self._is_finished: bool = False
        self._is_cancelled: bool = False
        self._error: BaseException | None = None

    def put(self, item: T) -> bool:
        """
        Send an item, waiting for room.

        Parameters
        ----------
        item : T
            Item to send.

        Returns
        -------
        bool
            False when the receiver has cancelled, so that the sender should stop.
        """
        with self._changed:
            self._changed.wait_for(lambda: self._is_cancelled or len(self._items) < self._capacity)
            if self._is_cancelled:
                return False
            self._items.append(item)
            self._changed.notify_all()
            return True

    def take(
        self,
        limit: int = 1,
        size: Callable[[T], int] | None = None,
        is_allowed: Callable[[Sequence[T]], bool] | None = None,
    ) -> list[T]:
        """
        Receive the items that wait, waiting only when there is none.

        Parameters
        ----------
        limit : int
            Most items to take, or their largest total size.
        size : Callable[[T], int] | None
            Size of an item; None counts each as one.
        is_allowed : Callable[[Sequence[T]], bool] | None
            Whether several items may be taken together, as a condition besides ``limit``; None allows all.

        Returns
        -------
        list[T]
            The first items in order that keep to ``limit`` and are allowed together, the very first in any case, or
            none when the stream has ended.

        Raises
        ------
        BaseException
            The error the sender finished with, once every item before it is taken.
        """
        with self._changed:
            self._changed.wait_for(lambda: self._items or self._is_finished or self._is_cancelled)
            if not self._items and self._error is not None:
                raise self._error
            taken: list[T] = []
            total: int = 0
            while self._items:
                total += 1 if size is None else size(self._items[0])
                if taken and (total > limit or (is_allowed is not None and not is_allowed([*taken, self._items[0]]))):
                    break
                taken.append(self._items.popleft())
            self._changed.notify_all()
            return taken

    def finish(self, error: BaseException | None = None) -> None:
        """
        End the stream after the items sent so far.

        Parameters
        ----------
        error : BaseException | None
            Error to raise in the receiver; None for a normal end.
        """
        with self._changed:
            if not self._is_finished and not self._is_cancelled:
                self._is_finished = True
                self._error = error
            self._changed.notify_all()

    def cancel(self) -> None:
        """Drop every waiting item and end the stream for both sides."""
        with self._changed:
            self._is_cancelled = True
            self._error = None
            self._items.clear()
            self._changed.notify_all()
