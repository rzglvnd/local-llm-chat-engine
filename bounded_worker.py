import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Callable, TypeVar


Result = TypeVar("Result")


class WorkerQueueFull(RuntimeError):
    """The active operation and waiting slot are both occupied."""


class BoundedWorker:
    """Run one operation at a time with one waiting caller per process."""

    def __init__(self, name: str, logger: logging.Logger) -> None:
        self._name = name
        self._logger = logger
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name.lower())
        self._lock = Lock()
        self._slots: list[asyncio.Future[None]] = []

    def _reserve_slot(self) -> asyncio.Future[None]:
        slot = asyncio.get_running_loop().create_future()
        with self._lock:
            if len(self._slots) >= 2:
                raise WorkerQueueFull(f"{self._name} queue is full")
            if not self._slots:
                slot.set_result(None)
            self._slots.append(slot)
        return slot

    @staticmethod
    def _wake_slot(slot: asyncio.Future[None]) -> None:
        if not slot.done():
            slot.set_result(None)

    def _release_slot(self, slot: asyncio.Future[None]) -> None:
        with self._lock:
            was_first = self._slots[0] is slot
            self._slots.remove(slot)
            if was_first and self._slots:
                next_slot = self._slots[0]
                next_slot.get_loop().call_soon_threadsafe(self._wake_slot, next_slot)

    async def run(self, operation: Callable[[], Result]) -> Result:
        slot = self._reserve_slot()
        try:
            # A waiting caller holds no executor backlog entry or worker thread.
            await slot
            work = self._executor.submit(operation)
        except BaseException:
            self._release_slot(slot)
            raise

        # After submission, capacity belongs to the work until it finishes.
        work.add_done_callback(lambda _: self._release_slot(slot))
        result = asyncio.wrap_future(work)
        try:
            return await asyncio.shield(result)
        except asyncio.CancelledError:
            result.add_done_callback(self._log_abandoned_error)
            raise

    def _log_abandoned_error(self, result: asyncio.Future[Result]) -> None:
        if not result.cancelled():
            error = result.exception()
            if error is not None:
                self._logger.error(
                    "%s operation failed after request cancellation", self._name, exc_info=error,
                )
