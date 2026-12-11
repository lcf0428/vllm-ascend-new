"""Instance-owned Host work queue for exclusive expert storage.

Only the stream-ordered producer callback snapshots and submits predictions.
All planning/DMA submission runs on the worker. Reactive callbacks join their
layer BEFORE taking the pool lock; DMA completion remains resource-fenced.
This module deliberately has no accelerator dependency.
"""

import threading
from collections import deque
from collections.abc import Callable


class ExclusiveHostWorker:
    """One FIFO consumer with per-layer publication barriers and fail-closed errors."""

    def __init__(self, initialize: Callable[[], None], on_error: Callable[[BaseException], None]):
        self._condition = threading.Condition()
        self._queue = deque()
        self._pending = {}
        self._error = None
        self._closing = False
        self._closed = False
        self._started = threading.Event()
        self._initialize = initialize
        self._on_error = on_error
        self._thread = threading.Thread(target=self._run, name="exclusive_host", daemon=True)
        self._thread.start()
        self._started.wait()
        try:
            self._raise_if_failed()
        except BaseException:
            self._thread.join()
            raise

    def _raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError("Exclusive Host worker failed") from self._error

    def submit(self, layer_idx: int, operation: Callable[[], None]):
        with self._condition:
            self._raise_if_failed()
            if self._closing:
                raise RuntimeError("Exclusive Host worker is closing")
            self._pending[layer_idx] = self._pending.get(layer_idx, 0) + 1
            self._queue.append((layer_idx, operation))
            self._condition.notify_all()

    def wait_layer(self, layer_idx: int):
        """Publish this layer's queued state before reactive planning touches it."""
        if threading.current_thread() is self._thread:
            raise RuntimeError("Exclusive Host worker cannot join itself")
        with self._condition:
            self._condition.wait_for(lambda: self._error is not None or not self._pending.get(layer_idx))
            self._raise_if_failed()

    def drain(self):
        if threading.current_thread() is self._thread:
            raise RuntimeError("Exclusive Host worker cannot drain itself")
        with self._condition:
            self._condition.wait_for(lambda: self._error is not None or not self._pending)
            self._raise_if_failed()

    def close(self):
        """Stop accepting producers, finish accepted work, then join the consumer."""
        if threading.current_thread() is self._thread:
            raise RuntimeError("Exclusive Host worker cannot close itself")
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._thread.join()
        self._raise_if_failed()

    def _run(self):
        try:
            self._initialize()
            self._started.set()
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._queue or self._closing)
                    if not self._queue:
                        return
                    layer_idx, operation = self._queue.popleft()
                operation()
                with self._condition:
                    self._pending[layer_idx] -= 1
                    if not self._pending[layer_idx]:
                        del self._pending[layer_idx]
                    self._condition.notify_all()
        except BaseException as error:
            try:
                self._on_error(error)
            finally:
                with self._condition:
                    self._error = error
                    self._queue.clear()
                    self._pending.clear()
                    self._closing = True
                    self._condition.notify_all()
        finally:
            self._started.set()
            with self._condition:
                self._closed = True
                self._condition.notify_all()
