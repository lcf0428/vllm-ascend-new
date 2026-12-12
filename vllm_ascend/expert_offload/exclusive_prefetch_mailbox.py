# SPDX-License-Identifier: Apache-2.0
"""Callback-free, latest-wins predictions for exclusive Host expert storage.

Only metadata is duplicated. The producer never waits for CPU consumption.
The native reader requires coherent x86_64 pinned memory; odd/even sequence
publications bracket all payload DMA on the SAME producer stream.
"""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

MAX_GRAPH_SITES_PER_LAYER = 64
CACHE_LINE_INT64 = 8


class NativeMailboxScanner:
    """One private native context; next() releases the GIL through ctypes.CDLL."""

    def __init__(self, capacity: int):
        if platform.machine().lower() not in ("x86_64", "amd64"):
            raise RuntimeError("exclusive_prefetch_mailbox_enabled requires coherent x86_64 Host memory")
        if capacity < 1:
            raise ValueError("Mailbox capacity must be positive")
        compiler = shutil.which("c++")
        if compiler is None:
            raise RuntimeError("exclusive_prefetch_mailbox_enabled requires a C++17 compiler (c++)")
        self._directory = tempfile.TemporaryDirectory(prefix="vllm-exclusive-mailbox-")
        try:
            library = Path(self._directory.name) / "poll.so"
            source = Path(__file__).with_name("exclusive_prefetch_poll.cpp")
            subprocess.run(
                [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-pthread", str(source), "-o", str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            self._library = ctypes.CDLL(str(library))
            self._create = self._library.exclusive_poll_create
            self._create.argtypes, self._create.restype = [ctypes.c_uint32], ctypes.c_void_p
            self._register = self._library.exclusive_poll_register
            self._register.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_uint32]
            self._register.restype = ctypes.c_int
            self._next = self._library.exclusive_poll_next
            self._next.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self._next.restype = ctypes.c_int
            self._discard = self._library.exclusive_poll_discard
            self._discard.argtypes, self._discard.restype = [ctypes.c_void_p], None
            self._stop = self._library.exclusive_poll_stop
            self._stop.argtypes, self._stop.restype = [ctypes.c_void_p], None
            self._destroy = self._library.exclusive_poll_destroy
            self._destroy.argtypes, self._destroy.restype = [ctypes.c_void_p], ctypes.c_int
            self._handle = self._create(capacity)
            if not self._handle:
                raise MemoryError("Cannot allocate private exclusive mailbox scanner")
        except BaseException:
            self._directory.cleanup()
            raise

    def register(self, sequence: int, epoch: int, ids: int, weights: int, elements: int) -> int:
        index = self._register(self._handle, sequence, epoch, ids, weights, elements)
        if index < 0:
            raise RuntimeError("Invalid mailbox registration or capture-site capacity exhausted")
        return index

    def next(self, output):
        index, epoch, sequence = ctypes.c_uint32(), ctypes.c_uint64(), ctypes.c_uint64()
        status = self._next(
            self._handle,
            output,
            ctypes.sizeof(output),
            ctypes.byref(index),
            ctypes.byref(epoch),
            ctypes.byref(sequence),
        )
        if status == -1:
            return None
        if status:
            raise RuntimeError(f"Exclusive mailbox snapshot failed: {status}")
        return index.value, epoch.value, sequence.value

    def discard(self):
        self._discard(self._handle)

    def stop(self):
        if self._handle:
            self._stop(self._handle)

    def close(self):
        if self._handle:
            self.stop()
            if self._destroy(self._handle):
                raise RuntimeError("Cannot free an active exclusive mailbox reader")
            self._handle = None
            self._directory.cleanup()


class ExclusivePrefetchMailbox:
    """Graph sites share per-layer device demand epochs across graph sizes.

    demand_started/can_prefetch/can_maintain are called under the expert pool
    lock. A speculative submission publishes ALL ownership/fences before
    releasing that lock; reactive routing never joins speculative CPU jobs.
    """

    def __init__(
        self,
        *,
        device,
        layers: int,
        rows: int,
        width: int,
        on_prediction,
        on_error,
        sites_per_layer: int = MAX_GRAPH_SITES_PER_LAYER,
    ):
        import torch

        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize exclusive mailboxes before graph capture")
        self._torch = torch
        self._on_prediction, self._on_error = on_prediction, on_error
        self._lifecycle = threading.Condition()
        self._dispatch_generation = 0
        self._paused = False
        self._closed = False
        self._error = None
        self._channels = []
        self._eager_channels = {}
        self._closed_epochs = [0] * layers
        self._latest_epochs = [0] * layers
        self.stats = dict(received=0, paused=0, late=0, busy=0, committed=0, maintenance_skipped=0)
        capacity = max(1, sites_per_layer * layers)
        self._scanner = NativeMailboxScanner(capacity)
        try:
            self._demand_device = torch.zeros((layers, 1), dtype=torch.int64, device=device)
            self._demand_host = torch.zeros((layers, 1), dtype=torch.int64, pin_memory=True)
            self._versions_device = torch.zeros((capacity, 1), dtype=torch.int64, device=device)
            self._epochs_device = torch.zeros_like(self._versions_device)
            self._versions_host = torch.zeros((capacity, CACHE_LINE_INT64), dtype=torch.int64, pin_memory=True)
            self._epochs_host = torch.zeros_like(self._versions_host, pin_memory=True)
            self._ids_host = torch.empty((capacity, rows, width), dtype=torch.int32, pin_memory=True)
            self._weights_host = torch.empty((capacity, rows, width), dtype=torch.float32, pin_memory=True)
            self._demand_d = list(self._demand_device.unbind())
            self._demand_h = list(self._demand_host.unbind())
            self._version_d = list(self._versions_device.unbind())
            self._epoch_d = list(self._epochs_device.unbind())
            self._version_h = [row[:1] for row in self._versions_host.unbind()]
            self._epoch_h = [row[:1] for row in self._epochs_host.unbind()]
            self._capacity, self._rows, self._width = capacity, rows, width
            self._output = ctypes.create_string_buffer(rows * width * 8)
            # Initialization only. No runtime callback/device barrier is added.
            torch.npu.current_stream(device).synchronize()
            self._thread = threading.Thread(target=self._run, name="exclusive_mailbox", daemon=True)
            self._thread.start()
        except BaseException:
            self._scanner.close()
            raise

    def raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError("Exclusive mailbox reader failed") from self._error
        if self._closed:
            raise RuntimeError("Exclusive mailbox reader is closed")

    def stage_demand(self, layer: int, *, capturing: bool):
        self.raise_if_failed()
        counter = self._demand_d[layer]
        counter.add_(1)
        epoch = self._demand_h[layer]
        epoch.copy_(counter, non_blocking=capturing)
        return epoch

    def demand_started(self, layer: int, epoch: int):
        self.raise_if_failed()
        if epoch <= self._closed_epochs[layer]:
            raise RuntimeError("Exclusive demand epoch did not advance; concurrent replay is unsupported")
        self._closed_epochs[layer] = epoch

    def can_prefetch(self, layer: int, epoch: int) -> bool:
        self.raise_if_failed()
        if epoch != self._closed_epochs[layer] + 1:
            self.stats["late"] += 1
            return False
        return True

    def _accept_prediction_epoch(self, layer: int, epoch: int) -> bool:
        # Sites belonging to older graph sizes may be scanned after a newer
        # site. Never replace a queued new prediction with that older snapshot.
        if epoch < self._latest_epochs[layer]:
            self.stats["superseded"] = self.stats.get("superseded", 0) + 1
            return False
        self._latest_epochs[layer] = epoch
        return True

    def can_maintain(self, layer: int, epoch: int) -> bool:
        self.raise_if_failed()
        if epoch != self._closed_epochs[layer]:
            self.stats["maintenance_skipped"] += 1
            return False
        return True

    def publish(self, layer: int, ids, weights, *, capturing: bool):
        self.raise_if_failed()
        rows, width = ids.shape
        if not 0 < rows <= self._rows or width != self._width:
            raise ValueError("Prediction shape exceeds its preallocated mailbox")
        key = (layer, rows, width)
        index = None if capturing else self._eager_channels.get(key)
        if index is None:
            index = len(self._channels)
            if index >= self._capacity:
                raise RuntimeError("Exclusive mailbox capture-site capacity exhausted")
            ids_h = self._ids_host[index, :rows]
            weights_h = self._weights_host[index, :rows]
            self._channels.append((layer, rows, width, ids_h, weights_h))
            registered = self._scanner.register(
                self._version_h[index].data_ptr(),
                self._epoch_h[index].data_ptr(),
                ids_h.data_ptr(),
                weights_h.data_ptr(),
                rows * width,
            )
            if registered != index:
                raise RuntimeError("Exclusive mailbox registration order changed")
            if not capturing:
                self._eager_channels[key] = index
        ids_h, weights_h = self._channels[index][3:]
        version = self._version_d[index]
        epoch = self._epoch_d[index]
        # All ops/copies belong to the current capture stream. No stream fork,
        # HostFunc, completion event wait, CPU acknowledgement or pool lock.
        version.add_(1)
        self._version_h[index].copy_(version, non_blocking=True)  # odd: writer owns payload
        epoch.copy_(self._demand_d[layer])
        epoch.add_(1)
        self._epoch_h[index].copy_(epoch, non_blocking=True)
        ids_h.copy_(ids.to(self._torch.int32), non_blocking=True)
        weights_h.copy_(weights.to(self._torch.float32), non_blocking=True)
        version.add_(1)
        self._version_h[index].copy_(version, non_blocking=True)  # even: snapshot may be read

    def _run(self):
        try:
            while True:
                with self._lifecycle:
                    self._lifecycle.wait_for(lambda: not self._paused or self._closed)
                    if self._closed:
                        return
                    dispatch_generation = self._dispatch_generation
                ready = self._scanner.next(self._output)
                if ready is None:
                    return
                index, epoch, _sequence = ready
                layer, rows, width, *_ = self._channels[index]
                elements = rows * width
                # Own the bounded native snapshot before next() reuses output.
                payload = bytearray(self._output.raw[: elements * 8])
                ids = self._torch.frombuffer(payload, dtype=self._torch.int32, count=elements).view(rows, width)
                weights = self._torch.frombuffer(
                    payload,
                    dtype=self._torch.float32,
                    count=elements,
                    offset=elements * 4,
                ).view(rows, width)
                with self._lifecycle:
                    if self._paused or self._closed or dispatch_generation != self._dispatch_generation:
                        self.stats["paused"] += 1
                        continue
                    if self._accept_prediction_epoch(layer, epoch):
                        self.stats["received"] += 1
                        self._on_prediction(layer, epoch, ids, weights)
        except BaseException as error:
            self._error = error
            self._on_error(error)

    def pause(self):
        # Caller must first retire device producers. Invalidate native results
        # already returned but not dispatched, and discard unread publications.
        with self._lifecycle:
            self._paused = True
            self._dispatch_generation += 1
            self._scanner.discard()

    def resume(self):
        with self._lifecycle:
            if not self._closed:
                self._paused = False
                self._lifecycle.notify_all()

    def close(self):
        with self._lifecycle:
            if self._closed:
                return
            self._paused = self._closed = True
            self._lifecycle.notify_all()
            self._scanner.stop()
        self._thread.join()
        self._scanner.close()
