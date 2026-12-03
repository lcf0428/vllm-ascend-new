# SPDX-License-Identifier: Apache-2.0
"""Register canonical mappings once and submit H2D without Host staging."""

import contextlib
import threading
from pathlib import Path

import torch

from .native_staging import build_native_extension, load_native_staging
from .types import Source

STAT_NAMES = ("h2d_bytes", "copies", "scratch_bytes", "submit_ns", "total_ns", "dma_copies")


def build_native_pinned(directory, *, cpu_test=False):
    return build_native_extension(directory, Path(__file__).with_suffix(".cpp"), "expert_pinned", cpu_test=cpu_test)


class PinnedTransport:
    supports_remote_sources = True

    def __init__(self, store, delegate, module, device, *, cpu_test=False, delay_us=0):
        self.store, self.delegate = store, delegate
        self._lock = threading.Lock()
        self._closed = False
        self._poisoned = False
        self._destinations = {}
        self._sources = {}
        self._stream = None
        self._cpu_test = cpu_test
        self._library_cleanup = None
        self.engine = module.Transfer(device, delay_us)
        prototypes = {}
        try:
            for region in store.regions.values():
                self.engine.register_region(region.address, region.size)
            for bundle in store.directory.bundles.values():
                region = store.regions.get(bundle.owner)
                if region is None:
                    raise ValueError("memfd_pinned requires every canonical owner locally mapped")
                for field in bundle.fields:
                    if field.offset < 0 or field.nbytes <= 0 or field.offset + field.nbytes > region.size:
                        raise ValueError("Pinned source exceeds canonical mapping")
                    dtype = getattr(torch, field.dtype.removeprefix("torch."))
                    if dtype not in prototypes:
                        prototypes[dtype] = torch.empty(0, dtype=dtype)
                    sid = self.engine.add_source(
                        region.address + field.offset, field.nbytes, prototypes[dtype], field.shape, field.stride
                    )
                    self._sources[(bundle.key, field.name)] = (Source(bundle, field), sid)
        except BaseException:
            self.engine.close()
            raise

    def allocate_host_tensor(self, shape, dtype):
        return self.delegate.allocate_host_tensor(shape, dtype)

    def _destination(self, task):
        destination = task.destination
        key = (
            (
                "tensor",
                destination.data_ptr(),
                destination.dtype,
                tuple(destination.shape),
                tuple(destination.stride()),
                destination.device,
            )
            if isinstance(destination, torch.Tensor)
            else ("raw", destination.data_ptr(), destination.nbytes(), destination.device)
        )
        prior = self._destinations.get(key)
        if prior is not None:
            if prior[1] != task.nbytes:
                raise ValueError("Pinned destination descriptor changed")
            return prior[2]
        if isinstance(destination, torch.Tensor):
            did = self.engine.add_destination(destination, 0, task.nbytes)
        else:
            if destination.nbytes() != task.nbytes:
                raise ValueError("Pinned raw destination size mismatch")
            did = self.engine.add_destination(torch.empty(0), destination.data_ptr(), task.nbytes)
        self._destinations[key] = (destination, task.nbytes, did)
        return did

    def copy_batch(self, tasks):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Overlapping pinned H2D calls")
        try:
            if self._closed or self._poisoned:
                raise RuntimeError("Pinned transport is closed or poisoned")
            source_ids, destination_ids = [], []
            for task in tasks:
                if not isinstance(task.source, Source):
                    raise ValueError("Pinned H2D requires canonical Source descriptors")
                source = task.source
                expected, sid = self._sources[(source.bundle.key, source.field.name)]
                if source != expected or source.nbytes != task.nbytes:
                    raise ValueError("Pinned canonical source size/metadata mismatch")
                source_ids.append(sid)
                destination_ids.append(self._destination(task))
            if source_ids:
                stream = None if self._cpu_test else torch.npu.current_stream()
                if self._stream is not None and stream != self._stream:
                    self.engine.synchronize()
                self._stream = stream
                self.engine.run(source_ids, destination_ids)
        except BaseException:
            self._poisoned = True
            raise
        finally:
            self._lock.release()

    @property
    def last_stats(self):
        return dict(zip(STAT_NAMES, self.engine.stats()))

    @property
    def registered_bytes(self):
        return self.engine.registered_bytes()

    def synchronize(self, stream):
        with self._lock:
            if self._closed:
                return
            self.delegate.synchronize(stream)
            self.engine.synchronize()

    def close(self):
        with self._lock:
            if self._closed:
                return
            # Engine drains its load stream before unregistering any mapping.
            # An error leaves mappings alive; never unmap a pending DMA source.
            self.engine.close()
            self.delegate.close()
            self._destinations.clear()
            self._sources.clear()
            self._closed = True
            if self._library_cleanup is not None:
                _remove_library(self._library_cleanup)


def _remove_library(path):
    path.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        path.parent.rmdir()


def create_pinned_transport(store, delegate, device):
    """Every rank pins its own VAs for its NPU; coordinate rollback on failure."""
    error, library = None, None
    if store.rank == 0:
        try:
            library = str(build_native_pinned(store.job_dir / "native-pinned"))
        except Exception as exc:
            error = str(exc)
    reports = store._all_gather((error, library))
    if reports[0][0]:
        raise RuntimeError(reports[0][0])
    path = Path(reports[0][1])
    transport = None
    try:
        module = load_native_staging(path)
        transport = PinnedTransport(store, delegate, module, device.index)
    except Exception as exc:
        error = f"rank {store.rank}: {type(exc).__name__}: {exc}"
    failures = [e for e in store._all_gather(error) if e]
    if failures:
        if transport is not None:
            transport.close()
        if store.rank == 0:
            _remove_library(path)
        raise RuntimeError("memfd_pinned initialization failed: " + "; ".join(failures))
    if store.rank == 0:
        transport._library_cleanup = path
    return transport
