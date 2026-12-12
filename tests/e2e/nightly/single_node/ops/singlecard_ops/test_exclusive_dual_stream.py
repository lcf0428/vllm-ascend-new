"""Independent DMA progress and a small bidirectional transfer benchmark."""

import statistics
import threading
import time

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.expert_offload.exclusive_pool import ExclusiveExpertPool
from vllm_ascend.expert_offload.exclusive_transfer import ExclusiveTransferQueue
from vllm_ascend.expert_offload.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.expert_offload.h2d_transfer import CopyDirection, TorchCopyH2DTransport


def make_manager(fast_path=False):
    manager = ExpertOffloadManager.__new__(ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(exclusive_host_fast_path_enabled=fast_path)
    manager.load_stream = torch_npu.npu.Stream()
    manager._exclusive_d2h_stream = torch_npu.npu.Stream()
    manager._exclusive_pool = ExclusiveExpertPool()
    manager._exclusive_pool.npu_buffer_limits = {0: 1}
    manager.h2d_transport = TorchCopyH2DTransport()
    manager._exclusive_transfers = ExclusiveTransferQueue(manager._submit_exclusive_transfer)
    return manager


@pytest.mark.parametrize("fast_path", [False, True])
def test_required_h2d_progresses_while_unrelated_d2h_is_gated(fast_path):
    torch.npu.set_device(0)
    manager = make_manager(fast_path)
    upload_host = torch.full((4096,), 37, dtype=torch.uint8, pin_memory=True)
    download_host = torch.empty_like(upload_host, pin_memory=True)
    download_device = torch.full((4096,), 91, dtype=torch.uint8, device="npu")
    upload_device = torch.empty_like(download_device)
    ready = torch_npu.npu.Event()
    torch.npu.current_stream().record_event(ready)
    manager._exclusive_d2h_stream.wait_event(ready)
    gate = torch_npu.npu.ExternalEvent()
    gate.wait(manager._exclusive_d2h_stream)
    release_stream = torch_npu.npu.Stream()
    released, lock = threading.Event(), threading.Lock()

    def release():
        with lock:
            if not released.is_set():
                torch.npu.set_device(0)
                gate.record(release_stream)
                released.set()

    # A regression must fail instead of hanging the test process forever.
    watchdog = threading.Timer(10, release)
    watchdog.start()
    try:
        queue = manager._exclusive_transfers
        download = queue.enqueue(
            CopyDirection.D2H,
            ("download-slot", "download-host"),
            lambda: download_host.copy_(download_device, non_blocking=True),
        )
        manager._exclusive_pool.track_npu_dma(0, 0, download, upload=False)
        upload = queue.enqueue(
            CopyDirection.H2D,
            ("upload-slot", "upload-host"),
            lambda: upload_device.copy_(upload_host, non_blocking=True),
        )
        manager._exclusive_pool.track_npu_dma(0, 1, upload, upload=True)
        manager._wait_exclusive_fences([upload])
        assert not released.is_set(), "Required H2D waited for unrelated D2H"
        assert not download.query()
        assert (0, 0) in manager._exclusive_pool.npu_pending_downloads
        torch.testing.assert_close(upload_device.cpu(), upload_host)
    finally:
        release()
        watchdog.cancel()
        watchdog.join()
        manager._synchronize_h2d()
    torch.testing.assert_close(download_host, torch.full_like(download_host, 91))


def benchmark_bidirectional_copy(nbytes=32 * 1024 * 1024, repeats=5, pairs=4):
    """Report timings without a hardware-dependent speedup threshold."""
    torch.npu.set_device(0)
    upload_host = torch.full((nbytes,), 37, dtype=torch.uint8, pin_memory=True)
    download_host = torch.empty_like(upload_host, pin_memory=True)
    download_device = torch.full((nbytes,), 91, dtype=torch.uint8, device="npu")
    upload_device = torch.empty_like(download_device)
    torch.npu.synchronize()
    result = {}
    for separate in (False, True):
        manager = make_manager()
        if not separate:
            manager._exclusive_d2h_stream = manager.load_stream
        queue = manager._exclusive_transfers
        samples = []
        for iteration in range(repeats + 2):
            start = time.perf_counter()
            for _ in range(pairs):
                queue.enqueue(
                    CopyDirection.D2H,
                    ("download-slot", "download-host"),
                    lambda: download_host.copy_(download_device, non_blocking=True),
                )
                queue.enqueue(
                    CopyDirection.H2D,
                    ("upload-slot", "upload-host"),
                    lambda: upload_device.copy_(upload_host, non_blocking=True),
                )
            manager._synchronize_h2d()
            if iteration >= 2:
                samples.append((time.perf_counter() - start) * 1000)
        result["dual_ms" if separate else "single_ms"] = statistics.median(samples)
    torch.testing.assert_close(upload_device.cpu(), upload_host)
    torch.testing.assert_close(download_host, torch.full_like(download_host, 91))
    return dict(nbytes=nbytes, pairs=pairs, **result)


def test_bidirectional_copy_benchmark():
    result = benchmark_bidirectional_copy()
    print("EXCLUSIVE-DUAL-STREAM-BENCHMARK", result, flush=True)
    assert result["single_ms"] > 0 and result["dual_ms"] > 0
