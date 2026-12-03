# SPDX-License-Identifier: Apache-2.0
"""Small two-NPU acceptance: peer mappings, physical NZ and strided quant.

Run with two explicitly selected, idle devices and --noconftest. No model
checkpoint, service, global environment change or device reset is needed.
"""

import ctypes
import gc
import multiprocessing
import time
import traceback
from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.expert_offload.global_store.config import GlobalStoreConfig
from vllm_ascend.expert_offload.global_store.native_staging import load_native_staging
from vllm_ascend.expert_offload.global_store.pinned import PinnedTransport, build_native_pinned, create_pinned_transport
from vllm_ascend.expert_offload.global_store.shared_store import SharedRegion
from vllm_ascend.expert_offload.global_store.staging import StagingTransport, staging_buffer_sizes
from vllm_ascend.expert_offload.global_store.store import GlobalExpertStore
from vllm_ascend.expert_offload.global_store.types import Bundle, ExpertKey, Field, Source
from vllm_ascend.expert_offload.h2d_transfer import H2DCopyTask, TorchCopyH2DTransport


def raw_host_bytes(tensor):
    raw = torch.empty(tensor.untyped_storage().nbytes(), dtype=torch.uint8, pin_memory=True)
    raw.untyped_storage().copy_(tensor.untyped_storage()[:])
    torch.npu.synchronize()
    return raw


@pytest.fixture(scope="module")
def boundary_module(tmp_path_factory):
    return load_native_staging(build_native_pinned(tmp_path_factory.mktemp("pinned-boundary-build")))


@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("crosses", [False, True])
def test_real_h2d_at_registration_boundary(tmp_path, boundary_module, logical, crosses):
    torch.npu.set_device(0)
    boundary = 1 << 30
    region = SharedRegion(tmp_path / "unused.bin", boundary + (8 << 20), create=True, backing="memfd_pinned")
    expected = (
        torch.arange(32, dtype=torch.float32).reshape(8, 4).t()
        if logical
        else torch.full((8 << 20,), 17, dtype=torch.uint8)
    )
    size = expected.untyped_storage().nbytes()
    offset = boundary - size // 2 if crosses else boundary - size
    ctypes.memmove(region.address + offset, expected.untyped_storage().data_ptr(), size)
    field = Field(
        "scale" if logical else "w13",
        offset,
        size,
        tuple(expected.shape),
        tuple(expected.stride()),
        str(expected.dtype),
    )
    key = ExpertKey("test", "target", "layer", 0)
    bundle = Bundle(key, 0, (field,))
    store = SimpleNamespace(regions={0: region}, directory=SimpleNamespace(bundles={key: bundle}))
    transport = PinnedTransport(store, TorchCopyH2DTransport(), boundary_module, 0)
    output = (
        torch.empty(2, 16, device="npu", dtype=torch.float16)
        if logical
        else torch.empty(size, device="npu", dtype=torch.uint8)
    )
    task = H2DCopyTask(Source(bundle, field), output if logical else output.untyped_storage()[:], size)
    stream = torch.npu.Stream()
    try:
        with torch.npu.stream(stream):
            transport.copy_batch([task])
            transport.synchronize(stream)
        torch.testing.assert_close(output.cpu(), expected.reshape(output.shape).to(output.dtype), rtol=0, atol=0)
        assert transport.last_stats["dma_copies"] == (2 if crosses else 1)
    finally:
        transport.close()
        region.close()


def worker(rank, pipe, root):
    try:
        torch.npu.set_device(rank)

        def gather(value):
            pipe.send(("gather", value))
            return pipe.recv()

        model = torch_npu.npu_format_cast(
            (torch.arange(2048, device="npu", dtype=torch.float32).reshape(32, 64) + rank * 3).bfloat16(), 29
        )
        physical = raw_host_bytes(model)
        experts = [
            (
                ExpertKey("test", "target", "layer", rank),
                {
                    "w13": physical.clone(),
                    "w2": physical.clone(),
                    "scale": (torch.arange(12, dtype=torch.float32).reshape(3, 4) + rank).t(),
                    "bias": torch.arange(12, dtype=torch.int64) + rank,
                },
            )
        ]
        config = GlobalStoreConfig.parse(
            {
                "expert_offload": True,
                "enable_multi_card": True,
                "host_storage": {"mode": "global_sharded", "backing": "memfd_pinned", "runtime_dir": root},
            }
        )
        store = GlobalExpertStore(config, rank, 2, gather, "test", ["layer"], experts, None)
        direct = create_pinned_transport(store, TorchCopyH2DTransport(), torch.device("npu", rank))
        assert direct.registered_bytes == sum(r.size for r in store.regions.values())
        banks = staging_buffer_sizes(experts, 2)
        baseline = StagingTransport(
            store, torch.empty(sum(banks), dtype=torch.uint8, pin_memory=True), TorchCopyH2DTransport(), banks
        )
        results, timings = [], {}
        stream = torch.npu.Stream()
        for name, transport in (("staging", baseline), ("memfd_pinned", direct)):
            if name == "memfd_pinned":
                store.read_into = lambda *args: pytest.fail("direct H2D used Host staging")
            tasks, outputs = [], []
            for bundle in store.directory.bundles.values():
                fields = {
                    "w13": torch_npu.npu_format_cast(
                        torch.zeros_like(model, memory_format=torch.contiguous_format), 29
                    ),
                    "w2": torch_npu.npu_format_cast(torch.zeros_like(model, memory_format=torch.contiguous_format), 29),
                    "scale": torch.empty(6, 2, device="npu", dtype=torch.float16).t(),
                    "bias": torch.empty(3, 4, device="npu", dtype=torch.int64).t(),
                }
                outputs.append((bundle.owner, fields))
                for field in bundle.fields:
                    destination = fields[field.name]
                    tasks.append(
                        H2DCopyTask(
                            Source(bundle, field),
                            destination if field.name in ("scale", "bias") else destination.untyped_storage()[:],
                            field.nbytes,
                        )
                    )
            torch.npu.synchronize()
            with torch.npu.stream(stream):
                start = time.perf_counter()
                for _ in range(8):
                    transport.copy_batch(tasks)
                    transport.synchronize(stream)
                timings[name] = (time.perf_counter() - start) / 8
            results.append(outputs)
            if name == "memfd_pinned":
                assert direct.last_stats["h2d_bytes"] == sum(t.nbytes for t in tasks)
                assert direct.last_stats["scratch_bytes"] == 2 * (48 + 96)
                # Different submit stream and close with outstanding DMA.
                other = torch.npu.Stream()
                with torch.npu.stream(other):
                    direct.copy_batch(tasks)
                    direct.copy_batch(tasks)
                direct.close()
                assert direct.registered_bytes == 0
        for staging_fields, pinned_fields in zip(*results):
            owner, fields = pinned_fields
            assert owner == staging_fields[0]
            for name, actual in fields.items():
                torch.testing.assert_close(actual.cpu(), staging_fields[1][name].cpu(), rtol=0, atol=0)
                if name in ("w13", "w2"):
                    assert torch_npu.get_npu_format(actual) == 29
                    torch.testing.assert_close(
                        raw_host_bytes(actual), raw_host_bytes(staging_fields[1][name]), rtol=0, atol=0
                    )
            expected = (torch.arange(2048, dtype=torch.float32).reshape(32, 64) + owner * 3).bfloat16()
            torch.testing.assert_close(fields["w13"].cpu(), expected, rtol=0, atol=0)
            scale = (torch.arange(12, dtype=torch.float32).reshape(3, 4) + owner).t().reshape(2, 6).half()
            torch.testing.assert_close(fields["scale"].cpu(), scale, rtol=0, atol=0)
        baseline.close()
        gc.collect()
        store.close()
        pipe.send(("done", timings))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))


def test_two_npu_shared_canonical_nz_and_quant(tmp_path):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two explicitly selected NPUs")
    context = multiprocessing.get_context("spawn")
    parents, workers = [], []
    for rank in range(2):
        parent, child = context.Pipe()
        process = context.Process(target=worker, args=(rank, child, str(tmp_path)))
        process.start()
        parents.append(parent)
        workers.append(process)
        child.close()
    try:
        while True:
            reports = []
            for pipe in parents:
                assert pipe.poll(120), "NPU worker timed out"
                reports.append(pipe.recv())
            errors = [value for kind, value in reports if kind == "error"]
            assert not errors, "\n".join(errors)
            if all(kind == "done" for kind, _ in reports):
                print("two-rank average transfer+sync seconds:", [value for _, value in reports])
                break
            assert all(kind == "gather" for kind, _ in reports)
            for pipe in parents:
                pipe.send([value for _, value in reports])
        for process in workers:
            process.join(30)
            assert process.exitcode == 0
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
                process.join(10)
        for pipe in parents:
            pipe.close()
