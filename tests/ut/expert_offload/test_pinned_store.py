# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for pinned canonical regions, asynchronous DMA and rollback."""

import ctypes
import mmap
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.expert_offload.global_store import pinned
from vllm_ascend.expert_offload.global_store.config import GlobalStoreConfig
from vllm_ascend.expert_offload.global_store.native_staging import load_native_staging
from vllm_ascend.expert_offload.global_store.shared_store import SharedRegion
from vllm_ascend.expert_offload.global_store.types import Bundle, ExpertKey, Field, Source


@pytest.fixture(scope="module")
def pinned_module(tmp_path_factory):
    directory = tmp_path_factory.mktemp("native-pinned")
    return load_native_staging(pinned.build_native_pinned(directory, cpu_test=True))


def make_transport(tmp_path, module, *, delay_us=1000):
    regions, bundles, expected = {}, {}, {}
    for owner in range(2):
        experts = []
        for eid in range(owner * 4, (owner + 1) * 4):
            fields = {
                "w13": torch.full((1025,), eid + 1, dtype=torch.uint8),
                "w2": torch.full((513,), eid + 31, dtype=torch.uint8),
                "scale": (torch.arange(12, dtype=torch.float32).reshape(3, 4) + eid).t(),
            }
            key = ExpertKey("test", "target", "layer", eid)
            experts.append((key, fields))
            expected[key] = fields
        region, published = SharedRegion.publish(tmp_path / f"owner-{owner}", owner, experts, backing="memfd_pinned")
        regions[owner] = region
        bundles.update((b.key, b) for b in published)
    store = SimpleNamespace(
        regions=regions,
        directory=SimpleNamespace(bundles=bundles),
        read_into=Mock(side_effect=AssertionError("Host staging is forbidden")),
    )
    delegate = SimpleNamespace(synchronize=lambda stream: None, close=lambda: None)
    transport = pinned.PinnedTransport(store, delegate, module, 0, cpu_test=True, delay_us=delay_us)
    tasks, outputs = [], {}
    for key, bundle in bundles.items():
        output = {}
        for field in bundle.fields:
            destination = (
                torch.empty(6, 2, dtype=torch.float64).t()
                if field.name == "scale"
                else torch.empty(field.nbytes, dtype=torch.uint8)
            )
            output[field.name] = destination
            tasks.append(
                SimpleNamespace(
                    source=Source(bundle, field),
                    nbytes=field.nbytes,
                    destination=destination if field.name == "scale" else destination.untyped_storage(),
                )
            )
        outputs[key] = output
    return transport, tasks, outputs, expected


def test_only_backing_selects_pinned_and_staging_settings_are_unused(tmp_path):
    base = {
        "expert_offload": True,
        "enable_multi_card": True,
        "host_storage": {"mode": "global_sharded", "backing": "memfd_pinned", "runtime_dir": str(tmp_path)},
    }
    assert GlobalStoreConfig.parse(base).pinned
    assert not GlobalStoreConfig.parse({}).pinned
    unused = {
        "staging_backend": "unused",
        "staging_buffer_experts": None,
        "staging_submit_experts": 0,
        "staging_pack_threads": 1000,
    }
    assert GlobalStoreConfig.parse(dict(base, transport=unused)).pinned
    for protocol in ("tcp", "rdma"):
        with pytest.raises(ValueError, match="inter_node=disabled"):
            GlobalStoreConfig.parse(dict(base, transport={"inter_node": protocol}))
    with pytest.raises(ValueError, match="global_sharded"):
        GlobalStoreConfig.parse({"host_storage": {"backing": "memfd_pinned"}})
    with pytest.raises(ValueError, match="Unknown host_storage"):
        GlobalStoreConfig.parse(dict(base, host_storage=dict(base["host_storage"], pin_memory_budget_gib=1)))


def test_memfd_pinned_uses_shared_pages_and_page_aligned_tail(tmp_path):
    key = ExpertKey("test", "target", "layer", 0)
    region, bundles = SharedRegion.publish(
        tmp_path / "unused.bin", 0, [(key, {"w13": torch.arange(65, dtype=torch.uint8)})], backing="memfd_pinned"
    )
    peer = SharedRegion(region.path, region.size)
    try:
        assert not (tmp_path / "unused.bin").exists()
        assert region.size == mmap.PAGESIZE and region.address % mmap.PAGESIZE == 0
        assert bundles[0].fields[0].nbytes == 65
        assert peer.address != region.address and peer.identity == region.identity
        region.mapping[64] = 99
        assert peer.mapping[64] == 99
    finally:
        peer.close()
        region.close()


def test_async_direct_bytes_quant_conversion_reuse_and_close(tmp_path, pinned_module):
    transport, tasks, outputs, expected = make_transport(tmp_path, pinned_module)
    regions = transport.store.regions
    try:
        assert transport.registered_bytes == sum(r.size for r in regions.values())
        for _ in range(5):
            transport.copy_batch(tasks)
            transport.synchronize(None)
            for key, fields in outputs.items():
                for name, actual in fields.items():
                    torch.testing.assert_close(actual, expected[key][name].reshape(actual.shape).to(actual.dtype))
        stats = transport.last_stats
        assert stats["h2d_bytes"] == sum(t.nbytes for t in tasks)
        assert stats["copies"] == len(tasks)
        assert stats["scratch_bytes"] == 8 * 48  # Quant-only NPU scratch; weights copy directly.
        count = len(transport._destinations)
        for task in tasks:
            if not isinstance(task.destination, torch.Tensor):
                task.destination = task.destination[:]
        transport.copy_batch(tasks)
        assert len(transport._destinations) == count
        transport.close()  # Drains deferred DMA before unregistering.
        assert transport.registered_bytes == 0
        transport.store.read_into.assert_not_called()
        transport.close()
        transport.synchronize(None)
        with pytest.raises(RuntimeError, match="closed"):
            transport.copy_batch(tasks)
    finally:
        transport.close()
        for region in regions.values():
            region.close()


def test_same_slot_order_across_batches_and_bounded_device_scratch(tmp_path, pinned_module):
    transport, tasks, _, expected = make_transport(tmp_path, pinned_module, delay_us=2000)
    raw = torch.empty(1025, dtype=torch.uint8)
    quant = torch.empty(2, 6, dtype=torch.float16)
    tasks = [
        SimpleNamespace(
            source=t.source,
            nbytes=t.nbytes,
            destination=quant if t.source.field.name == "scale" else raw.untyped_storage(),
        )
        for t in tasks
        if t.source.field.name in ("scale", "w13")
    ]
    try:
        for _ in range(12):
            transport.copy_batch(tasks)
        transport.synchronize(None)
        assert bool(torch.all(raw == 8))
        last = list(expected.values())[-1]["scale"]
        torch.testing.assert_close(quant, last.reshape(quant.shape).to(quant.dtype))
        assert transport.last_stats["scratch_bytes"] == 8 * 48
    finally:
        transport.close()
        for region in transport.store.regions.values():
            region.close()


def test_bounds_metadata_validation_and_poison(tmp_path, pinned_module):
    transport, tasks, _, _ = make_transport(tmp_path, pinned_module)
    region = transport.store.regions[0]
    try:
        with pytest.raises(RuntimeError, match="registered canonical"):
            transport.engine.add_source(region.address + region.size - 4, 8, torch.empty(0), [2], [1])
        with pytest.raises(RuntimeError, match="view exceeds"):
            transport.engine.add_source(region.address, 4, torch.empty(0), [2], [1])
        task = tasks[0]
        task.source = replace(task.source, field=replace(task.source.field, offset=task.source.field.offset + 64))
        with pytest.raises(ValueError, match="metadata mismatch"):
            transport.copy_batch(tasks)
        with pytest.raises(RuntimeError, match="poisoned"):
            transport.copy_batch([])
    finally:
        transport.close()
        for region in transport.store.regions.values():
            region.close()


def test_registration_failure_rolls_back_acquired_regions(tmp_path, pinned_module):
    regions = [SharedRegion(tmp_path / str(i), mmap.PAGESIZE, create=True, backing="memfd_pinned") for i in range(2)]
    engine = pinned_module.Transfer(0, 0)

    class FailingRegistration:
        def __init__(self):
            self.calls = 0

        def register_region(self, pointer, size):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("injected registration failure")
            engine.register_region(pointer, size)

        def close(self):
            engine.close()

    module = SimpleNamespace(Transfer=lambda *args: FailingRegistration())
    store = SimpleNamespace(regions=dict(enumerate(regions)))
    try:
        with pytest.raises(RuntimeError, match="injected registration"):
            pinned.PinnedTransport(store, None, module, 0, cpu_test=True)
        assert engine.registered_bytes() == 0
    finally:
        engine.close()
        for region in regions:
            region.close()


def test_peer_startup_failure_closes_successful_rank(tmp_path, pinned_module, monkeypatch):
    transport, _, _, _ = make_transport(tmp_path, pinned_module)
    store = transport.store
    transport.close()
    library = tmp_path / "native-pinned" / "test.so"
    library.parent.mkdir()
    library.touch()
    store.rank, store.job_dir = 0, tmp_path
    store._all_gather = (
        lambda value: [(None, str(library)), (None, None)]
        if isinstance(value, tuple)
        else [None, "rank 1: injected registration failure"]
    )
    engine = pinned_module.Transfer(0, 0)
    module = SimpleNamespace(Transfer=lambda *args: engine)
    monkeypatch.setattr(pinned, "build_native_pinned", lambda *args: library)
    monkeypatch.setattr(pinned, "load_native_staging", lambda *args: module)
    try:
        with pytest.raises(RuntimeError, match="rank 1: injected"):
            pinned.create_pinned_transport(store, transport.delegate, SimpleNamespace(index=0))
        assert engine.registered_bytes() == 0 and not library.exists()
    finally:
        engine.close()
        for region in store.regions.values():
            region.close()


@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("crosses", [False, True])
def test_dma_requests_respect_registration_boundaries(pinned_module, logical, crosses):
    boundary = 1 << 30
    # CPU registration is simulated; the large mapping is only virtual. The
    # test touches a few pages and never materializes a GiB-sized test tensor.
    mapping = mmap.mmap(-1, boundary + mmap.PAGESIZE)
    region = SimpleNamespace(
        mapping=mapping, size=len(mapping), address=ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    )
    expected = (
        torch.arange(32, dtype=torch.float32).reshape(8, 4).t() if logical else torch.arange(128, dtype=torch.uint8)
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
    delegate = SimpleNamespace(close=lambda: None, synchronize=lambda stream: None)
    transport = pinned.PinnedTransport(store, delegate, pinned_module, 0, cpu_test=True)
    output = torch.empty(2, 16, dtype=torch.float16) if logical else torch.empty_like(expected)
    task = SimpleNamespace(
        source=Source(bundle, field), nbytes=size, destination=output if logical else output.untyped_storage()
    )
    try:
        transport.copy_batch([task])
        transport.synchronize(None)
        torch.testing.assert_close(output, expected.reshape(output.shape).to(output.dtype))
        assert transport.last_stats["copies"] == 1
        assert transport.last_stats["dma_copies"] == (2 if crosses else 1)
        assert transport.last_stats["h2d_bytes"] == size
    finally:
        transport.close()
        mapping.close()
