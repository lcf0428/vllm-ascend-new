"""Startup scale repacking and byte-exact transfers through real adapters."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.expert_offload.exclusive_pool import ExclusiveExpertPool
from vllm_ascend.expert_offload.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.expert_offload.h2d_transfer import TorchCopyH2DTransport
from vllm_ascend.expert_offload.quant_layout import dense_quant_storage, quant_copy_views


QUANT_NAMES = ("w13_weight_scale", "w2_weight_offset", "w2_scale_bias")


def make_manager(monkeypatch, prepack, fast_path=False, ratio=0.0):
    """Use CPU tensors and suppress accelerator initialization for unit tests."""
    monkeypatch.setattr(torch_npu.npu, "synchronize", lambda: None)
    monkeypatch.setattr(torch_npu.npu, "Stream", lambda **kwargs: SimpleNamespace(npu_stream=1))
    total, slots = 6, 2
    manager = ExpertOffloadManager.__new__(ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(
        shard_per_rank=False, exclusive_quant_layout_prepack_enabled=prepack,
        exclusive_host_fast_path_enabled=fast_path, exclusive_host_prefetch_enabled=True,
        exclusive_host_cache_experts_per_layer=2, exclusive_host_prefetch_d2h=False,
        exclusive_npu_buffer_ratio=ratio,
    )
    manager.load_stream = SimpleNamespace(device="cpu", npu_stream=0)
    manager.num_total_experts = total
    manager.offload_threshold = 32
    manager.w13_expert_size_bytes = manager.w2_expert_size_bytes = 8
    manager._allocate_expert_host_tensor = lambda shape, dtype: torch.empty(shape, dtype=dtype)
    references = {
        "w13_weight_scale": torch.arange(total * 6 * 8, dtype=torch.int64).to(torch.uint8)
        .reshape(total, 6, 4, 2).transpose(1, 2),
        "w2_weight_offset": torch.arange(total * 3 * 4, dtype=torch.int64).reshape(total, 3, 4).transpose(1, 2),
        "w2_scale_bias": torch.arange(total * 3 * 4, dtype=torch.float32).reshape(total, 3, 4).transpose(1, 2),
    }
    layer = SimpleNamespace(
        w13_weight=torch.stack([torch.full((8,), i, dtype=torch.uint8) for i in range(slots)]),
        w2_weight=torch.stack([torch.full((8,), i + 9, dtype=torch.uint8) for i in range(slots)]),
        log2phy=torch.tensor(list(range(slots)) + [-1] * (total - slots)),
        **{name: tensor[:slots].clone() for name, tensor in references.items()},
    )
    manager.moe_layers = [layer]
    for name, bias in (("w13", 0), ("w2", 9)):
        setattr(manager, name + "_weights_cpu", [[None] * slots + [
            torch.full((8,), eid + bias, dtype=torch.uint8) for eid in range(slots, total)
        ]])
    for dictionary, name in zip(
        ("scale_cpu_buffers", "offset_cpu_buffers", "scale_bias_cpu_buffers"), QUANT_NAMES
    ):
        setattr(manager, dictionary, {name: [[None] * slots + [
            references[name][eid].contiguous().flatten() for eid in range(slots, total)
        ]]})
    return manager, layer, references


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int64, torch.float32])
def test_dense_copy_respects_element_size_and_nonzero_slot_offsets(dtype):
    source = torch.arange(4 * 3 * 5, dtype=torch.int64).to(dtype).reshape(4, 3, 5).transpose(1, 2)
    destination = torch.zeros(4, 3, 5, dtype=dtype).transpose(1, 2)
    src, dst = quant_copy_views(source[1], destination[2])
    assert isinstance(src, torch.UntypedStorage)
    assert src.nbytes() == source[1].numel() * source.element_size()
    dst.copy_(src)
    torch.testing.assert_close(destination[2], source[1])
    assert torch.count_nonzero(destination[0]) == 0
    assert torch.count_nonzero(destination[1]) == 0
    assert torch.count_nonzero(destination[3]) == 0


def test_unsupported_layouts_retain_typed_copy():
    square = torch.arange(9).reshape(3, 3)
    holes = torch.arange(24).reshape(3, 8)[:, ::2]
    overlap = torch.ones(1, 3).expand(4, 3)
    empty = torch.empty(0, 3)
    for source, destination in (
        (square, square.t()), (square, square.float()),
        (holes, holes.clone().as_strided(holes.shape, (4, 1))),
        (overlap, overlap), (empty, empty), (square.to_sparse(), square.to_sparse()),
    ):
        src, dst = quant_copy_views(source, destination)
        assert src is source and dst is destination
    assert dense_quant_storage(holes) is None
    assert dense_quant_storage(overlap) is None
    assert dense_quant_storage(empty) is None


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_prepack_config_rejects_non_booleans(value):
    with pytest.raises(TypeError, match="exclusive_quant_layout_prepack_enabled.*boolean"):
        ExpertOffloadConfig({"exclusive_quant_layout_prepack_enabled": value})


def test_prepack_defaults_off_and_requires_exclusive_storage():
    assert not ExpertOffloadConfig({}).exclusive_quant_layout_prepack_enabled
    with pytest.raises(ValueError, match="requires exclusive_expert_storage"):
        ExpertOffloadConfig({"exclusive_quant_layout_prepack_enabled": True})
    config = ExpertOffloadConfig({
        "expert_offload": True, "exclusive_expert_storage": True,
        "exclusive_quant_layout_prepack_enabled": True,
    })
    assert config.exclusive_quant_layout_prepack_enabled
    assert config.prefill_delta_load


@pytest.mark.parametrize("prepack", [False, True])
@pytest.mark.parametrize("fast_path", [False, True])
def test_startup_and_repeated_roundtrips_preserve_nonuniform_quant_values(monkeypatch, prepack, fast_path):
    manager, layer, references = make_manager(monkeypatch, prepack, fast_path)
    addresses = {name: getattr(layer, name).data_ptr() for name in QUANT_NAMES}
    old_host = manager.scale_cpu_buffers[QUANT_NAMES[0]][0][2]
    manager._init_exclusive_storage()
    pool = manager._exclusive_pool
    initial = pool.source(0, 2)
    for name in QUANT_NAMES:
        expected = references[name][2]
        torch.testing.assert_close(initial[name].reshape(expected.shape), expected)
        assert initial[name].is_contiguous() == (not prepack)
        if prepack:
            assert initial[name].stride() == expected.stride()
    if not prepack:
        assert initial[QUANT_NAMES[0]] is old_host
    copies = manager._build_expert_h2d_tasks(layer, 0, 2, 1)
    assert isinstance(copies[2].source, torch.UntypedStorage) == prepack
    assert isinstance(copies[2].destination, torch.UntypedStorage) == prepack
    if fast_path:
        again = manager._build_expert_h2d_tasks(layer, 0, 2, 1)
        assert all(a is b for a, b in zip(copies, again))

    def prepare(plan):
        tasks = []
        for step in plan:
            if step.download:
                reverse = manager._build_expert_h2d_tasks(
                    layer, 0, step.incoming, step.slot, host_bundle=step.destination
                )
                tasks.extend(manager._cached_exclusive_d2h_tasks(reverse))
            tasks.extend(manager._build_expert_h2d_tasks(
                layer, 0, step.incoming, step.slot, host_bundle=step.source
            ))
        return tasks

    for slot, eid in [(1, 2), (0, 3), (1, 1), (0, 0), (1, 4), (0, 5), (1, 2)] * 3:
        if pool.resident[0, slot] == eid:
            continue
        pool.swap_batch(0, [(slot, eid)], prepare, TorchCopyH2DTransport().copy_batch, lambda: None)
        for name in QUANT_NAMES:
            torch.testing.assert_close(getattr(layer, name)[slot], references[name][eid])
        for (_, owner), bundle in pool.host.items():
            for name in QUANT_NAMES:
                expected = references[name][owner]
                torch.testing.assert_close(bundle[name].reshape(expected.shape), expected)
    assert addresses == {name: getattr(layer, name).data_ptr() for name in QUANT_NAMES}


def test_spares_caches_and_prefetch_spills_preserve_strides(monkeypatch):
    manager, layer, _ = make_manager(monkeypatch, True, ratio=0.5)
    manager._init_exclusive_storage()
    pool = manager._exclusive_pool
    bundles = list(pool.spares.values()) + pool.shadow_free[0] + pool.npu_host_free[0]
    assert len(bundles) > 3
    for bundle in bundles:
        for name in QUANT_NAMES:
            assert bundle[name].stride() == getattr(layer, name)[0].stride()
            assert dense_quant_storage(bundle[name]) is not None
    square = torch.zeros(3, 3)
    assert ExclusiveExpertPool.layout({"scale": square}) != ExclusiveExpertPool.layout({"scale": square.t()})


@pytest.mark.parametrize("prepack", [False, True])
def test_prefill_host_and_resident_copies_use_consistent_layouts(monkeypatch, prepack):
    manager, layer, references = make_manager(monkeypatch, prepack)
    manager._init_exclusive_storage()
    manager._init_prefill_pool_state()
    manager._alloc_prefill_pool_slot(layer, "cpu", torch.uint8, manager.num_total_experts)
    host = manager._build_prefill_h2d_tasks(0, 0, 2, 4)
    resident = manager._build_prefill_local_d2d_tasks(0, 0, 1, 3, 1)
    for copies in (host, resident):
        assert isinstance(copies[2].source, torch.UntypedStorage) == prepack
        TorchCopyH2DTransport().copy_batch(copies)
    for attr, prefill in ((QUANT_NAMES[0], manager._prefill_w13_scale),
                         (QUANT_NAMES[1], manager._prefill_w2_offset),
                         (QUANT_NAMES[2], manager._prefill_w2_scale_bias)):
        torch.testing.assert_close(prefill[0][4], references[attr][2])
        torch.testing.assert_close(prefill[0][3], references[attr][1])
