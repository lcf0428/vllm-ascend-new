"""Optimized submission with actual NPU DMA, graph replay and a Host worker."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from tests.e2e.nightly.single_node.ops.singlecard_ops.test_exclusive_expert_graph import (
    subscribed_npu_stream as subscribed_npu_stream,
)
from tests.e2e.nightly.single_node.ops.singlecard_ops.test_exclusive_expert_graph import (
    test_exclusive_swap_repeated_routes as run_single_stream_case,
)
from tests.e2e.nightly.single_node.ops.singlecard_ops.test_exclusive_npu_buffer_graph import (
    test_dynamic_npu_buffers_reclaim_full_capacity as run_buffer_case,
)
from vllm_ascend.expert_offload.exclusive_pool import ExclusiveExpertPool
from vllm_ascend.expert_offload.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.expert_offload.h2d_transfer import TorchCopyH2DTransport
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("early_d2h,host_cache", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("async_host", [False, True])
def test_fast_path_preserves_weights_and_full_capacity(capture, early_d2h, host_cache, async_host):
    run_buffer_case(capture, early_d2h, host_cache=host_cache, async_host=async_host, fast_path=True)


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("shadow_mode,cache_experts", [
    ("off", 0), ("retain", 1), ("retain", 2), ("early", 1), ("early", 2),
])
def test_fast_path_single_stream_rotating_spare(capture, shadow_mode, cache_experts, subscribed_npu_stream):
    run_single_stream_case(capture, shadow_mode, cache_experts, subscribed_npu_stream, fast_path=True)


@pytest.mark.parametrize("fast_path", [False, True])
def test_nz_physical_bytes_survive_repeated_exchanges(fast_path):
    torch.npu.set_device(0)
    total, slots = 5, 2
    references, device_weights, raw = [], [], {}
    for field, name in enumerate(("w13", "w2")):
        logical = (
            (torch.arange(total * 128 * 128, dtype=torch.int32).reshape(total, 128, 128) * 7 + field * 29) % 251
        ).to(torch.uint8).to("npu")
        reference = torch_npu.npu_format_cast(
            logical, ACL_FORMAT_FRACTAL_NZ,
            customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2,
        ).transpose(1, 2)
        device = torch_npu.npu_format_cast(
            logical[:slots].clone(), ACL_FORMAT_FRACTAL_NZ,
            customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2,
        ).transpose(1, 2)
        nbytes = reference.untyped_storage().nbytes() // total
        assert device.untyped_storage().nbytes() == slots * nbytes
        for eid in range(total):
            expected = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            expected.untyped_storage().copy_(reference.untyped_storage()[eid * nbytes:(eid + 1) * nbytes])
            raw[name, eid] = expected
        references.append(reference)
        device_weights.append(device)
    torch.npu.synchronize()
    manager = ExpertOffloadManager.__new__(ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(
        shard_per_rank=False, exclusive_host_fast_path_enabled=fast_path,
    )
    manager._exclusive_pool = ExclusiveExpertPool()
    manager.load_stream = torch_npu.npu.Stream()
    manager.h2d_transport = TorchCopyH2DTransport()
    manager.scale_cpu_buffers, manager.offset_cpu_buffers, manager.scale_bias_cpu_buffers = {}, {}, {}
    manager.w13_expert_size_bytes = manager.w2_expert_size_bytes = nbytes
    layer = SimpleNamespace(w13_weight=device_weights[0], w2_weight=device_weights[1])
    bundles = [None] * slots + [
        {name: raw[name, eid].clone().pin_memory() for name in ("w13", "w2")}
        for eid in range(slots, total)
    ]
    manager._exclusive_pool.add_layer(
        0, bundles, list(range(slots)) + [-1] * (total - slots),
        allocate_spare=lambda template: {
            name: torch.empty_like(tensor, pin_memory=True) for name, tensor in template.items()
        },
    )
    addresses = [(tensor.data_ptr(), torch_npu.get_npu_format(tensor)) for tensor in device_weights]
    try:
        for slot, eid in [(0, 2), (1, 3), (0, 0), (1, 1), (0, 4), (1, 2), (0, 0), (1, 1)] * 3:
            manager._exclusive_swap_batch(layer, 0, [(slot, eid)])
            for name, tensor in zip(("w13", "w2"), device_weights):
                observed = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
                observed.untyped_storage().copy_(tensor.untyped_storage()[slot * nbytes:(slot + 1) * nbytes])
                torch.testing.assert_close(observed, raw[name, eid])
            for (_, owner), bundle in manager._exclusive_pool.host.items():
                for name, tensor in bundle.items():
                    torch.testing.assert_close(tensor, raw[name, owner])
            assert addresses == [(t.data_ptr(), torch_npu.get_npu_format(t)) for t in device_weights]
    finally:
        manager.close()
