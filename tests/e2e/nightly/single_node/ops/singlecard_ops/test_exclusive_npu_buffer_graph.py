"""Small fixed-address NPU prefetch/reclaim regression; no model checkpoint."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.expert_offload.exclusive_pool import ExclusiveExpertPool
from vllm_ascend.expert_offload.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.expert_offload.h2d_transfer import CopyDirection, TorchCopyH2DTransport


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("early_d2h", [False, True])
def test_dynamic_npu_buffers_reclaim_full_capacity(
    capture, early_d2h, host_cache=True, async_host=False, fast_path=False,
):
    torch.npu.set_device(0)
    fields = ("w13", "w2", "w13_weight_scale", "w2_weight_scale")
    weights = [
        torch.stack([torch.full((32, 32), eid + offset, dtype=torch.uint8, device="npu") for eid in range(3)])
        for offset in range(len(fields))
    ]
    layer = SimpleNamespace(
        w13_weight=weights[0],
        w2_weight=weights[1],
        w13_weight_scale=weights[2],
        w2_weight_scale=weights[3],
        w13_weight_scale_fp32=weights[2].float(),
    )
    manager = ExpertOffloadManager.__new__(ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(
        shard_per_rank=False,
        experts_pruning_enabled=False,
        exclusive_host_prefetch_enabled=host_cache,
        exclusive_async_host_enabled=async_host,
        exclusive_host_fast_path_enabled=fast_path,
        exclusive_host_prefetch_d2h=early_d2h,
        exclusive_host_prefetch_num=2,
        cache_stats_log_interval=10000,
    )
    manager.load_stream = torch_npu.npu.Stream()
    manager._exclusive_d2h_stream = torch_npu.npu.Stream()
    submissions = []

    class RecordingTransport(TorchCopyH2DTransport):
        def copy_batch(self, tasks):
            tasks = list(tasks)
            submissions.extend((task.direction, torch_npu.npu.current_stream().npu_stream) for task in tasks)
            return super().copy_batch(tasks)

    manager.h2d_transport = RecordingTransport()
    manager._exclusive_pool = ExclusiveExpertPool()
    manager._stats = None
    manager._debug = False
    manager._prefetch_trace = SimpleNamespace(mark=lambda *args: None)
    manager._cpu_prefetch_dispatcher = None
    manager.cache_policy = None
    manager.moe_layers = [layer]
    manager.num_total_experts = 8
    manager.topk = 3
    manager.w13_expert_size_bytes = manager.w2_expert_size_bytes = 1024
    manager.scale_cpu_buffers = {name: [[None] * 8] for name in fields[2:]}
    manager.offset_cpu_buffers = {}
    manager.scale_bias_cpu_buffers = {}
    bundles = [None] * 3 + [
        {
            name: torch.full((32, 32), eid + offset, dtype=torch.uint8, pin_memory=True)
            for offset, name in enumerate(fields)
        }
        for eid in range(3, 8)
    ]
    allocate = lambda template: {name: torch.empty_like(tensor, pin_memory=True) for name, tensor in template.items()}
    manager._exclusive_pool.add_layer(0, bundles, [0, 1, 2] + [-1] * 5, allocate_spare=allocate)
    if host_cache:
        manager._exclusive_pool.configure_shadow_cache(2, allocate)
    manager._exclusive_pool.configure_npu_buffers(0.67, allocate)
    pool = manager._exclusive_pool
    manager._init_exclusive_host_worker()
    route = torch.tensor([0, 1, 2], dtype=torch.int32, device="npu")
    predicted = torch.tensor([[6, 7]], dtype=torch.int32, device="npu")
    route_h = torch.empty(3, dtype=torch.int32, pin_memory=True)
    predicted_h = torch.empty((1, 2), dtype=torch.int32, pin_memory=True)
    scores_h = torch.ones((1, 2), dtype=torch.float32, pin_memory=True)
    mapping = torch.tensor([0, 1, 2] + [-1] * 5, dtype=torch.int32, device="npu")
    mapping_h = torch.empty(8, dtype=torch.int32, pin_memory=True)
    mapping_np = mapping_h.numpy()
    outputs = [torch.empty_like(weight) for weight in weights]
    addresses = [weight.data_ptr() for weight in weights]
    errors = []

    def prefetch(_):
        try:
            args = (0, predicted_h, scores_h)
            if async_host:
                manager._queue_exclusive_host_prefetch(args)
            else:
                manager._exclusive_host_prefetch(args)
        except BaseException as error:
            errors.append(error)

    def reactive(_):
        try:
            manager._update_weights((route_h, mapping_np, layer, 0, None, False))
        except BaseException as error:
            errors.append(error)

    stream = torch_npu.npu.Stream()
    torch_npu.npu._subscribe_report(stream)

    def record():
        predicted_h.copy_(predicted, non_blocking=capture)
        if capture:
            torch_npu.npu._launch_host_func(stream, prefetch, None)
        else:
            prefetch(None)
        route_h.copy_(route, non_blocking=capture)
        mapping_h.copy_(mapping, non_blocking=capture)
        if capture:
            torch_npu.npu._launch_host_func(stream, reactive, None)
        else:
            reactive(None)
        mapping.copy_(mapping_h, non_blocking=capture)
        safe_routes = torch.where(route >= 0, route, route[0]).long()
        slots = mapping.index_select(0, safe_routes).clamp_min(0).long()
        for weight, output in zip(weights, outputs):
            output.copy_(weight.index_select(0, slots))

    try:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph() if capture else None
        if capture:
            with torch.npu.graph(graph, stream=stream):
                record()
        patterns = [(0,), (6, 7), (0, 1, 2), (5,), (3, 4), (0, 1, 2), (6,), (2, 5, 7)]
        for iteration, ids in enumerate(patterns * 3):
            padded = list(ids) + [-1] * (3 - len(ids))
            guesses = [3, 4] if iteration % 3 == 0 else (list(ids) + [7, 6])[:2]
            with torch.npu.stream(stream):
                route.copy_(torch.tensor(padded, dtype=torch.int32, device="npu"))
                predicted.copy_(torch.tensor([guesses], dtype=torch.int32, device="npu"))
                if capture:
                    graph.replay()
                else:
                    record()
            torch.npu.synchronize()
            if async_host:
                manager._exclusive_host_worker.drain()
                manager._synchronize_h2d()
            assert not errors, errors
            for offset, output in enumerate(outputs):
                expected_ids = list(ids) + [ids[0]] * (3 - len(ids))
                expected = torch.stack([torch.full((32, 32), eid + offset, dtype=torch.uint8) for eid in expected_ids])
                torch.testing.assert_close(output.cpu(), expected)
            assert len(pool.resident) + len(pool.npu_empty[0]) == 3
            assert len(pool.host) == 8 - len(pool.resident)
            assert len(pool.npu_empty[0]) <= pool.npu_buffer_capacity(0)
            assert len(pool.npu_buffers[0]) <= pool.npu_buffer_capacity(0)
            if len(ids) == 3:
                assert pool.npu_buffer_capacity(0) == 0
                assert not pool.npu_buffers[0]
            for (_, eid), host in {**pool.host, **pool.shadows}.items():
                for offset, name in enumerate(fields):
                    torch.testing.assert_close(host[name], torch.full_like(host[name], eid + offset))
            for (_, slot), eid in pool.resident.items():
                torch.testing.assert_close(
                    layer.w13_weight_scale_fp32[slot].cpu(), torch.full((32, 32), eid + 2, dtype=torch.float32)
                )
            assert addresses == [weight.data_ptr() for weight in weights]
        assert pool.npu_buffer_stats["prefetch_d2h"] == 0
        assert pool.npu_host_capacity_bytes == 2 * 4 * 1024
        assert {stream_id for direction, stream_id in submissions if direction == CopyDirection.H2D} == {
            manager.load_stream.npu_stream
        }
        assert {stream_id for direction, stream_id in submissions if direction == CopyDirection.D2H} == {
            manager._exclusive_d2h_stream.npu_stream
        }
        assert manager.load_stream != manager._exclusive_d2h_stream
        assert pool.npu_buffer_stats["prefetched"] > 0
        assert pool.npu_buffer_stats["zero_capacity"] > 0
        if not early_d2h:
            assert pool.shadow_stats["backup_d2h"] == 0
    finally:
        stream.synchronize()
        if async_host:
            manager.close()
        else:
            manager._synchronize_h2d()
        torch_npu.npu._unsubscribe_report(stream)


@pytest.mark.parametrize("capture", [False, True])
def test_dynamic_npu_buffers_without_host_shadow_cache(capture):
    test_dynamic_npu_buffers_reclaim_full_capacity(capture, False, host_cache=False)
