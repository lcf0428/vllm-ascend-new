"""Real-NPU MXFP scale DMA, fixed NZ slots, graph replay and profiling."""

import json
from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.expert_offload.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.expert_offload.h2d_transfer import TorchCopyH2DTransport
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


SCALE_NAMES = ("w13_weight_scale", "w2_weight_scale")


def make_case(prepack, fast_path=False, dual_stream=True, host_cache=True, async_host=False):
    """One small layer; all accelerator allocation stays on logical device 0."""
    torch.npu.set_device(0)
    total, slots = 6, 2
    manager = ExpertOffloadManager.__new__(ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(
        shard_per_rank=False, exclusive_quant_layout_prepack_enabled=prepack,
        exclusive_host_fast_path_enabled=fast_path, exclusive_async_host_enabled=async_host,
        exclusive_host_prefetch_enabled=host_cache, exclusive_host_cache_experts_per_layer=2,
        exclusive_host_prefetch_d2h=host_cache, exclusive_host_prefetch_num=2,
        exclusive_npu_buffer_ratio=0.5 if dual_stream else 0.0, cache_stats_log_interval=100000,
    )
    manager.load_stream = torch_npu.npu.Stream()
    manager._exclusive_d2h_stream = None
    manager.h2d_transport = TorchCopyH2DTransport()
    manager.num_total_experts, manager.topk, manager.offload_threshold = total, 2, 32
    manager.cache_policy = None
    layer = SimpleNamespace(log2phy=torch.tensor([0, 1, -1, -1, -1, -1], device="npu"))
    raw = {}
    for field, name in enumerate(("w13", "w2")):
        logical = ((torch.arange(total * 128 * 128, dtype=torch.int32).reshape(total, 128, 128)
                    * 7 + field * 29) % 251).to(torch.uint8).to("npu")
        full = torch_npu.npu_format_cast(
            logical, ACL_FORMAT_FRACTAL_NZ,
            customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2,
        ).transpose(1, 2)
        device = torch_npu.npu_format_cast(
            logical[:slots].clone(), ACL_FORMAT_FRACTAL_NZ,
            customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2,
        ).transpose(1, 2)
        nbytes = full.untyped_storage().nbytes() // total
        assert device.untyped_storage().nbytes() == slots * nbytes
        setattr(manager, name + "_expert_size_bytes", nbytes)
        setattr(layer, name + "_weight", device)
        buffers = []
        for eid in range(total):
            expected = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            expected.untyped_storage().copy_(full.untyped_storage()[eid * nbytes:(eid + 1) * nbytes])
            raw[name, eid] = expected
            buffers.append(None if eid < slots else expected.clone().pin_memory())
        setattr(manager, name + "_weights_cpu", [buffers])
    scales = {}
    manager.scale_cpu_buffers = {}
    manager.offset_cpu_buffers, manager.scale_bias_cpu_buffers = {}, {}
    for field, name in enumerate(SCALE_NAMES):
        groups = 32 if field == 0 else 16
        base = ((torch.arange(total * 64 * groups * 2, dtype=torch.int32)
                 + field * 19) % 120 + 60).to(torch.uint8).reshape(total, 64, groups, 2)
        scales[name] = base.transpose(1, 2)
        setattr(layer, name, base[:slots].to("npu").transpose(1, 2))
        manager.scale_cpu_buffers[name] = [[None] * slots + [
            scales[name][eid].contiguous().pin_memory() for eid in range(slots, total)
        ]]
    manager.moe_layers = [layer]
    manager._init_exclusive_storage()
    manager._init_exclusive_host_worker()
    return manager, layer, scales, raw


def assert_expert(manager, layer, scales, raw, slot, eid):
    for name in SCALE_NAMES:
        torch.testing.assert_close(getattr(layer, name)[slot].cpu(), scales[name][eid])
    for name in ("w13", "w2"):
        size = getattr(manager, name + "_expert_size_bytes")
        actual = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        actual.untyped_storage().copy_(
            getattr(layer, name + "_weight").untyped_storage()[slot * size:(slot + 1) * size]
        )
        torch.testing.assert_close(actual, raw[name, eid])


@pytest.mark.parametrize("prepack,fast_path", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("dual_stream,async_host", [(False, False), (True, False), (True, True)])
def test_quant_layout_exchange_graph_and_cache(prepack, fast_path, capture, dual_stream, async_host):
    manager, layer, scales, raw = make_case(prepack, fast_path, dual_stream, async_host=async_host)
    route_h = torch.tensor([2, 3], dtype=torch.int32, pin_memory=True)
    predicted_h = torch.tensor([[2, 3]], dtype=torch.int32, pin_memory=True)
    errors = []
    stream = torch_npu.npu.Stream()
    torch_npu.npu._subscribe_report(stream)
    addresses = [(t.data_ptr(), t.stride(), torch_npu.get_npu_format(t)) for t in (
        layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale,
    )]
    observed = torch.empty_like(layer.w13_weight_scale)

    def exchange(_):
        try:
            args = (0, predicted_h, torch.ones((1, 2)))
            if async_host:
                manager._queue_exclusive_host_prefetch(args)
                manager._exclusive_host_worker.drain()
            else:
                manager._exclusive_host_prefetch(args)
            loads = [(slot, eid) for slot, eid in enumerate(route_h.tolist())
                     if manager._exclusive_pool.resident.get((0, slot)) != eid]
            manager._exclusive_swap_batch(layer, 0, loads)
        except BaseException as error:
            errors.append(error)

    def record():
        if capture:
            torch_npu.npu._launch_host_func(stream, exchange, None)
        else:
            exchange(None)
        observed.copy_(layer.w13_weight_scale)

    try:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph() if capture else None
        if capture:
            with torch.npu.graph(graph, stream=stream):
                record()
        for ids in [(2, 3), (0, 1), (4, 5), (2, 3), (0, 1)] * 2:
            route_h.copy_(torch.tensor(ids, dtype=torch.int32))
            predicted_h.copy_(route_h.reshape(1, 2))
            if capture:
                graph.replay()
            else:
                with torch_npu.npu.stream(stream):
                    record()
            stream.synchronize()
            manager._synchronize_h2d()
            assert not errors, errors
            for slot, eid in enumerate(ids):
                assert_expert(manager, layer, scales, raw, slot, eid)
            torch.testing.assert_close(observed.cpu(), torch.stack([scales[SCALE_NAMES[0]][eid] for eid in ids]))
            for (_, owner), bundle in manager._exclusive_pool.host.items():
                for name in SCALE_NAMES:
                    torch.testing.assert_close(bundle[name], scales[name][owner])
        assert addresses == [(t.data_ptr(), t.stride(), torch_npu.get_npu_format(t)) for t in (
            layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale,
        )]
    finally:
        stream.synchronize()
        torch_npu.npu._unsubscribe_report(stream)
        manager.close()


@pytest.mark.parametrize("fast_path", [False, True])
def test_prepacked_spill_and_npu_prefetch(fast_path):
    manager, layer, scales, raw = make_case(True, fast_path, host_cache=False, async_host=True)
    try:
        pool = manager._exclusive_pool
        pool.npu_last_needed[0] = {0}
        manager._maintain_exclusive_npu_buffers(layer, 0)
        manager._synchronize_h2d()
        assert 1 in pool.npu_empty[0]
        manager._queue_exclusive_host_prefetch((0, torch.tensor([[2]]), torch.ones((1, 1))))
        manager._drain_exclusive_host_work()
        manager._synchronize_h2d()
        assert pool.npu_buffers[0][1] == 2
        assert_expert(manager, layer, scales, raw, 1, 2)
        torch.testing.assert_close(pool.source(0, 1)[SCALE_NAMES[0]], scales[SCALE_NAMES[0]][1])
    finally:
        manager.close()


@pytest.mark.parametrize("fast_path", [False, True])
def test_transfer_profile_removes_quant_transposes(tmp_path, fast_path):
    """Small A/B performance regression; emitted JSON reports device time only."""
    results = []
    for prepack in (False, True):
        manager, layer, scales, raw = make_case(prepack, fast_path, host_cache=False)
        try:
            # Warm both descriptor generations before measuring actual DMA.
            for ids in ((2, 3), (0, 1)):
                manager._exclusive_swap_batch(layer, 0, list(enumerate(ids)))
            directory = tmp_path / ("prepacked" if prepack else "legacy")
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(directory)),
            ) as profiler:
                for ids in [(2, 3), (0, 1)] * 5:
                    manager._exclusive_swap_batch(layer, 0, list(enumerate(ids)))
                manager._synchronize_h2d()
                profiler.step()
            assert_expert(manager, layer, scales, raw, 1, 1)
            traces = list(directory.rglob("trace_view.json"))
            assert len(traces) == 1
            events = json.loads(traces[0].read_text())
            if isinstance(events, dict):
                events = events["traceEvents"]
            # A DMA-only trace has no kernel_details.csv. Require the real
            # device DMA events so missing profiler output cannot look like 0.
            dma = [event for event in events if event.get("ph") == "X"
                   and event.get("args", {}).get("Task Type") == "ASYNCDMA"]
            rows = [event for event in events if event.get("ph") == "X"
                    and event.get("args", {}).get("Task Type", "").startswith("KERNEL")
                    and "Transpose" in event.get("name", "")]
            streams = sorted({event["args"]["Physic Stream Id"] for event in dma})
            assert len(dma) == 160
            assert len(streams) == 2
            results.append({
                "prepack": prepack, "fast_path": fast_path, "transpose_kernels": len(rows),
                "transpose_device_us": sum(float(row["dur"]) for row in rows),
                "dma_tasks": len(dma), "dma_streams": streams,
                "profile": str(traces[0].parent),
            })
        finally:
            manager.close()
    print(json.dumps(results, indent=2))
    assert results[0]["transpose_kernels"] > 0
    assert results[1]["transpose_kernels"] == 0
