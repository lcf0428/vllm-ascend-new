"""Actual NPU graph replay with a delayed Host worker and rotating expert slots."""

import threading
from types import SimpleNamespace

import pytest
import torch
import torch_npu

from tests.e2e.nightly.single_node.ops.singlecard_ops.test_exclusive_npu_buffer_graph import (
    test_dynamic_npu_buffers_reclaim_full_capacity as run_buffer_case,
)
from vllm_ascend.expert_offload.exclusive_pool import ExclusiveExpertPool
from vllm_ascend.expert_offload.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.expert_offload.h2d_transfer import TorchCopyH2DTransport


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("early_d2h,host_cache", [(False, False), (False, True), (True, True)])
def test_async_repeated_routes_preserve_weights_and_full_capacity(capture, early_d2h, host_cache):
    run_buffer_case(capture, early_d2h, host_cache=host_cache, async_host=True)


def test_graph_compute_finishes_while_prefetch_worker_is_blocked():
    torch.npu.set_device(0)
    manager = ExpertOffloadManager.__new__(ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(exclusive_async_host_enabled=True)
    manager.load_stream = torch_npu.npu.Stream()
    manager._exclusive_d2h_stream = None
    manager._exclusive_pool = ExclusiveExpertPool()
    manager.h2d_transport = TorchCopyH2DTransport()
    manager._init_exclusive_host_worker()

    ids = torch.tensor([[3, 4]], dtype=torch.int32, device="npu")
    weights = torch.tensor([[0.8, 0.2]], dtype=torch.float32, device="npu")
    ids_h = torch.empty((1, 2), dtype=torch.int32, pin_memory=True)
    weights_h = torch.empty((1, 2), dtype=torch.float32, pin_memory=True)
    computed = torch.zeros(1, dtype=torch.int32, device="npu")
    release, entered = threading.Event(), threading.Event()
    snapshots = []

    def delayed_prefetch(args):
        entered.set()
        if not release.wait(20):
            raise TimeoutError("Host worker test release")
        snapshots.append((args[0], args[1].tolist(), args[2].tolist()))

    manager._exclusive_host_prefetch = delayed_prefetch
    stream = torch_npu.npu.Stream()
    torch_npu.npu._subscribe_report(stream)
    watchdog = threading.Timer(10, release.set)
    graph = torch.npu.NPUGraph()
    try:
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            ids_h.copy_(ids, non_blocking=True)
            weights_h.copy_(weights, non_blocking=True)
            torch_npu.npu._launch_host_func(stream, manager._exclusive_host_prefetch_callback, (0, ids_h, weights_h))
            computed.add_(1)
        watchdog.start()
        for values in ([[3, 4]], [[6, 7]]):
            marker = torch_npu.npu.Event()
            with torch.npu.stream(stream):
                ids.copy_(torch.tensor(values, dtype=torch.int32, device="npu"))
                graph.replay()
                stream.record_event(marker)
            marker.synchronize()
            assert entered.wait(3)
            assert not release.is_set(), "Current graph waited for background planning"
            assert not snapshots
        torch.testing.assert_close(computed.cpu(), torch.tensor([2], dtype=torch.int32))
        release.set()
        manager._exclusive_host_worker.drain()
        assert [snapshot[1] for snapshot in snapshots] == [[[3, 4]], [[6, 7]]]
    finally:
        release.set()
        watchdog.cancel()
        if watchdog.ident is not None:
            watchdog.join()
        manager.close()
        torch_npu.npu._unsubscribe_report(stream)


def expert_pattern(layer_idx, eid, field):
    values = torch.arange(1024, dtype=torch.int32).reshape(32, 32)
    return ((values * 7 + layer_idx * 29 + eid * 13 + field * 47) % 251).to(torch.uint8)


def make_two_layer_runtime():
    fields = ("w13", "w2", "w13_weight_scale", "w2_weight_scale")
    layers, weights = [], []
    manager = ExpertOffloadManager.__new__(ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(
        shard_per_rank=False,
        experts_pruning_enabled=False,
        exclusive_host_prefetch_enabled=True,
        exclusive_host_prefetch_d2h=False,
        exclusive_async_host_enabled=True,
        exclusive_host_prefetch_num=2,
        cache_stats_log_interval=10000,
    )
    manager.load_stream = torch_npu.npu.Stream()
    manager._exclusive_d2h_stream = torch_npu.npu.Stream()
    manager._exclusive_pool = ExclusiveExpertPool()
    manager.h2d_transport = TorchCopyH2DTransport()
    manager._stats, manager._debug = None, False
    manager._prefetch_trace = SimpleNamespace(mark=lambda *args: None)
    manager._cpu_prefetch_dispatcher = None
    manager.cache_policy = None
    manager.num_total_experts, manager.topk = 8, 3
    manager.w13_expert_size_bytes = manager.w2_expert_size_bytes = 1024
    manager.scale_cpu_buffers = {name: [[None] * 8 for _ in range(2)] for name in fields[2:]}
    manager.offset_cpu_buffers, manager.scale_bias_cpu_buffers = {}, {}
    allocate = lambda template: {name: torch.empty_like(tensor, pin_memory=True) for name, tensor in template.items()}
    for idx in range(2):
        layer_weights = [
            torch.stack([expert_pattern(idx, eid, offset).to("npu") for eid in range(3)]) for offset in range(4)
        ]
        for field in (2, 3):
            layer_weights[field] = layer_weights[field].transpose(1, 2).contiguous().transpose(1, 2)
            assert not layer_weights[field][0].is_contiguous()
        layers.append(
            SimpleNamespace(
                w13_weight=layer_weights[0],
                w2_weight=layer_weights[1],
                w13_weight_scale=layer_weights[2],
                w2_weight_scale=layer_weights[3],
                w13_weight_scale_fp32=layer_weights[2].float(),
            )
        )
        weights.append(layer_weights)
        bundles = [None] * 3 + [
            {name: expert_pattern(idx, eid, offset).pin_memory() for offset, name in enumerate(fields)}
            for eid in range(3, 8)
        ]
        manager._exclusive_pool.add_layer(
            idx,
            bundles,
            [0, 1, 2] + [-1] * 5,
            allocate_spare=allocate,
        )
    manager.moe_layers = layers
    manager._exclusive_pool.configure_shadow_cache(2, allocate)
    manager._exclusive_pool.configure_npu_buffers(0.67, allocate)
    manager._init_exclusive_host_worker()
    return manager, weights


def test_graph_compute_finishes_while_refill_worker_is_blocked():
    torch.npu.set_device(0)
    manager, weights = make_two_layer_runtime()
    layer = manager.moe_layers[0]
    route = torch.tensor([[0]], dtype=torch.int32, device="npu")
    route_h = torch.empty((1, 1), dtype=torch.int32, pin_memory=True)
    mapping = torch.tensor([0, 1, 2] + [-1] * 5, dtype=torch.int32, device="npu")
    mapping_h = torch.empty(8, dtype=torch.int32, pin_memory=True)
    mapping_np = mapping_h.numpy()
    output = torch.empty((1, 32, 32), dtype=torch.uint8, device="npu")
    release, entered = threading.Event(), threading.Event()
    errors = []
    original = manager._maintain_exclusive_npu_buffers_background

    def delayed_refill(layer, idx):
        entered.set()
        if not release.wait(20):
            raise TimeoutError("refill test release")
        return original(layer, idx)

    def reactive(args):
        try:
            manager._update_weights(args)
        except BaseException as error:
            errors.append(error)

    manager._maintain_exclusive_npu_buffers_background = delayed_refill
    stream = torch_npu.npu.Stream()
    torch_npu.npu._subscribe_report(stream)
    graph = torch.npu.NPUGraph()
    watchdog = threading.Timer(10, release.set)
    try:
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            route_h.copy_(route, non_blocking=True)
            mapping_h.copy_(mapping, non_blocking=True)
            torch_npu.npu._launch_host_func(
                stream,
                reactive,
                (route_h, mapping_np, layer, 0, None, False),
            )
            mapping.copy_(mapping_h, non_blocking=True)
            output.copy_(weights[0][0].index_select(0, mapping[:1].long()))
        watchdog.start()
        marker = torch_npu.npu.Event()
        with torch.npu.stream(stream):
            graph.replay()
            stream.record_event(marker)
        marker.synchronize()
        assert not errors
        assert entered.wait(3)
        assert not release.is_set(), "Current graph waited for empty-slot maintenance"
        torch.testing.assert_close(output.cpu(), expert_pattern(0, 0, 0).unsqueeze(0))
        # Shared captured mapping must remain untouched even after refill finishes.
        published = mapping_h.clone()
        release.set()
        manager._exclusive_host_worker.drain()
        manager._synchronize_h2d()
        torch.testing.assert_close(mapping_h, published)
        assert manager._exclusive_pool.npu_empty[0]
    finally:
        release.set()
        watchdog.cancel()
        if watchdog.ident is not None:
            watchdog.join()
        manager.close()
        torch_npu.npu._unsubscribe_report(stream)


def test_two_layer_graph_replays_queue_without_host_synchronization():
    torch.npu.set_device(0)
    manager, weights = make_two_layer_runtime()
    fields = ("w13", "w2", "w13_weight_scale", "w2_weight_scale")
    routes = [torch.zeros((1, 3), dtype=torch.int32, device="npu") for _ in range(2)]
    predictions = [torch.zeros((1, 2), dtype=torch.int32, device="npu") for _ in range(2)]
    prediction_h = [torch.empty((1, 2), dtype=torch.int32, pin_memory=True) for _ in range(2)]
    scores = torch.tensor([[0.8, 0.2]], dtype=torch.float32, device="npu")
    scores_h = [torch.empty((1, 2), dtype=torch.float32, pin_memory=True) for _ in range(2)]
    route_h = torch.empty((1, 3), dtype=torch.int32, pin_memory=True)
    mappings = [torch.tensor([0, 1, 2] + [-1] * 5, dtype=torch.int32, device="npu") for _ in range(2)]
    mapping_h = torch.empty(8, dtype=torch.int32, pin_memory=True)
    mapping_np = mapping_h.numpy()
    outputs = [[torch.empty_like(weight) for weight in layer_weights] for layer_weights in weights]
    addresses = [weight.data_ptr() for layer_weights in weights for weight in layer_weights]
    errors = []

    def reactive(args):
        try:
            manager._update_weights(args)
        except BaseException as error:
            errors.append(error)

    stream = torch_npu.npu.Stream()
    torch_npu.npu._subscribe_report(stream)
    graph = torch.npu.NPUGraph()
    try:
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            for idx, layer in enumerate(manager.moe_layers):
                route_h.copy_(routes[idx], non_blocking=True)
                mapping_h.copy_(mappings[idx], non_blocking=True)
                torch_npu.npu._launch_host_func(
                    stream,
                    reactive,
                    (route_h, mapping_np, layer, idx, None, False),
                )
                mappings[idx].copy_(mapping_h, non_blocking=True)
                target = 1 - idx
                prediction_h[target].copy_(predictions[target], non_blocking=True)
                scores_h[target].copy_(scores, non_blocking=True)
                torch_npu.npu._launch_host_func(
                    stream,
                    manager._exclusive_host_prefetch_callback,
                    (target, prediction_h[target], scores_h[target]),
                )
                safe_routes = torch.where(routes[idx] >= 0, routes[idx], routes[idx][0, 0]).long().reshape(-1)
                slots = mappings[idx].index_select(0, safe_routes).clamp_min(0).long()
                for weight, output in zip(weights[idx], outputs[idx]):
                    output.copy_(weight.index_select(0, slots))

        patterns = [(0,), (6, 7), (0, 1, 2), (5,), (3, 4), (0, 1, 2), (6,), (2, 5, 7)]
        expected, snapshots, sources = [], [], []
        for iteration in range(32):
            ids = [patterns[(iteration + idx * 3) % len(patterns)] for idx in range(2)]
            prediction = [[3, 4] if iteration % 3 == 0 else (list(row) + [7, 6])[:2] for row in ids]
            iteration_sources = []
            iteration_snapshots = [
                [torch.empty(output.shape, dtype=output.dtype, pin_memory=True) for output in layer_outputs]
                for layer_outputs in outputs
            ]
            with torch.npu.stream(stream):
                for idx in range(2):
                    padded = list(ids[idx]) + [-1] * (3 - len(ids[idx]))
                    route_source = torch.tensor([padded], dtype=torch.int32, pin_memory=True)
                    prediction_source = torch.tensor([prediction[idx]], dtype=torch.int32, pin_memory=True)
                    iteration_sources.extend((route_source, prediction_source))
                    routes[idx].copy_(route_source, non_blocking=True)
                    predictions[idx].copy_(prediction_source, non_blocking=True)
                graph.replay()
                for layer_outputs, host_outputs in zip(outputs, iteration_snapshots):
                    for output, host in zip(layer_outputs, host_outputs):
                        host.copy_(output, non_blocking=True)
            sources.append(iteration_sources)  # keep every nonblocking H2D source alive
            snapshots.append(iteration_snapshots)
            expected.append(ids)
        stream.synchronize()
        manager._exclusive_host_worker.drain()
        manager._synchronize_h2d()
        assert not errors, errors
        for ids, iteration_snapshots in zip(expected, snapshots):
            for idx, host_outputs in enumerate(iteration_snapshots):
                expected_ids = list(ids[idx]) + [ids[idx][0]] * (3 - len(ids[idx]))
                for offset, host in enumerate(host_outputs):
                    target = torch.stack([expert_pattern(idx, eid, offset) for eid in expected_ids])
                    torch.testing.assert_close(host, target)
        pool = manager._exclusive_pool
        for (idx, slot), eid in pool.resident.items():
            torch.testing.assert_close(
                manager.moe_layers[idx].w13_weight_scale_fp32[slot].cpu(),
                expert_pattern(idx, eid, 2).float(),
            )
        for (idx, eid), bundle in {**pool.host, **pool.shadows}.items():
            for offset, name in enumerate(fields):
                torch.testing.assert_close(bundle[name], expert_pattern(idx, eid, offset))
        assert addresses == [weight.data_ptr() for layer_weights in weights for weight in layer_weights]
    finally:
        manager.close()
        torch_npu.npu._unsubscribe_report(stream)


def test_async_decode_prefill_decode_uses_committed_pool_ownership():
    torch.npu.set_device(0)
    manager, weights = make_two_layer_runtime()
    manager.offload_config.prefill_delta_load = True
    manager.offload_config.prefill_split_gmm = False
    manager.num_device_layers = 1
    manager._prefill_pool_owner = [-1]
    manager._prefill_residency_host = {}
    manager._prefill_d2d_stream = torch_npu.npu.Stream()
    for name in ("_prefill_w13", "_prefill_w2", "_prefill_w13_scale", "_prefill_w2_scale"):
        setattr(manager, name, [torch.empty((8, 32, 32), dtype=torch.uint8, device="npu")])
    manager._prefill_w13_scale_fp32 = [torch.empty((8, 32, 32), dtype=torch.float32, device="npu")]
    for name in ("_prefill_w13_offset", "_prefill_w2_offset", "_prefill_w13_scale_bias", "_prefill_w2_scale_bias"):
        setattr(manager, name, [])
    mapping = torch.tensor([0, 1, 2] + [-1] * 5, dtype=torch.int32, device="npu")
    layer = manager.moe_layers[0]
    try:
        torch.npu.synchronize()
        pool = manager._exclusive_pool
        pool.npu_last_needed[0] = {0}
        manager._exclusive_host_worker.submit(
            0,
            lambda: manager._maintain_exclusive_npu_buffers_background(layer, 0),
        )
        # The map still names retired slots. Prefill must drain Host work/DMA
        # and use pool ownership rather than this stale captured snapshot.
        manager._prefill_load_layer(0, mapping)
        for offset, name in enumerate(("_prefill_w13", "_prefill_w2", "_prefill_w13_scale", "_prefill_w2_scale")):
            expected = torch.stack([expert_pattern(0, eid, offset) for eid in range(8)])
            torch.testing.assert_close(getattr(manager, name)[0].cpu(), expected)
        mapping_h = mapping.cpu().pin_memory()
        route_h = torch.tensor([[0, 1, 2]], dtype=torch.int32, pin_memory=True)
        manager._update_weights((route_h, mapping_h.numpy(), layer, 0, None, False))
        manager._exclusive_host_worker.drain()
        manager._synchronize_h2d()
        for offset, weight in enumerate(weights[0]):
            slots = mapping_h[:3].to("npu").long()
            actual = weight.index_select(0, slots).cpu()
            expected = torch.stack([expert_pattern(0, eid, offset) for eid in range(3)])
            torch.testing.assert_close(actual, expected)
        assert not pool.npu_empty[0]
    finally:
        manager.close()


def test_close_drains_late_graph_producer_on_another_launch_stream():
    torch.npu.set_device(0)
    manager = ExpertOffloadManager.__new__(ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(exclusive_async_host_enabled=True)
    manager.load_stream = torch_npu.npu.Stream()
    manager._exclusive_d2h_stream = None
    manager._exclusive_pool = ExclusiveExpertPool()
    manager.h2d_transport = TorchCopyH2DTransport()
    manager._init_exclusive_host_worker()
    ids_h = torch.tensor([[3, 4]], dtype=torch.int32, pin_memory=True)
    weights_h = torch.tensor([[0.8, 0.2]], dtype=torch.float32, pin_memory=True)
    ids = ids_h.to("npu")
    weights = weights_h.to("npu")
    seen, errors = [], []
    manager._exclusive_host_prefetch = lambda args: seen.append(args[1].tolist())

    def submit(args):
        try:
            manager._queue_exclusive_host_prefetch(args)
        except BaseException as error:
            errors.append(error)

    capture_stream = torch_npu.npu.Stream()
    launch_stream = torch_npu.npu.SyncLaunchStream()
    release_stream = torch_npu.npu.SyncLaunchStream()
    torch_npu.npu._subscribe_report(capture_stream)
    graph = torch.npu.NPUGraph()
    gate = torch_npu.npu.ExternalEvent()

    def release():
        torch.npu.set_device(0)
        gate.record(release_stream)

    timer = threading.Timer(0.1, release)
    try:
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=capture_stream):
            ids_h.copy_(ids, non_blocking=True)
            weights_h.copy_(weights, non_blocking=True)
            torch_npu.npu._launch_host_func(capture_stream, submit, (0, ids_h, weights_h))
        with torch.npu.stream(launch_stream):
            gate.wait(launch_stream)
            graph.replay()
        timer.start()
        # Shutdown must not stop the worker before the delayed graph callback
        # has published its job, even when launch and capture streams differ.
        manager.close()
        assert not errors, errors
        assert seen == [[[3, 4]]]
        assert manager._exclusive_host_worker is None
    finally:
        if timer.ident is None:
            timer.start()
        timer.join()
        manager.close()
        torch_npu.npu._unsubscribe_report(capture_stream)
