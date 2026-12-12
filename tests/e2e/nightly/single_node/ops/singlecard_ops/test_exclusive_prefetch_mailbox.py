"""Callback-free NPU graph publication and real exclusive expert round trips."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu

from tests.e2e.nightly.single_node.ops.singlecard_ops.test_exclusive_async_host import (
    expert_pattern,
    make_two_layer_runtime,
)
from vllm_ascend.expert_offload import expert_offload_manager as manager_module
from vllm_ascend.expert_offload.exclusive_prefetch_mailbox import ExclusivePrefetchMailbox


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.001)
    raise AssertionError("Mailbox consumer did not progress")


class IdentityLayer(SimpleNamespace):
    # Real nn.Module layers compare by identity; SimpleNamespace compares tensors.
    __eq__ = object.__eq__
    __hash__ = object.__hash__


def enable_mailbox(manager):
    manager.moe_layers = [IdentityLayer(**vars(layer)) for layer in manager.moe_layers]
    manager.offload_config.exclusive_prefetch_mailbox_enabled = True
    manager.offload_config.exclusive_host_prefetch_tokens = 1
    manager.offload_threshold = 1
    manager._init_exclusive_prefetch_mailbox(2)
    return manager._exclusive_prefetch_mailbox


def test_publish_graph_finishes_with_consumer_blocked_and_no_host_callback():
    torch.npu.set_device(0)
    entered, release = threading.Event(), threading.Event()
    errors = []

    def consume(*args):
        entered.set()
        if not release.wait(20):
            raise TimeoutError("consumer test release")

    box = ExclusivePrefetchMailbox(
        device=0,
        layers=1,
        rows=1,
        width=8,
        on_prediction=consume,
        on_error=errors.append,
    )
    ids = torch.arange(8, dtype=torch.int32, device="npu").view(1, 8)
    scores = torch.ones((1, 8), dtype=torch.float32, device="npu")
    computed = torch.zeros(1, dtype=torch.int32, device="npu")
    stream, graph = torch_npu.npu.Stream(), torch.npu.NPUGraph()
    watchdog = threading.Timer(10, release.set)
    try:
        torch.npu.synchronize()
        with (
            patch.object(torch_npu.npu, "_launch_host_func", side_effect=AssertionError("Unexpected HostFunc")),
            torch.npu.graph(graph, stream=stream),
        ):
            box.publish(0, ids, scores, capturing=True)
            computed.add_(1)
        watchdog.start()
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        assert entered.wait(3)
        for _ in range(16):
            with torch.npu.stream(stream):
                graph.replay()
        stream.synchronize()
        assert not release.is_set(), "Compute waited for prediction consumption"
        assert not errors
        torch.testing.assert_close(computed.cpu(), torch.tensor([17], dtype=torch.int32))
    finally:
        release.set()
        watchdog.cancel()
        if watchdog.ident is not None:
            watchdog.join()
        stream.synchronize()
        box.close()


@pytest.mark.parametrize("capture", [False, True])
def test_snapshots_are_consistent_across_shape_switches_and_overwrites(capture):
    torch.npu.set_device(0)
    seen, errors = [], []
    final_seen = threading.Event()
    iterations = 160

    def consume(layer, epoch, ids, weights):
        try:
            assert layer == 0
            assert (ids == epoch).all()
            assert (weights == float(epoch)).all()
            seen.append(epoch)
            if epoch == iterations:
                final_seen.set()
        except BaseException as error:
            errors.append(error)
            final_seen.set()

    box = ExclusivePrefetchMailbox(
        device=0,
        layers=1,
        rows=2,
        width=64,
        on_prediction=consume,
        on_error=errors.append,
    )
    ids = torch.zeros((2, 64), dtype=torch.int32, device="npu")
    scores = torch.zeros((2, 64), dtype=torch.float32, device="npu")
    stream = torch_npu.npu.Stream()
    graphs = {}
    try:
        torch.npu.synchronize()
        if capture:
            for rows in (1, 2):
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    box.publish(0, ids[:rows], scores[:rows], capturing=True)
                    box.stage_demand(0, capturing=True)
                graphs[rows] = graph
        for epoch in range(1, iterations + 1):
            rows = 1 + epoch % 2
            with torch.npu.stream(stream):
                ids.fill_(epoch)
                scores.fill_(float(epoch))
                if capture:
                    graphs[rows].replay()
                else:
                    box.publish(0, ids[:rows], scores[:rows], capturing=False)
                    box.stage_demand(0, capturing=False)
        stream.synchronize()
        assert final_seen.wait(5)
        assert not errors, errors
        assert seen and seen[-1] == iterations
        assert seen == sorted(seen)
    finally:
        stream.synchronize()
        box.close()


def test_reactive_does_not_join_blocked_optional_work_for_its_own_layer():
    torch.npu.set_device(0)
    manager, weights = make_two_layer_runtime()
    box = enable_mailbox(manager)
    entered, release = threading.Event(), threading.Event()
    errors = []

    def hold():
        entered.set()
        if not release.wait(20):
            raise TimeoutError("worker test release")

    manager._exclusive_host_worker.submit(0, hold)
    assert entered.wait(3)
    route = torch.tensor([[0]], dtype=torch.int32, device="npu")
    route_h = torch.empty((1, 1), dtype=torch.int32, pin_memory=True)
    mapping = torch.tensor([0, 1, 2] + [-1] * 5, dtype=torch.int32, device="npu")
    mapping_h = torch.empty(8, dtype=torch.int32, pin_memory=True)
    output = torch.empty((1, 32, 32), dtype=torch.uint8, device="npu")
    stream, graph = torch_npu.npu.Stream(), torch.npu.NPUGraph()
    torch_npu.npu._subscribe_report(stream)
    manager_module.get_subscribed_compute_streams().add(stream)
    watchdog = threading.Timer(10, release.set)

    def reactive(args):
        try:
            manager._update_weights(args)
        except BaseException as error:
            errors.append(error)

    try:
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            route_h.copy_(route, non_blocking=True)
            mapping_h.copy_(mapping, non_blocking=True)
            epoch_h = box.stage_demand(0, capturing=True)
            torch_npu.npu._launch_host_func(
                stream,
                reactive,
                (route_h, mapping_h.numpy(), manager.moe_layers[0], 0, None, False, False, None, None, epoch_h),
            )
            mapping.copy_(mapping_h, non_blocking=True)
            output.copy_(weights[0][0].index_select(0, mapping[:1].long()))
        watchdog.start()
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        assert not release.is_set(), "Reactive routing joined optional Host work"
        assert not errors, errors
        torch.testing.assert_close(output.cpu(), expert_pattern(0, 0, 0).unsqueeze(0))
    finally:
        release.set()
        watchdog.cancel()
        if watchdog.ident is not None:
            watchdog.join()
        manager.close()
        torch_npu.npu._unsubscribe_report(stream)
        manager_module.get_subscribed_compute_streams().discard(stream)


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("fast_path", [False, True])
def test_two_layer_weight_correctness_with_late_predictions_and_full_capacity(capture, fast_path):
    torch.npu.set_device(0)
    manager, weights = make_two_layer_runtime()
    manager.offload_config.exclusive_host_fast_path_enabled = fast_path
    box = enable_mailbox(manager)
    pool = manager._exclusive_pool
    routes = [torch.zeros((1, 3), dtype=torch.int32, device="npu") for _ in range(2)]
    predictions = [torch.tensor([[3, 4, 5]], dtype=torch.int32, device="npu") for _ in range(2)]
    scores = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float32, device="npu")
    route_h = torch.empty((1, 3), dtype=torch.int32, pin_memory=True)
    mappings = [torch.tensor([0, 1, 2] + [-1] * 5, dtype=torch.int32, device="npu") for _ in range(2)]
    mapping_h = torch.empty(8, dtype=torch.int32, pin_memory=True)
    outputs = [[torch.empty_like(weight) for weight in layer_weights] for layer_weights in weights]
    addresses = [weight.data_ptr() for layer_weights in weights for weight in layer_weights]
    errors = []
    stream = torch_npu.npu.Stream()
    torch_npu.npu._subscribe_report(stream)
    manager_module.get_subscribed_compute_streams().add(stream)

    def reactive(args):
        try:
            manager._update_weights(args)
        except BaseException as error:
            errors.append(error)

    # Exercise the public manager adapter, including epoch staging/arguments.
    manager.topk_ids_h = route_h
    manager.log2phy_h, manager.log2phy_np = mapping_h, mapping_h.numpy()
    manager._prefetch_state_lock = threading.Lock()
    manager._prefetch_layer_npu_event = {}
    manager._pf_wait_timing = False
    manager._finish_pending_predict = lambda *args: None
    manager._finish_next_layer_predict = lambda *args: None
    manager.offload_config.expert_substitution_enabled = False
    manager._update_exclusive_weights_callback = reactive

    def record():
        with patch.object(manager_module, "_EXTRA_CTX", SimpleNamespace(capturing=capture)):
            for idx, layer in enumerate(manager.moe_layers):
                manager.update_weights(layer, routes[idx], mappings[idx])
                box.publish(1 - idx, predictions[1 - idx], scores, capturing=capture)
                safe = torch.where(routes[idx] >= 0, routes[idx], routes[idx][0, 0]).long().reshape(-1)
                slots = mappings[idx].index_select(0, safe).clamp_min(0).long()
                for weight, output in zip(weights[idx], outputs[idx]):
                    output.copy_(weight.index_select(0, slots))

    try:
        # Deterministically exercise a committed prefetch/hit before stressing
        # late predictions. The captured mapping intentionally remains stale.
        pool.npu_last_needed[1] = {0}
        manager._maintain_exclusive_npu_buffers_background(manager.moe_layers[1], 1)
        manager._synchronize_h2d()
        box.publish(1, predictions[1], scores, capturing=False)
        torch.npu.current_stream().synchronize()
        wait_until(lambda: pool.npu_buffer_stats["prefetched"] > 0)
        manager._exclusive_host_worker.drain()
        manager._synchronize_h2d()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph() if capture else None
        if capture:
            with torch.npu.graph(graph, stream=stream):
                record()
        patterns = [(0,), (6, 7), (0, 1, 2), (5,), (3, 4), (0, 1, 2), (6,), (2, 5, 7)]
        retained, snapshots, expected = [], [], []
        for iteration in range(32):
            ids = [patterns[(iteration + idx * 4) % len(patterns)] for idx in range(2)]
            hosts = [
                [torch.empty(output.shape, dtype=output.dtype, pin_memory=True) for output in row] for row in outputs
            ]
            sources = []
            with torch.npu.stream(stream):
                for idx in range(2):
                    route_source = torch.tensor(
                        [list(ids[idx]) + [-1] * (3 - len(ids[idx]))],
                        dtype=torch.int32,
                        pin_memory=True,
                    )
                    pred_source = torch.tensor(
                        [(list(ids[idx]) + [7, 6, 5])[:3]],
                        dtype=torch.int32,
                        pin_memory=True,
                    )
                    sources.extend((route_source, pred_source))
                    routes[idx].copy_(route_source, non_blocking=True)
                    predictions[idx].copy_(pred_source, non_blocking=True)
                if capture:
                    graph.replay()
                else:
                    record()
                for row, host_row in zip(outputs, hosts):
                    for output, host in zip(row, host_row):
                        host.copy_(output, non_blocking=True)
            retained.append(sources)
            snapshots.append(hosts)
            expected.append(ids)
        stream.synchronize()
        manager._drain_exclusive_host_work()
        assert not errors, errors
        for ids, hosts in zip(expected, snapshots):
            for idx, host_row in enumerate(hosts):
                routed = list(ids[idx]) + [ids[idx][0]] * (3 - len(ids[idx]))
                for field, host in enumerate(host_row):
                    torch.testing.assert_close(
                        host,
                        torch.stack([expert_pattern(idx, eid, field) for eid in routed]),
                    )
        for (idx, slot), eid in pool.resident.items():
            torch.testing.assert_close(
                manager.moe_layers[idx].w13_weight_scale_fp32[slot].cpu(),
                expert_pattern(idx, eid, 2).float(),
            )
        assert pool.npu_buffer_stats["hits"] > 0
        assert pool.npu_buffer_stats["zero_capacity"] > 0
        assert pool.npu_buffer_stats["prefetch_d2h"] == 0
        assert addresses == [weight.data_ptr() for row in weights for weight in row]
    finally:
        manager.close()
        torch_npu.npu._unsubscribe_report(stream)
        manager_module.get_subscribed_compute_streams().discard(stream)


def test_decode_prefill_decode_discards_delayed_publications():
    torch.npu.set_device(0)
    manager, weights = make_two_layer_runtime()
    box = enable_mailbox(manager)
    manager.offload_config.prefill_delta_load = True
    manager.offload_config.prefill_split_gmm = False
    manager.num_device_layers = 1
    manager._prefill_pool_owner = [-1]
    manager._prefill_residency_host = {}
    manager._prefill_d2d_stream = torch_npu.npu.Stream()
    names = ("_prefill_w13", "_prefill_w2", "_prefill_w13_scale", "_prefill_w2_scale")
    for name in names:
        setattr(manager, name, [torch.empty((8, 32, 32), dtype=torch.uint8, device="npu")])
    manager._prefill_w13_scale_fp32 = [torch.empty((8, 32, 32), dtype=torch.float32, device="npu")]
    for name in ("_prefill_w13_offset", "_prefill_w2_offset", "_prefill_w13_scale_bias", "_prefill_w2_scale_bias"):
        setattr(manager, name, [])
    mapping = torch.tensor([0, 1, 2] + [-1] * 5, dtype=torch.int32, device="npu")
    layer = manager.moe_layers[0]

    def decode(ids):
        mapping_h = mapping.cpu().pin_memory()
        route_h = torch.tensor([ids], dtype=torch.int32, pin_memory=True)
        epoch_h = box.stage_demand(0, capturing=False)
        manager._update_weights(
            (route_h, mapping_h.numpy(), layer, 0, None, False, False, None, None, epoch_h),
        )
        mapping.copy_(mapping_h)
        return mapping_h

    try:
        decode([0])
        manager._exclusive_host_worker.drain()
        manager._synchronize_h2d()
        ids = torch.tensor([[6, 7, 5]], dtype=torch.int32, device="npu")
        scores = torch.ones((1, 3), dtype=torch.float32, device="npu")
        # Hold Python dispatch across the transition, including a native
        # snapshot that may already have returned. It must remain invalid
        # after resume; the producer is deliberately NOT acknowledged.
        with box._lifecycle:
            box.publish(0, ids, scores, capturing=False)
            torch.npu.current_stream().synchronize()
            manager._prefill_load_layer(0, mapping)
            received = box.stats["received"]
        time.sleep(0.03)
        assert box.stats["received"] == received
        for offset, name in enumerate(names):
            torch.testing.assert_close(
                getattr(manager, name)[0].cpu(),
                torch.stack([expert_pattern(0, eid, offset) for eid in range(8)]),
            )
        mapping_h = decode([0, 1, 2])
        manager._drain_exclusive_host_work()
        for field, weight in enumerate(weights[0]):
            actual = weight.index_select(0, mapping_h[:3].to("npu").long()).cpu()
            torch.testing.assert_close(
                actual,
                torch.stack([expert_pattern(0, eid, field) for eid in range(3)]),
            )
    finally:
        manager.close()
