"""Dynamic per-layer NPU roles and delayed DMA, without torch/NPU."""

import importlib.util
import random
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location(
    "host_prefetch_helpers", Path(__file__).with_name("test_exclusive_host_prefetch.py")
)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
ExclusiveExpertPool = helpers.ExclusiveExpertPool
bundle, method = helpers.bundle, helpers.method


class Array:
    def __init__(self, values):
        self.values = list(values)

    def tolist(self):
        return self.values.copy()

    def reshape(self, *_):
        return self

    def __getitem__(self, key):
        return self.values[key]

    def __setitem__(self, key, value):
        if isinstance(key, slice) and isinstance(value, int):
            self.values[key] = [value] * len(self.values[key])
        else:
            self.values[key] = value


class NpuBufferTests(unittest.TestCase):
    enqueue = helpers.HostPrefetchTests.enqueue
    sync = helpers.HostPrefetchTests.sync
    backup = helpers.HostPrefetchTests.backup

    def setUp(self):
        helpers.HostPrefetchTests.setUp(self)
        self.pool.configure_npu_buffers(0.67, lambda template: bundle(0))
        self.addresses = self.allocations()
        self.published = {idx: self.owners(idx) for idx in range(2)}
        self.waits = 0

    def allocations(self):
        bundles = (
            list(self.pool.host.values())
            + list(self.pool.spares.values())
            + list(self.pool.shadows.values())
            + [b for values in self.pool.shadow_free.values() for b in values]
            + [b for values in self.pool.npu_host_free.values() for b in values]
        )
        ids = [id(t) for b in bundles for t in b.values()]
        self.assertEqual(len(ids), len(set(ids)))
        return set(ids)

    def owners(self, idx):
        return {slot: eid for (layer, slot), eid in self.pool.resident.items() if layer == idx}

    def prepare(self, plan, layer=0):
        tasks = []
        for step in plan:
            device = self.device[layer, step.slot]
            if step.download:
                tasks.extend((step.destination[name], device[name], "d2h") for name in device)
            tasks.extend((device[name], step.source[name], "h2d") for name in device)
        return tasks

    def drain(self, stream=None):
        self.waits += 1
        self.sync()
        self.pool.complete_npu_dma()

    def prefetch(self, loads, layer=0):
        return self.pool.prefetch_npu_batch(
            layer, loads, lambda plan: self.prepare(plan, layer), self.enqueue, self.drain
        )

    def exchange(self, layer, loads):
        return self.pool.swap_batch(layer, loads, lambda plan: self.prepare(plan, layer), self.enqueue, self.drain)

    def refill_enqueue(self, layer, plan):
        self.enqueue([(b[name], self.device[layer, slot][name], "refill") for slot, eid, b in plan for name in b])

    def reactive(self, needed, layer=0, policy=None):
        values = [-1] * 8
        for slot, eid in self.published[layer].items():
            values[eid] = slot
        mapping = Array(values)
        transport_type = type("TorchCopyH2DTransport", (), {})
        manager = SimpleNamespace(
            offload_config=SimpleNamespace(experts_pruning_enabled=False, exclusive_host_prefetch_enabled=True),
            _stats=None,
            _debug=False,
            _prefetch_trace=Mock(),
            _cpu_prefetch_dispatcher=None,
            cache_policy=policy,
            num_total_experts=8,
            _exclusive_pool=self.pool,
            load_stream=object(),
            _refresh_device_prefetch_priority=Mock(),
            _record_cache_stats=Mock(),
            _load_expert_weights_into_slots=lambda obj, idx, loads: self.exchange(idx, loads),
            _get_h2d_transport=lambda: transport_type(),
            _synchronize_h2d=self.drain,
            _exclusive_resources_ready=lambda resources: True,
            _wait_exclusive_needed=lambda idx, needed: self.drain() if any(
                layer == idx and self.pool.resident.get((layer, slot)) in needed
                for layer, slot in self.pool.npu_pending_slots) else None,
            _enqueue_exclusive_npu_transfer=lambda obj, idx, direction, plan: self.refill_enqueue(idx, plan),
        )
        maintain = method("_maintain_exclusive_npu_buffers", CopyDirection=SimpleNamespace(D2H="d2h"))
        manager._maintain_exclusive_npu_buffers = lambda obj, idx: maintain(manager, obj, idx)
        update = method(
            "_update_weights",
            torch_npu=SimpleNamespace(npu=SimpleNamespace(stream=lambda _: nullcontext())),
            CpuPrefetchPhase=Mock(),
        )
        name = "vllm_ascend.expert_offload.h2d_transfer"
        with patch.dict(sys.modules, {name: SimpleNamespace(TorchCopyH2DTransport=transport_type)}):
            update(manager, (Array(sorted(needed)), mapping, object(), layer, None, False))
        self.published[layer] = {slot: eid for eid, slot in enumerate(mapping.values) if slot >= 0}
        self.assertEqual(self.published[layer], self.owners(layer))
        for eid in needed:
            self.assertGreaterEqual(mapping[eid], 0)
            for name, tensor in self.device[layer, mapping[eid]].items():
                self.assertEqual(tensor.value, bundle(eid)[name].value)
        self.assertLessEqual(
            len(self.pool.npu_empty[layer]) + len(self.pool.npu_buffers[layer]), self.pool.npu_buffer_capacity(layer)
        )

    def check(self):
        self.assertEqual(self.allocations(), self.addresses)
        for layer in range(2):
            owners = self.owners(layer)
            self.assertEqual(set(owners) | self.pool.npu_empty[layer], set(range(3)))
            self.assertFalse(set(owners) & self.pool.npu_empty[layer])
            for eid in range(8):
                self.assertTrue(eid in owners.values() or (layer, eid) in self.pool.host)
                if eid in owners.values() and (layer, eid) in self.pool.host:
                    self.assertIn(eid, self.pool.npu_buffers[layer].values())
            self.assertEqual(
                sum(idx == layer for idx, _ in self.pool.shadows) + len(self.pool.shadow_free.get(layer, ())),
                self.cache_experts,
            )
        for key, b in list(self.pool.host.items()) + list(self.pool.shadows.items()):
            for name, t in b.items():
                self.assertEqual(t.value, bundle(key[1])[name].value)
        for key, eid in self.pool.resident.items():
            for name, t in self.device[key].items():
                self.assertEqual(t.value, bundle(eid)[name].value)
        for layer, eid in self.pool.shadows:
            self.assertIn(eid, self.owners(layer).values())

    def test_limits_are_per_layer_with_fixed_host_spill(self):
        self.assertEqual(self.pool.npu_buffer_limits, {0: 2, 1: 2})
        self.assertEqual(self.pool.npu_host_capacity_bytes, 4 * 6 * 4)
        self.assertFalse(any(self.pool.npu_empty.values()))
        pool = ExclusiveExpertPool()
        for idx, slots in enumerate((3, 7)):
            pool.add_layer(idx, [bundle(eid) for eid in range(10)], list(range(slots)) + [-1] * (10 - slots))
        pool.configure_npu_buffers(0.5, lambda template: bundle(0))
        self.assertEqual(pool.npu_buffer_limits, {0: 1, 1: 3})

    def test_prefetch_never_evicts_a_resident(self):
        before = dict(self.pool.resident)
        with self.assertRaisesRegex(ValueError, "empty buffers"):
            self.prefetch([(2, 7)])
        self.assertEqual(before, self.pool.resident)
        self.assertFalse(self.queue)

    def test_maintenance_is_async_and_protects_actual_gmm_slots(self):
        self.reactive({0})
        self.assertEqual(self.waits, 0)
        self.assertEqual(self.pool.npu_empty[0], {1, 2})
        self.assertEqual(self.pool.npu_pending_downloads, {(0, 1), (0, 2)})
        self.assertEqual(self.owners(0), {0: 0})
        self.assertTrue(self.queue)
        self.drain()
        self.check()

    def test_prefetch_is_h2d_only_and_hit_promotes_in_place(self):
        self.reactive({0})
        self.drain()
        self.submissions.clear()
        source = self.pool.host[0, 7]
        self.prefetch([(2, 7)])
        self.assertIs(self.pool.host[0, 7], source)
        self.assertEqual(self.waits, 1)
        self.reactive({0, 7})
        self.assertEqual(self.pool.npu_buffer_stats["hits"], 1)
        self.assertEqual(self.pool.npu_buffer_stats["prefetch_d2h"], 0)
        self.assertEqual(self.submissions, ["h2d"] * 6)
        self.assertEqual(self.owners(0), {0: 0, 2: 7})
        self.assertEqual(self.pool.npu_empty[0], {1})
        self.assertNotIn((0, 7), self.pool.host)
        self.check()

    def test_wrong_prediction_discards_without_download_or_wait(self):
        self.reactive({0})
        self.prefetch([(1, 6), (2, 7)])
        downloads = self.pool.npu_buffer_stats["refill_d2h"]
        self.reactive({0})
        self.assertEqual(self.pool.npu_buffer_stats["refill_d2h"], downloads)
        self.assertEqual(self.pool.npu_buffer_stats["reclaimed"], 2)
        self.assertEqual(self.pool.npu_pending_slots, {(0, 1), (0, 2)})
        self.assertEqual(self.waits, 0)
        self.prefetch([(1, 4), (2, 5)])
        self.reactive({4, 5})
        self.drain()
        self.check()

    def test_full_actual_demand_recovers_wrong_prediction_and_all_slots(self):
        self.reactive({0})
        self.prefetch([(1, 6), (2, 7)])
        self.reactive({0, 1, 2})
        self.assertEqual(set(self.owners(0).values()), {0, 1, 2})
        self.assertEqual(self.pool.npu_buffer_capacity(0), 0)
        self.assertFalse(self.pool.npu_empty[0])
        self.assertFalse(self.pool.npu_buffers[0])
        self.check()

    def test_capacity_regrows_after_a_full_demand_window(self):
        self.reactive({0, 1, 2})
        self.reactive({0})
        self.assertEqual(len(self.pool.npu_empty[0]), 2)
        self.prefetch([(1, 6), (2, 7)])
        self.reactive({6, 7})
        self.drain()
        self.check()

    def test_layer_buffers_never_borrow_another_layers_slots(self):
        self.reactive({0})
        self.reactive({0, 1, 2}, 1)
        self.assertEqual(self.pool.npu_empty[0], {1, 2})
        with self.assertRaises(ValueError):
            self.prefetch([(2, 7)], 1)

    def test_refill_uses_host_backup_without_copy_and_preserves_cache_size(self):
        self.backup(0, [1, 2])
        self.reactive({0})
        self.assertEqual(self.pool.npu_buffer_stats["refill_d2h"], 0)
        self.assertEqual(self.pool.npu_buffer_stats["refill_cached"], 2)
        self.drain()
        self.check()

    def test_refill_rejects_actual_demand_victims(self):
        self.reactive({0, 1})
        with self.assertRaises(ValueError):
            self.pool.maintain_npu_buffers(0, [0], lambda x: x, self.enqueue, self.drain)

    def test_unknown_device_mapping_is_rejected(self):
        self.reactive({0})
        self.prefetch([(2, 7)])
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            self.pool.reconcile_npu_demand(0, {0: 5}, {0})

    def test_duplicate_prefetch_slots_or_experts_are_rejected(self):
        self.reactive({0})
        for loads in ([(1, 6), (1, 7)], [(1, 6), (2, 6)]):
            with self.subTest(loads=loads), self.assertRaises(ValueError):
                self.prefetch(loads)

    def test_partial_upload_failure_poisons_without_publishing(self):
        self.reactive({0})
        before = dict(self.pool.resident)

        def fail(tasks):
            self.enqueue(tasks[:3])
            raise RuntimeError("DMA")

        with self.assertRaisesRegex(RuntimeError, "DMA"):
            self.pool.prefetch_npu_batch(0, [(2, 7)], self.prepare, fail, self.drain)
        self.assertTrue(self.pool.failed)
        self.assertEqual(self.pool.resident, before)
        self.assertFalse(self.pool.npu_buffers[0])
        self.assertFalse(self.queue)

    def test_partial_refill_failure_poisons_without_retiring_owners(self):
        before = dict(self.pool.resident)

        def fail(plan):
            self.refill_enqueue(0, plan[:1])
            raise RuntimeError("DMA")

        with self.assertRaisesRegex(RuntimeError, "DMA"):
            self.pool.maintain_npu_buffers(0, [1, 2], lambda x: x, fail, self.drain)
        self.assertTrue(self.pool.failed)
        self.assertEqual(self.pool.resident, before)
        self.assertFalse(self.pool.npu_empty[0])
        self.assertFalse(self.queue)

    def test_prepare_failure_leaves_the_pool_usable(self):
        with self.assertRaisesRegex(RuntimeError, "prepare"):
            self.pool.maintain_npu_buffers(0, [2], Mock(side_effect=RuntimeError("prepare")), self.enqueue, self.drain)
        self.assertFalse(self.pool.failed)
        self.check()

    def test_download_only_completion_failure_poisoning(self):
        self.reactive({0})
        self.assertFalse(self.pool.npu_pending_slots)
        stream = object()
        manager = SimpleNamespace(
            _exclusive_pool=self.pool,
            load_stream=stream,
            _exclusive_transfer_stream=lambda _: stream,
            _get_h2d_transport=lambda: SimpleNamespace(synchronize=Mock(side_effect=RuntimeError("DMA"))),
        )
        with self.assertRaisesRegex(RuntimeError, "DMA"):
            method("_synchronize_h2d", CopyDirection=SimpleNamespace(D2H="d2h", H2D="h2d"))(manager)
        self.assertTrue(self.pool.failed)

    def test_empty_slots_precede_policy_victims_on_reactive_miss(self):
        self.reactive({0})
        policy = SimpleNamespace(observe=lambda *args, **kwargs: {0, 7}, choose_victims=Mock(return_value=[]))
        self.reactive({0, 7}, policy=policy)
        policy.choose_victims.assert_not_called()
        self.drain()
        self.check()

    def test_random_prefetch_refill_and_routes_keep_fixed_storage(self):
        rng = random.Random(812)
        for iteration in range(300):
            layer = iteration % 2
            if iteration % 3 == 0:
                residents = list(self.owners(layer).values())
                self.backup(layer, rng.sample(residents, min(1, len(residents))))
            empty = sorted(self.pool.npu_empty[layer])
            cold = [eid for idx, eid in self.pool.host if idx == layer and eid not in self.owners(layer).values()]
            count = min(
                len(empty),
                len(cold),
                rng.randrange(3),
                self.pool.npu_buffer_capacity(layer) - len(self.pool.npu_buffers[layer]),
            )
            self.prefetch(list(zip(rng.sample(empty, count), rng.sample(cold, count))), layer)
            self.reactive(set(rng.sample(range(8), rng.randrange(1, 4))), layer)
            self.drain()
            self.check()
        self.assertGreater(self.pool.npu_buffer_stats["zero_capacity"], 0)
        self.assertGreater(self.pool.npu_buffer_stats["hits"], 0)
        self.assertEqual(self.pool.npu_buffer_stats["prefetch_d2h"], 0)

    def test_selector_respects_slack_scores_and_full_capacity_zero(self):
        selector = method("_select_exclusive_npu_prefetch")
        manager = SimpleNamespace(
            _exclusive_pool=self.pool,
            _exclusive_resources_ready=lambda resources: True,
            topk=3,
            num_total_experts=8,
            offload_config=SimpleNamespace(exclusive_host_prefetch_num=3),
            cache_policy=None,
        )
        self.reactive({0, 1})
        loads = selector(manager, 0, Array([[3, 7, 6]]), Array([[0.2, 0.9, 0.5]]))
        self.assertEqual(loads, [(2, 7)])
        self.reactive({0, 1, 2})
        self.assertEqual(selector(manager, 0, Array([[7]]), Array([[1.0]])), [])

    def test_cache_only_with_npu_buffers_initializes_shared_prediction_once(self):
        torch = Mock()
        manager = SimpleNamespace(
            _exclusive_pool=self.pool,
            offload_config=SimpleNamespace(exclusive_host_prefetch_enabled=True, exclusive_host_prefetch_d2h=False),
            register_gate_weights=Mock(),
            _exclusive_prediction_buffers={},
            offload_threshold=3,
            topk=2,
        )
        model = object()
        method("_init_exclusive_host_prefetch", torch=torch)(manager, model, 2)
        manager.register_gate_weights.assert_called_once_with(model)
        self.assertEqual(set(manager._exclusive_prediction_buffers), {1})
        self.assertEqual(torch.empty.call_count, 2)
        self.assertEqual(manager.offload_threshold, 3)

    def test_npu_callback_without_early_d2h_never_launches_host_backup(self):
        manager = SimpleNamespace(
            _exclusive_pool=self.pool,
            moe_layers=[object(), object()],
            load_stream=object(),
            offload_config=SimpleNamespace(exclusive_host_prefetch_d2h=False, cache_stats_log_interval=100),
            _select_exclusive_prefetch_victims=Mock(),
            _select_exclusive_npu_prefetch=Mock(return_value=[(2, 7)]),
            _exclusive_swap_batch=Mock(),
            _retire_exclusive_transfers=Mock(),
            _synchronize_h2d=Mock(),
        )
        prefetch = method(
            "_exclusive_host_prefetch",
            torch=SimpleNamespace(inference_mode=nullcontext),
            torch_npu=SimpleNamespace(npu=SimpleNamespace(stream=lambda _: nullcontext())),
            logger=Mock(),
        )
        prefetch(manager, (1, object(), object()))
        manager._select_exclusive_prefetch_victims.assert_not_called()
        manager._exclusive_swap_batch.assert_called_once_with(manager.moe_layers[1], 1, [(2, 7)], prefetch=True)
        manager._synchronize_h2d.assert_not_called()

    def test_prefill_uses_ordered_owners_instead_of_stale_device_mapping(self):
        self.reactive({0, 1})
        self.prefetch([(2, 7)])
        observed = []

        def build(layer, slot, residency):
            observed.append(residency.values)
            return [], 0, 0, 0

        transport = SimpleNamespace(copy_batch=Mock())
        manager = SimpleNamespace(
            _exclusive_pool=self.pool,
            num_device_layers=1,
            num_total_experts=8,
            _prefill_w13=[SimpleNamespace(dtype="uint8")],
            offload_config=SimpleNamespace(prefill_delta_load=True, prefill_split_gmm=False),
            _debug=False,
            _prefill_pool_owner=[-1],
            _prefill_residency_host={},
            _synchronize_h2d=self.drain,
            _build_prefill_load_tasks=build,
            load_stream=object(),
            _get_h2d_transport=lambda: transport,
            _refresh_prefill_fp32_scale=Mock(),
        )
        load = method(
            "_prefill_load_layer",
            torch=SimpleNamespace(int8="int8", int32="int32", tensor=lambda values, **kwargs: Array(values)),
            torch_npu=SimpleNamespace(npu=SimpleNamespace(stream=lambda _: nullcontext())),
            CopyDirection=SimpleNamespace(D2D="d2d"),
        )
        stale = Mock()
        load(manager, 0, stale)
        stale.detach.assert_not_called()
        self.assertEqual(observed, [[0, 1, -1, -1, -1, -1, -1, 2]])
        self.assertFalse(self.pool.npu_pending_slots)
        self.check()

    def test_policy_reactive_plan_uses_empty_slots_before_one_resident_victim(self):
        self.reactive({0})
        observed = []

        def choose(idx, owners, protected, count):
            observed.append((idx, owners.copy(), protected.copy(), count))
            return [eid for slot, eid in sorted(owners.items(), reverse=True) if eid not in protected][:count]

        policy = SimpleNamespace(observe=lambda *args, **kwargs: {4, 5, 6}, choose_victims=Mock(side_effect=choose))
        self.reactive({4, 5, 6}, policy=policy)
        self.assertEqual(observed, [(0, {0: 0}, {4, 5, 6}, 1)])
        self.check()

    def test_early_backup_ignores_speculative_copies_with_retained_host_sources(self):
        self.reactive({0})
        self.prefetch([(2, 7)])
        before = len(self.queue)
        self.backup(0, [7])
        self.assertEqual(len(self.queue), before)
        self.reactive({0})
        self.drain()
        self.check()

    def test_download_only_prefill_transition_drains_spill_before_host_reads(self):
        self.reactive({0})
        observed = []
        manager = SimpleNamespace(
            _exclusive_pool=self.pool,
            num_device_layers=1,
            num_total_experts=8,
            _prefill_w13=[SimpleNamespace(dtype="uint8")],
            offload_config=SimpleNamespace(prefill_delta_load=True, prefill_split_gmm=False),
            _debug=False,
            _prefill_pool_owner=[-1],
            _prefill_residency_host={},
            _synchronize_h2d=self.drain,
            _build_prefill_load_tasks=lambda idx, slot, residency: (observed.append(residency.values) or [], 0, 0, 0),
            load_stream=object(),
            _get_h2d_transport=lambda: SimpleNamespace(copy_batch=Mock()),
            _refresh_prefill_fp32_scale=Mock(),
        )
        load = method(
            "_prefill_load_layer",
            torch=SimpleNamespace(int8="int8", int32="int32", tensor=lambda values, **kwargs: Array(values)),
            torch_npu=SimpleNamespace(npu=SimpleNamespace(stream=lambda _: nullcontext())),
            CopyDirection=SimpleNamespace(D2D="d2d"),
        )
        load(manager, 0, Mock())
        self.assertEqual(observed, [[0, -1, -1, -1, -1, -1, -1, -1]])
        self.assertFalse(self.pool.npu_pending_downloads)
        self.check()

    def test_fixed_spill_also_supports_disabled_host_shadow_cache(self):
        self.pool = ExclusiveExpertPool()
        for layer in range(2):
            self.pool.add_layer(
                layer,
                [None] * 3 + [bundle(eid) for eid in range(3, 8)],
                [0, 1, 2] + [-1] * 5,
                allocate_spare=lambda template: bundle(0),
            )
        self.pool.configure_npu_buffers(0.67, lambda template: bundle(0))
        self.cache_experts = 0
        self.addresses = self.allocations()
        self.published = {idx: self.owners(idx) for idx in range(2)}
        self.reactive({0})
        self.prefetch([(1, 6), (2, 7)])
        self.reactive({6, 7})
        self.reactive({0, 1, 2})
        self.reactive({2})
        self.drain()
        self.check()


class TransferQueueTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/expert_offload/exclusive_transfer.py"
        spec = importlib.util.spec_from_file_location("transfer_queue", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.Fence = module.ExclusiveTransferFence
        self.Queue = module.ExclusiveTransferQueue

    def test_slot_and_host_read_leases_survive_direction_changes(self):
        calls = []

        def submit(direction, dependencies, operation):
            operation()
            fence = Mock(completed=False)
            calls.append((direction, dependencies, fence))
            return fence

        queue = self.Queue(submit)
        first = queue.enqueue("d2h", ("slot-a", "host-a"), lambda: None)
        second = queue.enqueue("h2d", ("slot-a", "host-b"), lambda: None)
        queue.enqueue("d2h", ("slot-c", "host-b"), lambda: None)
        self.assertEqual(calls[1][1], (first,))
        self.assertEqual(calls[2][1], (second,))
        queue.enqueue("h2d", ("slot-d", "host-a"), lambda: None)
        self.assertEqual(calls[3][1], (first,))
        queue.enqueue("h2d", ("slot-e", "host-e"), lambda: None)
        self.assertEqual(calls[4][1], ())

    def test_same_stream_skips_wait_and_other_stream_waits_on_event(self):
        first, other, event = Mock(), Mock(), Mock()
        fence = self.Fence(first, event)
        fence.wait_on(first)
        first.wait_event.assert_not_called()
        fence.wait_on(other)
        other.wait_event.assert_called_once_with(event)
        fence.synchronize()
        fence.synchronize()
        event.synchronize.assert_called_once()
        fence.wait_on(other)
        self.assertEqual(other.wait_event.call_count, 1)

    def test_draining_retires_leases_and_does_not_grow_storage(self):
        queue = self.Queue(lambda *args: self.Fence(object(), Mock()))
        for _ in range(100):
            queue.enqueue("h2d", ("slot", "host"), lambda: None)
        self.assertEqual(len(queue.leases), 2)
        fence = queue.leases["slot"]
        queue.complete()
        self.assertTrue(fence.completed)
        self.assertFalse(queue.leases)

    def test_submission_failure_preserves_previous_dependencies(self):
        submit = Mock(return_value=Mock(completed=False))
        queue = self.Queue(submit)
        fence = queue.enqueue("d2h", ("slot",), lambda: None)
        submit.side_effect = RuntimeError("DMA")
        with self.assertRaises(RuntimeError):
            queue.enqueue("h2d", ("slot",), lambda: None)
        self.assertIs(queue.leases["slot"], fence)

    def test_future_direction_streams_are_both_drained_before_retiring_leases(self):
        first, second = object(), object()
        transport = SimpleNamespace(synchronize=Mock())
        pool = SimpleNamespace(
            npu_buffer_limits={0: 1},
            npu_pending_slots={(0, 0)},
            npu_pending_downloads={(0, 1)},
            complete_npu_dma=Mock(),
        )
        queue = SimpleNamespace(complete=Mock())
        manager = SimpleNamespace(
            load_stream=first,
            _exclusive_pool=pool,
            _exclusive_transfers=queue,
            _get_h2d_transport=lambda: transport,
            _exclusive_transfer_stream=lambda direction: second if direction == "d2h" else first,
        )
        method("_synchronize_h2d", CopyDirection=SimpleNamespace(D2H="d2h", H2D="h2d"))(manager)
        self.assertEqual([call.args[0] for call in transport.synchronize.call_args_list], [first, second])
        pool.complete_npu_dma.assert_called_once()
        queue.complete.assert_called_once()


if __name__ == "__main__":
    unittest.main()
