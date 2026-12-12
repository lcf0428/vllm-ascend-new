"""Adversarial dual-stream DMA schedules using the real manager orchestration."""

import ast
import importlib.util
import random
import sys
import unittest
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from enum import Enum
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Direction(str, Enum):
    H2D = "h2d"
    D2H = "d2h"


class DelayedEvent:
    def __init__(self, engine):
        self.engine = engine
        self.done = False
        self.failure = False

    def query(self):
        if self.failure:
            raise RuntimeError("DMA event failure")
        return self.done

    def synchronize(self):
        self.engine.event_synchronizations.append(self)
        if self.failure:
            raise RuntimeError("DMA event failure")
        self.engine.until(lambda: self.done)


class DelayedStream:
    def __init__(self, engine, name):
        self.engine, self.name = engine, name
        self.queue = []
        self.blocked = False

    def wait_event(self, event):
        self.queue.append(("wait", event))

    def record_event(self, event):
        self.queue.append(("record", event))


class DelayedEngine:
    def __init__(self):
        self.h2d = DelayedStream(self, "h2d")
        self.d2h = DelayedStream(self, "d2h")
        self.current = self.h2d
        self.synchronizations = []
        self.event_synchronizations = []
        self.executed = []
        self.fail_after = None
        self.submitted = 0

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def copy_batch(self, tasks):
        for task in tasks:
            if self.submitted == self.fail_after:
                raise RuntimeError("partial DMA submission")
            self.submitted += 1
            self.current.queue.append(("copy", task))

    def step(self):
        progressed = False
        # Try H2D first to expose missing cross-stream dependencies.
        for stream in (self.h2d, self.d2h):
            if stream.blocked or not stream.queue:
                continue
            kind, obj = stream.queue[0]
            if kind == "wait" and not obj.done:
                continue
            stream.queue.pop(0)
            if kind == "copy":
                obj.destination.copy_(obj.source)
                self.executed.append(stream.name)
            elif kind == "record":
                obj.done = True
            elif kind == "call":
                obj()
            progressed = True
        return progressed

    def until(self, done):
        while not done():
            if not self.step():
                raise RuntimeError("wait reached a deliberately blocked DMA")

    def drain(self):
        self.until(lambda: not self.h2d.queue and not self.d2h.queue)

    def synchronize(self, stream):
        self.synchronizations.append(stream.name)
        self.until(lambda: not stream.queue)


class DualStreamTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        helpers = load_module("npu_helpers", Path(__file__).with_name("test_exclusive_npu_buffer.py"))
        self.bundle, self.Array = helpers.bundle, helpers.Array
        self.pool = helpers.ExclusiveExpertPool()
        self.device = {}
        for idx in range(2):
            self.pool.add_layer(
                idx,
                [None] * 3 + [self.bundle(eid) for eid in range(3, 8)],
                [0, 1, 2] + [-1] * 5,
                allocate_spare=lambda _: self.bundle(0),
            )
            self.device.update({(idx, slot): self.bundle(slot) for slot in range(3)})
        self.pool.configure_shadow_cache(2, lambda _: self.bundle(0))
        self.pool.configure_npu_buffers(0.67, lambda _: self.bundle(0))
        self.engine = DelayedEngine()
        self.scales = set()
        self.published = {idx: {slot: slot for slot in range(3)} for idx in range(2)}
        transfer = load_module("exclusive_transfer_test", root / "vllm_ascend/expert_offload/exclusive_transfer.py")
        npu = SimpleNamespace(stream=self.engine.stream, Event=lambda: DelayedEvent(self.engine))
        namespace = dict(
            torch_npu=SimpleNamespace(npu=npu),
            CopyDirection=Direction,
            H2DCopyTask=lambda source, destination, nbytes, **kw: SimpleNamespace(
                source=source, destination=destination, nbytes=nbytes, **kw
            ),
            ExclusiveTransferFence=transfer.ExclusiveTransferFence,
            ExclusiveTransferQueue=transfer.ExclusiveTransferQueue,
            OrderedDict=OrderedDict,
            EXCLUSIVE_COPY_TASK_VARIANTS=4,
            CpuPrefetchPhase=Mock(),
            logger=Mock(),
            torch=SimpleNamespace(inference_mode=nullcontext),
        )
        names = {
            "_cached_expert_h2d_task",
            "_cached_exclusive_d2h_tasks",
            "_exclusive_transfer_stream",
            "_submit_exclusive_transfer",
            "_exclusive_resources_ready",
            "_enqueue_exclusive_npu_transfer",
            "_retire_exclusive_transfers",
            "_wait_exclusive_fences",
            "_wait_exclusive_needed",
            "_maintain_exclusive_npu_buffers",
            "_exclusive_swap_batch",
            "_select_exclusive_npu_prefetch",
            "_select_exclusive_prefetch_victims",
            "_exclusive_host_prefetch",
            "_synchronize_h2d",
            "_update_weights",
        }
        tree = ast.parse((root / "vllm_ascend/expert_offload/expert_offload_manager.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ExpertOffloadManager")
        functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *functions],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), "<real-manager>", "exec"), namespace)
        self.manager = SimpleNamespace(
            _exclusive_pool=self.pool,
            load_stream=self.engine.h2d,
            _exclusive_d2h_stream=self.engine.d2h,
            offload_config=SimpleNamespace(
                experts_pruning_enabled=False,
                exclusive_host_prefetch_enabled=True,
                exclusive_host_prefetch_d2h=False,
                exclusive_host_prefetch_num=2,
                cache_stats_log_interval=10000,
            ),
            _stats=None,
            _debug=False,
            _prefetch_trace=Mock(),
            _cpu_prefetch_dispatcher=None,
            cache_policy=None,
            num_total_experts=8,
            topk=3,
            moe_layers=[object(), object()],
            _get_h2d_transport=lambda: self.engine,
            _build_expert_h2d_tasks=self.build,
            _refresh_expert_fp32_scale=lambda layer, slot: self.engine.current.queue.append(
                ("call", lambda: self.scales.add((layer, slot)))
            ),
        )
        for name in names:
            setattr(self.manager, name, MethodType(namespace[name], self.manager))
        self.manager._load_expert_weights_into_slots = self.manager._exclusive_swap_batch
        self.allocations = self.allocation_ids()

    def build(self, layer, idx, eid, slot, host_bundle):
        return [
            SimpleNamespace(source=tensor, destination=self.device[idx, slot][name], nbytes=4, name=name)
            for name, tensor in host_bundle.items()
        ]

    def allocation_ids(self):
        bundles = (
            list(self.pool.host.values())
            + list(self.pool.shadows.values())
            + list(self.pool.spares.values())
            + [b for values in self.pool.shadow_free.values() for b in values]
            + [b for values in self.pool.npu_host_free.values() for b in values]
        )
        ids = [id(t) for b in bundles for t in b.values()]
        self.assertEqual(len(ids), len(set(ids)))
        return set(ids)

    def check_bundle(self, actual, eid):
        for name, tensor in actual.items():
            self.assertEqual(tensor.value, self.bundle(eid)[name].value)

    def submit(self, direction, slot, host, eid=3, idx=0):
        return self.manager._enqueue_exclusive_npu_transfer(
            self.manager.moe_layers[idx], idx, direction, [(slot, eid, host)]
        )[0]

    def reactive(self, needed, idx=0):
        values = [-1] * 8
        for slot, eid in self.published[idx].items():
            values[eid] = slot
        mapping = self.Array(values)
        name = "vllm_ascend.expert_offload.h2d_transfer"
        with patch.dict(sys.modules, {name: SimpleNamespace(TorchCopyH2DTransport=DelayedEngine)}):
            self.manager._update_weights(
                (self.Array(sorted(needed)), mapping, self.manager.moe_layers[idx], idx, None, False)
            )
        self.published[idx] = {slot: eid for eid, slot in enumerate(mapping.values) if slot >= 0}
        for eid in needed:
            self.assertGreaterEqual(mapping[eid], 0)
            self.check_bundle(self.device[idx, mapping[eid]], eid)
        self.assertLessEqual(
            len(self.pool.npu_empty[idx]) + len(self.pool.npu_buffers[idx]), self.pool.npu_buffer_capacity(idx)
        )

    def test_independent_h2d_completes_while_d2h_is_blocked(self):
        self.engine.d2h.blocked = True
        download = self.submit(Direction.D2H, 2, self.pool.npu_host_free[0][0], eid=2)
        upload = self.submit(Direction.H2D, 1, self.pool.host[0, 3])
        self.manager._wait_exclusive_fences([upload])
        self.check_bundle(self.device[0, 1], 3)
        self.assertFalse(download.completed)
        self.assertIn((0, 2), self.pool.npu_pending_downloads)
        self.assertNotIn((0, 1), self.pool.npu_pending_slots)
        self.assertFalse(self.engine.synchronizations)
        self.assertIn((self.manager.moe_layers[0], 1), self.scales)

    def test_slot_overwrite_waits_for_its_d2h(self):
        destination = self.pool.npu_host_free[0][0]
        self.submit(Direction.D2H, 2, destination, eid=2)
        upload = self.submit(Direction.H2D, 2, self.pool.host[0, 7], eid=7)
        upload.synchronize()
        self.check_bundle(destination, 2)
        self.check_bundle(self.device[0, 2], 7)
        self.assertEqual(self.engine.executed[:6], ["d2h"] * 6)

    def test_host_source_cannot_be_overwritten_until_h2d_finishes(self):
        host = self.pool.host[0, 3]
        self.engine.h2d.blocked = True
        self.submit(Direction.H2D, 0, host)
        download = self.submit(Direction.D2H, 1, host, eid=1)
        self.assertFalse(self.engine.step())
        self.check_bundle(host, 3)
        self.engine.h2d.blocked = False
        download.synchronize()
        self.check_bundle(self.device[0, 0], 3)
        self.check_bundle(host, 1)

    def test_h2d_waits_for_its_host_source_writer(self):
        host = self.pool.npu_host_free[0][0]
        self.submit(Direction.D2H, 2, host, eid=2)
        upload = self.submit(Direction.H2D, 0, host, eid=2)
        upload.synchronize()
        self.check_bundle(self.device[0, 0], 2)

    def test_prefetch_skips_empty_slots_still_being_downloaded(self):
        self.engine.d2h.blocked = True
        self.reactive({0})
        self.assertEqual(self.pool.npu_empty[0], {1, 2})
        self.manager._exclusive_host_prefetch((0, self.Array([[6, 7]]), self.Array([[1.0, 0.9]])))
        self.assertFalse(self.engine.h2d.queue)
        self.assertEqual(self.pool.npu_buffer_stats["prefetched"], 0)
        self.engine.d2h.blocked = False
        self.engine.drain()
        self.manager._exclusive_host_prefetch((0, self.Array([[6, 7]]), self.Array([[1.0, 0.9]])))
        self.assertEqual(self.pool.npu_buffer_stats["prefetched"], 2)

    def test_all_hit_routing_does_not_wait_for_background_d2h(self):
        self.engine.d2h.blocked = True
        self.reactive({0})
        self.reactive({0})
        self.assertEqual(len(self.pool.npu_pending_downloads), 2)
        self.assertFalse(self.engine.synchronizations)

    def test_prefetch_hit_waits_only_for_its_weight_and_scale(self):
        self.reactive({0})
        self.engine.drain()
        self.manager._exclusive_host_prefetch((0, self.Array([[6]]), self.Array([[1.0]])))
        slot = next(slot for slot, eid in self.pool.npu_buffers[0].items() if eid == 6)
        self.reactive({0, 6})
        self.assertIn((self.manager.moe_layers[0], slot), self.scales)
        self.assertNotIn((0, 6), self.pool.host)
        self.assertFalse(self.engine.synchronizations)
        self.assertEqual(self.pool.npu_buffer_stats["hits"], 1)

    def test_wrong_prediction_keeps_host_source_without_waiting_for_upload(self):
        self.reactive({0})
        self.engine.drain()
        self.manager._exclusive_host_prefetch((0, self.Array([[6]]), self.Array([[1.0]])))
        self.engine.h2d.blocked = True
        self.reactive({0})
        self.assertIn((0, 6), self.pool.host)
        self.assertEqual(self.pool.npu_buffer_stats["reclaimed"], 1)
        self.assertTrue(self.pool.npu_pending_slots)
        self.assertFalse(self.engine.synchronizations)
        self.engine.h2d.blocked = False
        self.engine.drain()
        self.check_bundle(self.pool.host[0, 6], 6)

    def test_pending_host_source_is_skipped_even_with_ready_empty_slot(self):
        self.reactive({0})
        self.engine.drain()
        self.engine.d2h.blocked = True
        self.submit(Direction.D2H, 0, self.pool.host[0, 6], eid=0)
        loads = self.manager._select_exclusive_npu_prefetch(0, self.Array([[6, 7]]), self.Array([[1.0, 0.9]]))
        self.assertEqual(loads, [(2, 7)])

    def test_completed_old_generation_cannot_retire_new_upload(self):
        previous = self.submit(Direction.H2D, 0, self.pool.host[0, 3])
        previous.synchronize()
        self.engine.h2d.blocked = True
        current = self.submit(Direction.H2D, 0, self.pool.host[0, 4], eid=4)
        self.pool.retire_npu_dma()
        self.assertIs(self.pool.npu_upload_fences[0, 0], current)
        self.assertIn((0, 0), self.pool.npu_pending_slots)

    def test_partial_submission_drains_both_streams_without_committing(self):
        before = dict(self.pool.resident)
        self.engine.fail_after = 2
        with self.assertRaisesRegex(RuntimeError, "partial DMA"):
            self.manager._exclusive_swap_batch(self.manager.moe_layers[0], 0, [(0, 3)])
        self.assertEqual(self.pool.resident, before)
        self.assertTrue(self.pool.failed)
        self.assertEqual(self.engine.synchronizations, ["h2d", "d2h"])
        self.assertFalse(self.engine.h2d.queue or self.engine.d2h.queue)

    def test_required_payloads_use_one_join_per_fifo_only_when_enabled(self):
        fences = [self.submit(Direction.H2D, slot, self.pool.host[0, eid], eid=eid)
                  for slot, eid in enumerate((3, 4, 5))]
        self.manager._wait_exclusive_fences(fences)
        expected = 1 if getattr(self.manager.offload_config, "exclusive_host_fast_path_enabled", False) else 3
        self.assertEqual(len(self.engine.event_synchronizations), expected)

    def test_required_completion_failure_poisons_pool(self):
        fence = self.submit(Direction.H2D, 0, self.pool.host[0, 3])
        fence.event.failure = True
        with self.assertRaisesRegex(RuntimeError, "DMA event failure"):
            self.manager._wait_exclusive_fences([fence])
        self.assertTrue(self.pool.failed)

    def test_independent_spill_destinations_remove_rotating_spare_dependency(self):
        calls = []
        submit = self.manager._submit_exclusive_transfer

        def record(direction, dependencies, operation):
            fence = submit(direction, dependencies, operation)
            calls.append((direction, dependencies, fence))
            return fence

        self.manager._submit_exclusive_transfer = record
        self.manager._exclusive_swap_batch(self.manager.moe_layers[0], 0, [(0, 3), (1, 4)])
        downloads = [entry for entry in calls if entry[0] == Direction.D2H]
        self.assertEqual(len(downloads), 2)
        self.assertEqual(downloads[1][1], ())
        self.assertEqual(self.allocations, self.allocation_ids())
        self.check_bundle(self.pool.host[0, 0], 0)
        self.check_bundle(self.pool.host[0, 1], 1)
        self.check_bundle(self.device[0, 0], 3)
        self.check_bundle(self.device[0, 1], 4)

    def test_zero_buffer_layer_retains_rotating_spare_dependencies(self):
        # Another layer enables dual streams globally; this layer has B_i=0.
        pool = type(self.pool)()
        for idx, count in ((0, 3), (1, 8)):
            pool.add_layer(
                idx,
                [None] * count + [self.bundle(eid) for eid in range(count, 10)],
                list(range(count)) + [-1] * (10 - count),
                allocate_spare=lambda _: self.bundle(0),
            )
        pool.configure_npu_buffers(0.25, lambda _: self.bundle(0))
        self.pool = self.manager._exclusive_pool = pool
        calls = []
        submit = self.manager._submit_exclusive_transfer

        def record(direction, dependencies, operation):
            fence = submit(direction, dependencies, operation)
            calls.append((direction, dependencies, fence))
            return fence

        self.manager._submit_exclusive_transfer = record
        self.manager._exclusive_swap_batch(self.manager.moe_layers[0], 0, [(0, 3), (1, 4), (2, 5)])
        self.assertEqual(pool.npu_buffer_limits[0], 0)
        self.assertGreater(pool.npu_buffer_limits[1], 0)
        self.assertIn(calls[1][2], calls[2][1])
        self.assertIn(calls[3][2], calls[4][1])
        for slot in range(3):
            self.check_bundle(self.device[0, slot], slot + 3)
            self.check_bundle(pool.host[0, slot], slot)
        self.assertFalse(self.engine.synchronizations)

    def test_full_drain_clears_both_directions_and_all_leases(self):
        self.submit(Direction.D2H, 2, self.pool.npu_host_free[0][0], eid=2)
        self.submit(Direction.H2D, 1, self.pool.host[0, 3])
        self.manager._synchronize_h2d()
        self.assertEqual(self.engine.synchronizations, ["h2d", "d2h"])
        self.assertFalse(self.pool.npu_upload_fences or self.pool.npu_download_fences)
        self.assertFalse(self.pool.npu_pending_slots or self.pool.npu_pending_downloads)
        self.assertFalse(self.manager._exclusive_transfers.leases)

    def test_random_routes_and_early_backups_preserve_payloads_and_fixed_memory(self):
        rng = random.Random(591)
        self.manager.offload_config.exclusive_host_prefetch_d2h = True
        for iteration in range(200):
            idx = iteration % 2
            guesses = rng.sample(range(8), 2)
            self.manager._exclusive_host_prefetch((idx, self.Array([guesses]), self.Array([[1.0, 0.8]])))
            for _ in range(rng.randrange(10)):
                self.engine.step()
            needed = set(rng.sample(range(8), rng.randrange(1, 4)))
            self.reactive(needed, idx)
            self.engine.drain()
            self.manager._retire_exclusive_transfers()
            self.assertEqual(self.allocation_ids(), self.allocations)
            for (_, eid), host in {**self.pool.host, **self.pool.shadows}.items():
                self.check_bundle(host, eid)
            for key, eid in self.pool.resident.items():
                self.check_bundle(self.device[key], eid)
        self.assertGreater(self.pool.npu_buffer_stats["zero_capacity"], 0)
        self.assertEqual(self.pool.npu_buffer_stats["prefetch_d2h"], 0)


class FastDualStreamTests(DualStreamTests):
    """Run every adversarial ownership schedule with optimized FIFO joins."""

    def setUp(self):
        super().setUp()
        self.manager.offload_config.exclusive_host_fast_path_enabled = True

    def test_latest_required_fifo_event_wins_over_demand_order(self):
        self.engine.d2h.blocked = True
        background = self.submit(Direction.D2H, 2, self.pool.npu_host_free[0][0], eid=2)
        first = self.submit(Direction.H2D, 0, self.pool.host[0, 3], eid=3)
        last = self.submit(Direction.H2D, 1, self.pool.host[0, 4], eid=4)
        self.manager._wait_exclusive_fences([last, first, last])
        self.assertEqual(self.engine.event_synchronizations, [last.event])
        self.assertTrue(first.completed and last.completed)
        self.assertFalse(background.completed)
        self.assertFalse(self.engine.synchronizations)

    def test_mixed_fifos_keep_their_own_required_tails(self):
        first = self.submit(Direction.D2H, 2, self.pool.npu_host_free[0][0], eid=2)
        upload = self.submit(Direction.H2D, 0, self.pool.host[0, 3])
        last = self.submit(Direction.D2H, 2, self.pool.npu_host_free[0][1], eid=2)
        self.manager._wait_exclusive_fences([first, upload, last])
        self.assertEqual(set(self.engine.event_synchronizations), {last.event, upload.event})
        self.assertTrue(first.completed and last.completed and upload.completed)

    def test_required_join_does_not_wait_for_later_unneeded_h2d(self):
        required = self.submit(Direction.H2D, 0, self.pool.host[0, 3])
        self.engine.d2h.blocked = True
        self.submit(Direction.D2H, 2, self.pool.npu_host_free[0][0], eid=2)
        unneeded = self.submit(Direction.H2D, 2, self.pool.host[0, 4], eid=4)
        self.manager._wait_exclusive_fences([required])
        self.assertEqual(self.engine.event_synchronizations, [required.event])
        self.assertTrue(required.completed)
        self.assertFalse(unneeded.completed)

    def test_failed_tail_does_not_complete_earlier_fences(self):
        first = self.submit(Direction.H2D, 0, self.pool.host[0, 3])
        last = self.submit(Direction.H2D, 1, self.pool.host[0, 4], eid=4)
        last.event.failure = True
        with self.assertRaisesRegex(RuntimeError, "DMA event failure"):
            self.manager._wait_exclusive_fences([first, last])
        self.assertFalse(first.completed)
        self.assertFalse(last.completed)
        self.assertTrue(self.pool.failed)


if __name__ == "__main__":
    unittest.main()
