"""Thread schedules and real-manager publication rules, without NPU imports."""

import ast
import importlib.util
import threading
import unittest
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "exclusive_host_worker_test", ROOT / "vllm_ascend/expert_offload/exclusive_host_worker.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
ExclusiveHostWorker = MODULE.ExclusiveHostWorker


def manager_method(name, **namespace):
    tree = ast.parse((ROOT / "vllm_ascend/expert_offload/expert_offload_manager.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ExpertOffloadManager")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), "<real-manager>", "exec"), namespace)
    return namespace[name]


class HostWorkerTests(unittest.TestCase):
    def make_worker(self):
        self.errors = []
        self.worker = ExclusiveHostWorker(lambda: None, self.errors.append)
        return self.worker

    def tearDown(self):
        worker = getattr(self, "worker", None)
        if worker is not None:
            with suppress(RuntimeError):
                worker.close()
            self.assertFalse(worker._thread.is_alive())

    def test_submit_returns_before_work_and_waits_only_its_layer(self):
        worker = self.make_worker()
        entered, release, completed = threading.Event(), threading.Event(), threading.Event()

        def job():
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test release")
            completed.set()

        try:
            worker.submit(1, job)
            self.assertTrue(entered.wait(3))
            worker.wait_layer(0)
            self.assertFalse(completed.is_set())
            joined = threading.Event()
            waiter = threading.Thread(target=lambda: (worker.wait_layer(1), joined.set()))
            waiter.start()
            self.assertFalse(joined.wait(0.02))
            release.set()
            waiter.join(3)
            self.assertFalse(waiter.is_alive())
            self.assertTrue(joined.is_set())
        finally:
            release.set()

    def test_fifo_publication_and_repeated_generations(self):
        worker = self.make_worker()
        observed = []
        for generation in range(80):
            worker.submit(generation % 3, lambda g=generation: observed.append(g))
        worker.drain()
        self.assertEqual(observed, list(range(80)))
        self.assertFalse(worker._pending)

    def test_worker_error_wakes_barrier_and_rejects_new_work(self):
        worker = self.make_worker()

        def fail():
            raise ValueError("partial DMA")

        worker.submit(0, fail)
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            worker.wait_layer(0)
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            worker.submit(1, lambda: None)
        self.assertIsInstance(self.errors[0], ValueError)

    def test_initialize_error_is_reported(self):
        errors = []

        def fail():
            raise ValueError("device init")

        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            ExclusiveHostWorker(fail, errors.append)
        self.assertIsInstance(errors[0], ValueError)

    def test_close_finishes_accepted_work_and_is_idempotent(self):
        worker = self.make_worker()
        observed = []
        worker.submit(0, lambda: observed.append(1))
        worker.close()
        worker.close()
        self.assertEqual(observed, [1])
        with self.assertRaisesRegex(RuntimeError, "closing"):
            worker.submit(0, lambda: None)

    def test_prediction_snapshot_survives_reused_graph_buffers(self):
        worker = self.make_worker()
        entered, release = threading.Event(), threading.Event()
        seen = []

        class Buffer:
            def __init__(self, values):
                self.values = list(values)

            def clone(self):
                return Buffer(self.values)

        def block():
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test release")

        manager = SimpleNamespace(
            _exclusive_host_worker=worker,
            _exclusive_host_prefetch=lambda args: seen.append((args[0], list(args[1].values), list(args[2].values))),
        )
        submit = manager_method("_queue_exclusive_host_prefetch")
        ids, weights = Buffer([3, 4]), Buffer([0.8, 0.2])
        try:
            worker.submit(8, block)
            self.assertTrue(entered.wait(3))
            submit(manager, (1, ids, weights))
            ids.values[:] = [6, 7]
            weights.values[:] = [0.1, 0.9]
        finally:
            release.set()
        worker.wait_layer(1)
        self.assertEqual(seen, [(1, [3, 4], [0.8, 0.2])])

    def test_background_refill_preserves_replayed_mapping_for_rebase(self):
        from contextlib import nullcontext

        pool_spec = importlib.util.spec_from_file_location(
            "exclusive_pool_async_test", ROOT / "vllm_ascend/expert_offload/exclusive_pool.py"
        )
        pool_module = importlib.util.module_from_spec(pool_spec)
        pool_spec.loader.exec_module(pool_module)
        pool = pool_module.ExclusiveExpertPool()
        pool.resident = {(0, 0): 0, (0, 1): 1, (0, 2): 2}
        pool.npu_buffers = {0: {}}
        pool.npu_buffer_limits = {0: 1}
        pool.npu_slot_counts = {0: 3}
        pool.npu_empty = {0: set()}
        pool.npu_last_needed = {0: {0}}
        published_mapping = [0, 1, 2]

        def retire(layer, idx):
            del pool.resident[idx, 2]
            pool.npu_empty[idx].add(2)
            return [(2, 2)]

        manager = SimpleNamespace(_exclusive_pool=pool, _maintain_exclusive_npu_buffers=retire)
        maintain = manager_method(
            "_maintain_exclusive_npu_buffers_background",
            torch=SimpleNamespace(inference_mode=nullcontext),
        )
        maintain(manager, object(), 0)
        self.assertEqual(published_mapping, [0, 1, 2])
        self.assertEqual(pool.npu_mapping_before[0], {0: 0, 1: 1, 2: 2})
        actual, _ = pool.reconcile_npu_demand(0, dict(enumerate(published_mapping)), {0})
        self.assertEqual(actual, {0: 0, 1: 1})
        self.assertNotIn(0, pool.npu_mapping_before)

    def test_legacy_callback_stays_inline_and_async_callback_only_queues(self):
        inline, queued, exit_process = Mock(), Mock(), Mock()
        callback = manager_method(
            "_exclusive_host_prefetch_callback", logger=Mock(), os=SimpleNamespace(_exit=exit_process)
        )
        manager = SimpleNamespace(_exclusive_host_prefetch=inline, _queue_exclusive_host_prefetch=queued)
        callback(manager, "legacy")
        inline.assert_called_once_with("legacy")
        queued.assert_not_called()
        manager._exclusive_host_worker = object()
        callback(manager, "async")
        queued.assert_called_once_with("async")
        exit_process.assert_not_called()

    def test_phase_drain_keeps_worker_alive_until_stream_callbacks_publish(self):
        order = []
        worker = SimpleNamespace(drain=lambda: order.append("host"))
        manager = SimpleNamespace(
            _exclusive_host_worker=worker,
            load_stream=SimpleNamespace(device=0),
            _synchronize_h2d=lambda: order.append("dma"),
        )
        npu = SimpleNamespace(synchronize=lambda device: order.append("compute"))
        manager_method("_drain_exclusive_host_work", torch=SimpleNamespace(npu=npu))(manager)
        self.assertEqual(order, ["compute", "host", "dma"])


if __name__ == "__main__":
    unittest.main()
