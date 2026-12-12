"""Native snapshots, demand epochs and opt-in validation, without torch/NPU."""

import ast
import ctypes
import importlib.util
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/expert_offload"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mailboxes = load_file("mailbox_unit", SOURCE / "exclusive_prefetch_mailbox.py")
workers = load_file("worker_mailbox_unit", SOURCE / "exclusive_host_worker.py")
helpers = load_file("pool_mailbox_helpers", Path(__file__).with_name("test_exclusive_pool.py"))


def config_type():
    tree = ast.parse((ROOT / "vllm_ascend/ascend_config.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ExpertOffloadConfig")
    cls.body = [
        n
        for n in cls.body
        if isinstance(n, ast.Assign) or isinstance(n, ast.FunctionDef) and n.name in ("__init__", "__getattr__")
    ]
    namespace = {"CpuMoeConfig": lambda c: SimpleNamespace(enabled=bool((c or {}).get("enabled")))}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "config", "exec"), namespace)
    result = namespace["ExpertOffloadConfig"]
    result._validate_config = lambda self: None
    return result


class MailboxConfigTests(unittest.TestCase):
    def config(self, **changes):
        return config_type()(
            {
                "expert_offload": True,
                "exclusive_expert_storage": True,
                "exclusive_async_host_enabled": True,
                "exclusive_npu_buffer_ratio": 0.05,
                **changes,
            }
        )

    def test_default_is_disabled_and_async_modes_still_validate(self):
        for async_host in (False, True):
            self.assertFalse(self.config(exclusive_async_host_enabled=async_host).exclusive_prefetch_mailbox_enabled)

    def test_enabled_requires_async_worker_and_empty_buffer_policy(self):
        self.assertTrue(self.config(exclusive_prefetch_mailbox_enabled=True).exclusive_prefetch_mailbox_enabled)
        cases = [
            ({"exclusive_async_host_enabled": False}, "exclusive_async_host_enabled=True"),
            ({"exclusive_npu_buffer_ratio": 0}, "exclusive_npu_buffer_ratio"),
            (
                {"exclusive_host_prefetch_enabled": True, "exclusive_host_prefetch_d2h": True},
                "exclusive_host_prefetch_d2h=False",
            ),
        ]
        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                self.config(exclusive_prefetch_mailbox_enabled=True, **changes)

    def test_flag_is_boolean(self):
        for invalid in (1, "true", None):
            with self.assertRaisesRegex(TypeError, "must be a boolean"):
                self.config(exclusive_prefetch_mailbox_enabled=invalid)


class EpochTests(unittest.TestCase):
    def setUp(self):
        self.box = mailboxes.ExclusivePrefetchMailbox.__new__(mailboxes.ExclusivePrefetchMailbox)
        self.box._error, self.box._closed = None, False
        self.box._closed_epochs = [0, 0]
        self.box._latest_epochs = [0, 0]
        self.box.stats = dict(late=0, maintenance_skipped=0)

    def test_older_graph_site_cannot_replace_newer_prediction(self):
        self.assertTrue(self.box._accept_prediction_epoch(0, 3))
        self.assertFalse(self.box._accept_prediction_epoch(0, 2))
        self.assertTrue(self.box._accept_prediction_epoch(0, 3))
        self.assertTrue(self.box._accept_prediction_epoch(1, 1))

    def test_late_and_future_predictions_are_dropped(self):
        self.assertTrue(self.box.can_prefetch(0, 1))
        self.box.demand_started(0, 1)
        self.assertFalse(self.box.can_prefetch(0, 1))
        self.assertTrue(self.box.can_prefetch(0, 2))
        self.assertFalse(self.box.can_prefetch(0, 3))
        self.assertTrue(self.box.can_prefetch(1, 1))

    def test_old_maintenance_cannot_retire_new_route(self):
        self.box.demand_started(0, 1)
        self.assertTrue(self.box.can_maintain(0, 1))
        self.box.demand_started(0, 2)
        self.assertFalse(self.box.can_maintain(0, 1))
        self.assertTrue(self.box.can_maintain(0, 2))

    def test_duplicate_or_backward_demand_fails_closed(self):
        self.box.demand_started(0, 2)
        for epoch in (1, 2):
            with self.assertRaisesRegex(RuntimeError, "did not advance"):
                self.box.demand_started(0, epoch)

    def test_captured_dispatch_bypasses_host_callback(self):
        layer, ids, weights = object(), object(), object()
        box = SimpleNamespace(publish=Mock())
        manager = SimpleNamespace(
            offload_config=SimpleNamespace(exclusive_host_prefetch_d2h=False, exclusive_host_prefetch_tokens=1),
            _exclusive_pool=SimpleNamespace(npu_buffer_limits={1: 1}),
            _skip_prefill=False,
            offload_threshold=8,
            moe_layers=[layer, object()],
            _exclusive_prediction_buffers={1: object()},
            predict_next_layer_experts_npu=lambda *args, **kwargs: (weights, ids),
            _exclusive_prefetch_mailbox=box,
        )
        function = helpers.method("_trigger_exclusive_host_prefetch", _EXTRA_CTX=SimpleNamespace(capturing=True))
        function(manager, layer, SimpleNamespace(shape=(1, 16)))
        box.publish.assert_called_once_with(1, ids, weights, capturing=True)

    def test_busy_or_closed_pool_never_submits_prefetch(self):
        pool = SimpleNamespace(lock=threading.Lock())
        box = SimpleNamespace(stats=dict(busy=0), can_prefetch=Mock(return_value=False))
        manager = SimpleNamespace(
            _exclusive_pool=pool,
            _exclusive_prefetch_mailbox=box,
            num_total_experts=8,
        )
        tensor = SimpleNamespace(tolist=lambda: [[1]])
        prefetch = helpers.method("_exclusive_mailbox_prefetch")
        pool.lock.acquire()
        try:
            prefetch(manager, 0, 1, tensor, tensor)
        finally:
            pool.lock.release()
        self.assertEqual(box.stats["busy"], 1)
        box.can_prefetch.assert_not_called()
        prefetch(manager, 0, 1, tensor, tensor)
        box.can_prefetch.assert_called_once_with(0, 1)


class LatestWorkerTests(unittest.TestCase):
    def test_queued_predictions_are_bounded_and_latest_wins(self):
        errors, seen = [], []
        worker = workers.ExclusiveHostWorker(lambda: None, errors.append)
        entered, release = threading.Event(), threading.Event()

        def hold():
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test release")

        try:
            worker.submit(7, hold)
            self.assertTrue(entered.wait(3))
            for epoch in range(1000):
                worker.submit_latest(0, ("prediction", 0), lambda e=epoch: seen.append(e))
            self.assertEqual(len(worker._queue), 1)
            self.assertEqual(worker._pending, {7: 1, 0: 1})
            release.set()
            worker.drain()
            self.assertEqual(seen, [999])
            self.assertFalse(errors)
        finally:
            release.set()
            worker.close()


class NativeScannerTests(unittest.TestCase):
    def setUp(self):
        self.scanner = mailboxes.NativeMailboxScanner(2)
        self.addCleanup(self.scanner.close)
        self.sequence = ctypes.c_uint64()
        self.epoch = ctypes.c_uint64()
        self.ids = (ctypes.c_int32 * 4)()
        self.weights = (ctypes.c_float * 4)()
        self.assertEqual(
            self.scanner.register(
                ctypes.addressof(self.sequence),
                ctypes.addressof(self.epoch),
                ctypes.addressof(self.ids),
                ctypes.addressof(self.weights),
                4,
            ),
            0,
        )

    def publish(self, version, epoch):
        self.sequence.value = version - 1
        self.epoch.value = epoch
        for index in range(4):
            self.ids[index] = epoch + index
            self.weights[index] = float(epoch + index)
        self.sequence.value = version

    def test_latest_snapshot_owns_ids_scores_and_epoch(self):
        self.publish(12, 3)  # Intermediate publications may have been skipped.
        output = ctypes.create_string_buffer(32)
        self.assertEqual(self.scanner.next(output), (0, 3, 12))
        self.assertEqual(list((ctypes.c_int32 * 4).from_buffer_copy(output.raw[:16])), [3, 4, 5, 6])
        self.assertEqual(list((ctypes.c_float * 4).from_buffer_copy(output.raw[16:])), [3.0, 4.0, 5.0, 6.0])
        self.publish(18, 8)
        self.assertEqual(self.scanner.next(output), (0, 8, 18))

    def test_odd_publication_is_not_consumed_and_stop_wakes_reader(self):
        self.sequence.value = 1
        returned, result = threading.Event(), []

        def read():
            result.append(self.scanner.next(ctypes.create_string_buffer(32)))
            returned.set()

        reader = threading.Thread(target=read)
        reader.start()
        try:
            self.assertFalse(returned.wait(0.03))
            self.scanner.stop()
            reader.join(3)
            self.assertFalse(reader.is_alive())
            self.assertEqual(result, [None])
        finally:
            self.scanner.stop()
            reader.join(3)

    def test_cold_transition_discards_old_publications(self):
        self.publish(2, 1)
        self.scanner.discard()
        returned, result = threading.Event(), []

        def read():
            result.append(self.scanner.next(ctypes.create_string_buffer(32)))
            returned.set()

        reader = threading.Thread(target=read)
        reader.start()
        try:
            self.assertFalse(returned.wait(0.03))
            self.publish(4, 2)
            self.assertTrue(returned.wait(3))
            self.assertEqual(result, [(0, 2, 4)])
        finally:
            self.scanner.stop()
            reader.join(3)

    def test_too_small_output_and_bad_registration_fail(self):
        self.publish(2, 1)
        with self.assertRaisesRegex(RuntimeError, "snapshot failed"):
            self.scanner.next(ctypes.create_string_buffer(4))
        with self.assertRaisesRegex(RuntimeError, "Invalid mailbox"):
            self.scanner.register(0, 0, 0, 0, 1)


if __name__ == "__main__":
    unittest.main()
