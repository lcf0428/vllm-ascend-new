"""Physical descriptor reuse, mutation, invalidation and bounded task caches."""

import ast
import importlib.util
import sys
import unittest
from collections import OrderedDict
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch

from vllm_ascend.expert_offload.exclusive_copy import ExclusiveCopyDescriptorCache


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/expert_offload"


def make_manager(enabled=True):
    spec = importlib.util.spec_from_file_location("fast_path_copy_tasks", SOURCE / "h2d_transfer.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    names = {
        "_cached_expert_h2d_view", "_cached_expert_h2d_task", "_cached_exclusive_d2h_tasks",
        "_build_expert_h2d_tasks", "_build_quant_attr_h2d_tasks",
    }
    tree = ast.parse((SOURCE / "expert_offload_manager.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ExpertOffloadManager")
    functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    weight = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_expert_weight")
    namespace = dict(
        torch=torch, torch_npu=SimpleNamespace(get_npu_format=lambda tensor: 0),
        OrderedDict=OrderedDict, ExclusiveCopyDescriptorCache=ExclusiveCopyDescriptorCache,
        H2DCopyTask=module.H2DCopyTask, CopyDirection=module.CopyDirection, EXCLUSIVE_COPY_TASK_VARIANTS=4,
    )
    extracted = ast.Module(body=[weight, *functions], type_ignores=[])
    exec(compile(ast.fix_missing_locations(extracted), str(SOURCE), "exec"), namespace)
    manager = SimpleNamespace(
        _exclusive_pool=object(), offload_config=SimpleNamespace(exclusive_host_fast_path_enabled=enabled),
        native_mxfp4_enabled=False, w13_expert_size_bytes=8, w2_expert_size_bytes=8,
        scale_cpu_buffers={"w13_weight_scale": [[None] * 32, [None] * 32]},
        offset_cpu_buffers={"w13_weight_offset": [[None] * 32, [None] * 32]},
        scale_bias_cpu_buffers={"w2_scale_bias": [[None] * 32, [None] * 32]},
        _shard_local=lambda eid: eid,
    )
    for name in names:
        setattr(manager, name, MethodType(namespace[name], manager))
    return manager


def make_layer():
    return SimpleNamespace(
        w13_weight=torch.zeros((3, 8), dtype=torch.uint8),
        w2_weight=torch.zeros((3, 8), dtype=torch.uint8),
        # Real strided destinations must retain their logical shape/strides.
        w13_weight_scale=torch.zeros((3, 2, 3)).transpose(1, 2),
        w13_weight_offset=torch.zeros((3, 2, 3)).transpose(1, 2),
        w2_scale_bias=torch.zeros((3, 2, 3)).transpose(1, 2),
    )


def make_bundle(value):
    return {
        "w13": torch.full((8,), value, dtype=torch.uint8),
        "w2": torch.full((8,), value + 1, dtype=torch.uint8),
        "w13_weight_scale": torch.full((6,), value + 2, dtype=torch.float32),
        "w13_weight_offset": torch.full((6,), value + 3, dtype=torch.float32),
        "w2_scale_bias": torch.full((6,), value + 4, dtype=torch.float32),
    }


def execute(tasks):
    for task in tasks:
        task.destination.copy_(task.source, non_blocking=task.non_blocking)


class DescriptorTests(unittest.TestCase):
    def setUp(self):
        self.manager, self.layer = make_manager(), make_layer()

    def build(self, host, eid=3, slot=0, layer_idx=0):
        return self.manager._build_expert_h2d_tasks(self.layer, layer_idx, eid, slot, host_bundle=host)

    def test_same_physical_buffer_reuses_both_directions_across_logical_ids(self):
        host = make_bundle(3)
        first = self.build(host)
        reverse = self.manager._cached_exclusive_d2h_tasks(first)
        for tensor in host.values():
            tensor.add_(10)
        current = self.build(host, eid=7)
        self.assertTrue(all(a is b for a, b in zip(first, current)))
        self.assertTrue(all(a is b for a, b in zip(reverse, self.manager._cached_exclusive_d2h_tasks(current))))
        execute(current)
        torch.testing.assert_close(self.layer.w13_weight[0], host["w13"])
        torch.testing.assert_close(self.layer.w13_weight_scale[0], host["w13_weight_scale"].reshape(3, 2))
        self.assertFalse(self.layer.w13_weight_scale[0].is_contiguous())
        self.layer.w13_weight[0].fill_(91)
        execute(reverse)
        torch.testing.assert_close(host["w13"], torch.full((8,), 91, dtype=torch.uint8))

    def test_same_logical_id_with_another_physical_buffer_uses_new_sources(self):
        first_host, second_host = make_bundle(3), make_bundle(7)
        first, second = self.build(first_host), self.build(second_host)
        self.assertIsNot(first[0], second[0])
        execute(second)
        torch.testing.assert_close(self.layer.w13_weight[0], second_host["w13"])
        self.assertTrue(all(a is b for a, b in zip(first, self.build(first_host))))

    def test_device_and_host_storage_replacement_invalidates_views_and_tasks(self):
        host = make_bundle(3)
        original = self.build(host)
        self.layer.w13_weight.data = torch.zeros_like(self.layer.w13_weight)
        host["w2"].data = torch.full_like(host["w2"], 33)
        current = self.build(host)
        self.assertIsNot(original[0].destination, current[0].destination)
        self.assertIsNot(original[1].source, current[1].source)
        execute(current)
        torch.testing.assert_close(self.layer.w13_weight[0], host["w13"])
        torch.testing.assert_close(self.layer.w2_weight[0], host["w2"])

    def test_repeated_storage_replacement_keeps_descriptor_generations_distinct(self):
        host = make_bundle(3)
        generations = []
        for value in range(10, 20):
            host["w13"].data = torch.full_like(host["w13"], value)
            self.layer.w13_weight.data = torch.zeros_like(self.layer.w13_weight)
            tasks = self.build(host)
            execute(tasks)
            generations.append((tasks, value))
        for tasks, value in generations:
            self.assertEqual(tasks[0].source[0], value)
            self.assertEqual(tasks[0].destination[0], value)

    def test_reshape_of_strided_source_never_reuses_a_snapshot(self):
        host = make_bundle(3)
        host["w13_weight_scale"] = torch.arange(6, dtype=torch.float32).reshape(3, 2).t()
        self.build(host)
        host["w13_weight_scale"].add_(20)
        execute(self.build(host))
        torch.testing.assert_close(self.layer.w13_weight_scale[0], host["w13_weight_scale"].reshape(3, 2))

    def test_host_views_follow_shared_spare_across_layers_and_shapes(self):
        host = make_bundle(3)
        first = self.build(host)
        self.layer.w13_weight_scale = torch.zeros((3, 2, 3))
        second = self.build(host, layer_idx=1, eid=6)
        self.assertIs(first[0].source, second[0].source)
        execute(second)
        torch.testing.assert_close(self.layer.w13_weight_scale[0], host["w13_weight_scale"].reshape(2, 3))

    def test_task_cache_is_bounded_and_eviction_does_not_mutate_live_descriptors(self):
        hosts = [make_bundle(i) for i in range(16)]
        retained = self.build(hosts[0])
        original_source = retained[0].source
        for host in hosts:
            self.manager._cached_exclusive_d2h_tasks(self.build(host))
        self.assertTrue(all(len(variants) <= 4 for variants in self.manager._exclusive_copy_descriptors.tasks.values()))
        self.assertLessEqual(len(self.manager._exclusive_copy_descriptors.tasks), 1)
        self.assertIs(retained[0].source, original_source)
        execute(retained)
        torch.testing.assert_close(self.layer.w13_weight[0], hosts[0]["w13"])

    def test_disabled_keeps_existing_uncached_path(self):
        self.manager = make_manager(False)
        host = make_bundle(3)
        first, second = self.build(host), self.build(host)
        self.assertTrue(all(a is not b for a, b in zip(first, second)))
        self.assertFalse(hasattr(self.manager, "_exclusive_copy_descriptors"))
        self.assertFalse(hasattr(self.manager, "_expert_h2d_views"))


if __name__ == "__main__":
    unittest.main()
