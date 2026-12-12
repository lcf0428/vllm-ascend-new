"""Benchmark exclusive descriptor submission; no model or DMA payload launch."""

import argparse
import json
import statistics
import time
from types import SimpleNamespace

import torch
import torch_npu

from vllm_ascend.expert_offload import exclusive_copy as copy_module
from vllm_ascend.expert_offload import expert_offload_manager as manager_module
from vllm_ascend.expert_offload.h2d_transfer import CopyDirection


def make_case(enabled, working_set):
    manager = manager_module.ExpertOffloadManager.__new__(manager_module.ExpertOffloadManager)
    manager.offload_config = SimpleNamespace(
        exclusive_host_fast_path_enabled=enabled, shard_per_rank=False,
    )
    manager._exclusive_pool = object()
    manager.w13_expert_size_bytes = manager.w2_expert_size_bytes = 1024
    manager.scale_cpu_buffers = {name: [[None] * working_set] for name in ("w13_weight_scale", "w2_weight_scale")}
    manager.offset_cpu_buffers, manager.scale_bias_cpu_buffers = {}, {}
    weights = [torch.zeros((3, 32, 32), dtype=torch.uint8, device="npu") for _ in range(4)]
    layer = SimpleNamespace(
        w13_weight=weights[0], w2_weight=weights[1],
        w13_weight_scale=weights[2].transpose(1, 2), w2_weight_scale=weights[3].transpose(1, 2),
    )
    hosts = [
        {name: torch.full((32, 32), eid + field, dtype=torch.uint8, pin_memory=True)
         for field, name in enumerate(("w13", "w2", "w13_weight_scale", "w2_weight_scale"))}
        for eid in range(working_set)
    ]

    def prepare(index):
        eid, slot = index % working_set, index % 3
        tasks = manager._build_expert_h2d_tasks(layer, 0, eid, slot, host_bundle=hosts[eid])
        if enabled:
            return manager._cached_exclusive_d2h_tasks(tasks)
        return [manager_module.H2DCopyTask(
            task.destination, task.source, task.nbytes, name="exclusive-evict-" + task.name,
            direction=CopyDirection.D2H,
        ) for task in tasks]

    return manager, prepare


def benchmark(iterations, repeats, working_set, enabled):
    manager, prepare = make_case(enabled, working_set)
    for index in range(max(100, working_set * 3)):
        prepare(index)
    original = manager_module.H2DCopyTask
    allocations = 0

    def counted(*args, **kwargs):
        nonlocal allocations
        allocations += 1
        return original(*args, **kwargs)

    samples = []
    try:
        manager_module.H2DCopyTask = counted
        copy_module.H2DCopyTask = counted
        for _ in range(repeats):
            start = time.perf_counter_ns()
            for index in range(iterations):
                prepare(index)
            samples.append((time.perf_counter_ns() - start) / iterations / 1000)
    finally:
        manager_module.H2DCopyTask = original
        copy_module.H2DCopyTask = original
    return {
        "enabled": enabled, "working_set": working_set,
        "median_prepare_us": statistics.median(samples),
        "task_allocations_per_prepare": allocations / (iterations * repeats),
        "max_cached_task_variants": max(
            (len(v) for v in getattr(getattr(manager, "_exclusive_copy_descriptors", None), "tasks", {}).values()),
            default=0,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Logical device within the process-visible NPU list")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.iterations <= 0 or args.repeats <= 0:
        parser.error("iterations and repeats must be positive")
    torch_npu.npu.set_device(args.device)
    results = [
        benchmark(args.iterations, args.repeats, working_set, enabled)
        for working_set in (2, 16) for enabled in (False, True)
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
