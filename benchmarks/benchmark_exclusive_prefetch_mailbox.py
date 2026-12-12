# SPDX-License-Identifier: Apache-2.0
"""Metadata-only graph benchmark; this is not a model TPOT benchmark.

Run inside the container with a process-local ASCEND_RT_VISIBLE_DEVICES.
Optional --profile writes CANN traces for both modes below --output.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.expert_offload.exclusive_host_worker import ExclusiveHostWorker
from vllm_ascend.expert_offload.exclusive_prefetch_mailbox import ExclusivePrefetchMailbox


def benchmark(mode, args):
    errors, completed = [], []
    worker = ExclusiveHostWorker(lambda: None, errors.append)
    stream = torch_npu.npu.Stream()
    box = None
    if mode == "mailbox":
        box = ExclusivePrefetchMailbox(
            device=0,
            layers=1,
            rows=1,
            width=8,
            on_prediction=lambda layer, epoch, ids, scores: submit(ids, scores),
            on_error=errors.append,
        )
    else:
        torch_npu.npu._subscribe_report(stream)
    hidden = torch.ones((1, 256), dtype=torch.float32, device="npu")
    gate = torch.randn((32, 256), dtype=torch.float32, device="npu")
    tail = torch.randn((256, 256), dtype=torch.float32, device="npu")
    output = torch.empty_like(hidden)
    ids_h = torch.empty((1, 8), dtype=torch.int32, pin_memory=True)
    scores_h = torch.empty((1, 8), dtype=torch.float32, pin_memory=True)

    def submit(ids, scores):
        def consume():
            if args.planner_delay_ms:
                time.sleep(args.planner_delay_ms / 1000)
            completed.append(1)

        worker.submit_latest(0, 0, consume)

    def callback(_):
        submit(ids_h.clone(), scores_h.clone())

    graph = torch.npu.NPUGraph()
    try:
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            scores, ids = (hidden @ gate.T).softmax(dim=-1).topk(8, dim=-1)
            if box is None:
                ids_h.copy_(ids.to(torch.int32), non_blocking=True)
                scores_h.copy_(scores, non_blocking=True)
                torch_npu.npu._launch_host_func(stream, callback, None)
            else:
                box.publish(0, ids, scores, capturing=True)
            output.copy_(hidden @ tail)
        with torch.npu.stream(stream):
            for _ in range(5):
                graph.replay()
        stream.synchronize()
        samples = []
        for _ in range(args.repeats):
            start, end = torch_npu.npu.Event(enable_timing=True), torch_npu.npu.Event(enable_timing=True)
            with torch.npu.stream(stream):
                start.record(stream)
                for _ in range(args.iterations):
                    graph.replay()
                end.record(stream)
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / args.iterations)
        if args.profile:
            directory = Path(args.output) / mode
            directory.mkdir(parents=True, exist_ok=True)
            with torch_npu.profiler.profile(
                schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(directory)),
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                ),
            ) as profiler:
                for _ in range(2):
                    with torch.npu.stream(stream):
                        for _ in range(4):
                            graph.replay()
                    stream.synchronize()
                    profiler.step()
        if errors:
            raise RuntimeError(errors)
        return dict(mode=mode, median_us_per_replay=statistics.median(samples), samples_us=samples)
    finally:
        stream.synchronize()
        if box is not None:
            box.close()
        worker.close()
        if box is None:
            torch_npu.npu._unsubscribe_report(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--planner-delay-ms", type=float, default=0)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", default="runtime/exclusive_mailbox_benchmark")
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1 or args.planner_delay_ms < 0:
        parser.error("iterations/repeats must be positive; planner delay must be nonnegative")
    torch.npu.set_device(0)
    print(
        json.dumps(
            dict(
                scope="metadata-only NPU graph; no model weights or service changes",
                results=[benchmark(mode, args) for mode in ("callback", "mailbox")],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
