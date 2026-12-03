# SPDX-License-Identifier: Apache-2.0
"""Compare native Host staging and pinned canonical H2D on one selected NPU.

Select an idle card with ASCEND_RT_VISIBLE_DEVICES before running. This measures
synthetic transfer+sync time, excluding registration, model execution and TPOT.
All builds and canonical files use TMPDIR via a private temporary directory.
"""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from vllm_ascend.expert_offload.global_store.native_staging import (
    NativeStagingTransport,
    build_native_staging,
    load_native_staging,
    staging_chunk_layout,
)
from vllm_ascend.expert_offload.global_store.pinned import PinnedTransport, build_native_pinned
from vllm_ascend.expert_offload.global_store.shared_store import SharedRegion
from vllm_ascend.expert_offload.global_store.types import ExpertKey, Source
from vllm_ascend.expert_offload.h2d_transfer import H2DCopyTask, TorchCopyH2DTransport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--expert-mib", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if min(args.experts, args.expert_mib, args.iterations) <= 0 or args.experts > 255:
        parser.error("positive sizes/iterations and at most 255 experts are required")
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="pinned-store-bench-") as temporary:
        directory = Path(temporary)
        size = args.expert_mib * (1 << 20) // 2
        experts = [
            (
                ExpertKey("benchmark", "target", "layer", eid),
                {
                    "w13": torch.full((size,), eid, dtype=torch.uint8),
                    "w2": torch.full((size,), eid + 1, dtype=torch.uint8),
                    "scale": (torch.arange(128, dtype=torch.float32).reshape(8, 16) + eid).t(),
                },
            )
            for eid in range(args.experts)
        ]
        region, bundles = SharedRegion.publish(directory / "owner.bin", 0, experts, backing="memfd_pinned")
        store = SimpleNamespace(
            regions={0: region},
            directory=SimpleNamespace(bundles={b.key: b for b in bundles}),
            config=SimpleNamespace(transport={"staging_pack_threads": 2, "timeout_s": 60}),
        )
        capacities, counts = staging_chunk_layout(experts, 8, 4)
        staging = torch.empty(sum(capacities), dtype=torch.uint8, pin_memory=True)
        native = NativeStagingTransport(
            store,
            staging,
            TorchCopyH2DTransport(),
            capacities,
            counts,
            load_native_staging(build_native_staging(directory / "staging")),
        )
        direct = PinnedTransport(
            store, TorchCopyH2DTransport(), load_native_staging(build_native_pinned(directory / "pinned")), 0
        )
        tasks, outputs = [], []
        for bundle in bundles:
            for field in bundle.fields:
                output = (
                    torch.empty(8, 16, device="npu", dtype=torch.float16).t()
                    if field.name == "scale"
                    else torch.empty(field.nbytes, device="npu", dtype=torch.uint8)
                )
                outputs.append(output)
                tasks.append(
                    H2DCopyTask(
                        Source(bundle, field),
                        output if field.name == "scale" else output.untyped_storage()[:],
                        field.nbytes,
                    )
                )
        result = {
            "scope": "synthetic H2D plus final stream sync; excludes registration/model/TPOT",
            "parameters": vars(args),
            "canonical_bytes": region.size,
            "cases": [],
        }
        stream = torch.npu.Stream()
        torch.npu.synchronize()
        try:
            for name, transport in (("native_staging", native), ("memfd_pinned", direct)):
                samples, stats = [], []
                with torch.npu.stream(stream):
                    for iteration in range(args.iterations + 3):
                        start = time.perf_counter_ns()
                        transport.copy_batch(tasks)
                        transport.synchronize(stream)
                        elapsed = time.perf_counter_ns() - start
                        if iteration >= 3:
                            samples.append(elapsed)
                            stats.append(transport.last_stats)
                for task, output in zip(tasks, outputs):
                    source = task.source
                    expected = experts[source.bundle.key.expert][1][source.field.name]
                    torch.testing.assert_close(
                        output.cpu(), expected.reshape(output.shape).to(output.dtype), rtol=0, atol=0
                    )
                median_ns = statistics.median(samples)
                result["cases"].append(
                    {
                        "name": name,
                        "median_ms": median_ns / 1e6,
                        "effective_gib_s": sum(t.nbytes for t in tasks) / (1 << 30) / (median_ns / 1e9),
                        "host_staging_bytes": staging.numel() if name == "native_staging" else 0,
                        "native_stats_median": {key: statistics.median(s[key] for s in stats) for key in stats[0]},
                    }
                )
        finally:
            direct.close()
            native.close()
            region.close()
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
