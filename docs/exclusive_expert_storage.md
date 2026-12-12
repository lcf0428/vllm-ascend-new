# Exclusive Host/NPU expert storage

Enable the first version with:

```json
{
  "expert_offload_config": {
    "expert_offload": true,
    "exclusive_expert_storage": true,
    "num_device_experts": 32,
    "num_device_layers": 2,
    "h2d_backend": "torch",
    "cache_policy_enabled": true
  }
}
```

Keep `cpu_moe.enabled`, `enable_multi_card`, `expert_prefetch_enabled`, and
`prefill_split_gmm` disabled. The initial implementation requires TP=PP=DP=1,
the existing v1 runner, and quantized expert offload. Native shared MXFP4 CPU
weights are excluded because CPU MoE is excluded; the existing NPU-only
MXFP4 weight-paging representation remains supported when Host/device quant
dtypes match. Existing expert-offload restrictions still apply.

## Ownership and exchange

Without optional buffers, each layer with E experts and K occupied device
slots retains E-K
expert bundles. One additional Host bundle per distinct layout is shared
across layers as a rotating spare. A bundle includes w13, w2, and all stored
scales, offsets and scale biases. Device parameter addresses remain fixed.

Each layer's misses form one transaction. It prepares all descriptors, submits
ordered D2H(victim -> spare), H2D(incoming -> device slot) pairs on the same
load stream, refreshes derived scales, and waits once before committing
ownership. The incoming Host bundle becomes the next spare. There is no additional NPU weight staging allocation and no extra
Host-to-Host copy in decode. Optional NPU prefetch borrows existing slots.
Slot buffers are allocated before graph capture. Runtime descriptors resolve
the current Host owner; cached descriptors never retain old expert addresses.

The batch validates unique device slots and incoming IDs; every incoming
expert must be Host-owned at batch entry. For consecutive swaps A1/B1 and
A2/B2, the queue is `D2H(A1 -> spare), H2D(B1 -> slot1),
D2H(A2 -> old Host B1), H2D(B2 -> slot2)`. All fields of each direction are
submitted before the next direction. Do not group all D2H ahead of H2D:
that would overwrite B1 before it is read. Same-stream ordering preserves
each victim before its device slot is overwritten, and consumes each incoming
Host bundle before that allocation is reused as the next spare.

The pool lock covers planning, submission, completion and ownership commit,
including layers sharing an exchange spare. Preparation failures submit no
work. Submission/completion failures poison the pool, attempt to drain queued
work, and leave committed ownership maps unchanged; the worker must stop
because physical contents may already have changed. Successful nonempty
decode batches use one completion barrier instead of two per miss plus an
outer barrier. The graph's mapping upload remains after the callback returns.

Startup places experts directly: initial resident experts [0,K) go through the
original NPU weight loader and receive no Host weight or quantization buffers.
Only the remaining E-K experts allocate pinned Host buffers. Checkpoint copies
are synchronous by default, avoiding queued owned clones; gate/up scale
shards write directly into their final slices instead of retaining first-shard
copies. Host weight format conversion runs one expert at a time, so it never
stacks a complete layer on CPU or NPU. Scale/bias conversion replaces each
expert independently. The pool adopts those allocations without repinning or
constructing resident backups. Hot preload uses bounded exchanges, and Prefill
initialization reads resident experts D2D and missing experts H2D.

`[EXPERT-EXCLUSIVE] direct_placement=true conversion_batch_experts=1` reports
live pool bytes including exchange buffers. This removes the offloader's full
Host checkpoint duplicate and full-layer weight-conversion temporary. It does
not bound the upstream checkpoint loader's input tensors/page cache, NPU
allocator reservations, other model components, or the complete Prefill pool.
Measure RSS and NPU peak allocations separately on the serving machine.

## Per-layer Host cache and optional early backups

Enable a pure Host-copy cache with these `expert_offload_config` fields:

```json
{
  "exclusive_expert_storage": true,
  "exclusive_host_prefetch_enabled": true,
  "exclusive_host_cache_experts_per_layer": 2,
  "exclusive_host_prefetch_d2h": false,
  "expert_prefetch_enabled": false
}
```

`exclusive_host_cache_experts_per_layer` is a positive integer, default 2.
Every MoE layer reserves exactly this many complete pinned expert bundles before
capture. Layers have independent free slots and replacement queues: a busy layer
cannot consume or evict another layer's slots, even when their layouts match.
The runtime cache no longer accepts `exclusive_host_cache_size_mb`; replace it
with the per-layer expert count.

A bundle contains w13, w2, and all stored scales, offsets and scale biases.
For layer bundle sizes S_i and N slots per layer, the extra cache allocation is
`N * sum(S_i)`. The existing exchange spare per distinct layout is additional.
Startup logs report `experts_per_layer`, `layers`, and actual `cache_bytes`.
Required nonresident Host weights, Prefill pools and non-expert allocations are
outside this cache size. The separate startup loading pool continues to use
`exclusive_load_pool_size_mb`.

With `exclusive_host_prefetch_d2h=false`, reactive H2D retains the incoming
expert's existing Host source as a resident backup. At a later eviction, a valid
backup becomes the required Host source and reactive D2H is skipped. The pool
rotates preallocated buffers without a CPU-to-CPU weight copy or runtime weight
allocation. If the layer's cache is full, it replaces an unprotected redundant
copy from that same layer. Required Host sources are never discarded.
Initial NPU-only experts still require D2H on their first eviction.

This cache-only path does not clone prediction gate weights, allocate prediction
staging buffers, launch prediction kernels, copy predicted routes to Host, or
launch Host-prefetch callbacks. Ordinary reactive routing and its graph callback
remain authoritative. Next-layer prediction is used only when both
`exclusive_host_prefetch_enabled` and `exclusive_host_prefetch_d2h` are true.

To enable optional early backups, additionally set:

```json
{
  "exclusive_host_prefetch_d2h": true,
  "exclusive_host_prefetch_num": 2,
  "exclusive_host_prefetch_tokens": 1
}
```

This predicts the next MoE layer's demand and selects likely eviction victims,
without moving predicted incoming experts into NPU slots. Prediction is staged
after current-layer reactive loading and before its dispatch/GMM. Dedicated
per-target pinned buffers feed a Host callback. The callback reserves backup
slots from the target layer, queues D2H on the reactive load stream, and returns
without waiting so backup DMA can overlap current-layer computation.

`exclusive_host_prefetch_tokens` controls sampled token rows (default 1, bounded
by available rows). `exclusive_host_prefetch_num` caps predicted misses/victim
candidates (default 2, bounded by routing top-k). Both must be positive integers
and are independent of legacy `expert_prefetch_num` and `expert_prefetch_tokens`.
LRC selects cold victims when enabled; otherwise reverse physical-slot order is
used. Predictions protect likely victims' copies from that layer's replacement
queue. Actual routing and victim selection are not changed to force cache hits.

Pending backup bytes are valid only for later operations ordered on the same
load stream, never for unsynchronized CPU reads. At eviction, a cached victim
skips reactive D2H; otherwise the ordinary ordered D2H/H2D exchange is used.
All-hit layers need not wait for speculative reads before GMM. The transaction
lock covers preparation, submission, completion and ownership/cache commit.
Submission/completion failures terminate the worker instead of reusing uncertain
copies. This assumes immutable inference weights.

`[EXCLUSIVE-HOST-CACHE]` reports final counters at close; early-backup callbacks
also log periodically using `cache_stats_log_interval`:

- `cache_hits` / `saved_bytes`: reactive D2H avoided by victim backups.
- `backup_d2h` / `backup_bytes`: speculative D2H performed early (zero in cache-only mode).
- `reactive_d2h` / `reactive_bytes`: demand-time D2H still required.
- `retained`, `evicted`, `predictions`, `candidates`: cache/prediction activity.

Compare disabled, cache-only and early-backup modes with identical routing
workloads, per-layer expert counts, TPOT and profiler overlap. Early backup hides
latency only when independent computation overlaps it and can increase total D2H.

## Dynamic per-layer NPU prefetch buffers

To overlap next-layer H2D with current-layer computation, set:

```json
{
  "exclusive_expert_storage": true,
  "exclusive_host_prefetch_enabled": true,
  "exclusive_host_prefetch_d2h": false,
  "exclusive_npu_buffer_ratio": 0.125,
  "expert_prefetch_enabled": false
}
```

The ratio is a finite number in [0, 1), default 0. Each layer keeps all
K_i physical slots and has a buffer upper bound B_i = floor(K_i * ratio).
After actual routing G_i is known, its buffer budget is
min(B_i, max(0, K_i - |G_i|)). For K=32 and ratio=0.125 the maximum is four;
30 required experts leave at most two buffers, and 32 leave zero. Actual demand
can consume every slot. Neither num_device_experts nor offload_threshold changes.

Slots now have explicit resident, empty-buffer, or speculative-buffer roles.
The lifecycle has two separate phases:

1. After the current layer's real routing and reactive loads, retire only
   residents absent from that routing. A valid Host backup avoids copying;
   otherwise submit D2H into fixed Host spill space. This maintenance returns
   without a completion wait, allowing D2H to overlap the current layer's GMM.
   The callback removes retired experts from the mapping before its upload.
2. Prediction uploads Host experts ONLY into empty buffers. It does not evict
   residents and never submits D2H. If no buffers are available, skip prefetch.
   Host sources remain owned and valid until the target's actual routing.

A hit becomes a compute resident in the same physical slot and releases its
Host source as spill space. A wrong prediction is discarded using its retained
Host source, without D2H. DMA lifetime remains tracked after a role is discarded.
The first prediction may have no buffers: initial residents are not forcibly
removed until actual demand is known. Empty slots are also available to reactive
misses before any occupied resident is selected as a victim.

No extra NPU weight allocation or D2D promotion is needed. Before capture,
reserve B_i additional pinned Host expert bundles per layer, independently of
the optional Host shadow cache. These fixed spill allocations let unique NPU
weights survive after slots become empty; there are no runtime weight allocations.
The Host budget is the original E_i-K_i bundles, plus B_i spill bundles, optional
Host-cache bundles, and the existing rotating spare per layout. Actual Host
ownership rotates between those allocations. Startup logs spill_host_bytes and
includes it in host_bytes. Prediction gate copies and small route buffers are
additional ancillary allocations.

When any layer has a nonzero NPU buffer limit, H2D and derived scale updates
use load_stream, while maintenance, reactive evictions, and optional early
backups use a dedicated D2H stream created before capture. No additional
configuration is required. Ratio zero retains the legacy single-stream path.

ExclusiveTransferQueue tracks per-slot and per-Host-allocation leases, including
reads. Cross-stream wait_event dependencies prevent H2D from overwriting a slot
still being downloaded, D2H from overwriting a Host source still being uploaded,
and H2D from reading an incomplete Host download. Each expert has a completion
fence covering all fields and, for H2D, its derived scale refreshes. Fence identity
tracks transfer generations; completing an older copy cannot retire a newer one.
Events and tensor views remain referenced until completion.

Actual routing waits only for the H2D fences of its required experts and the
D2H predecessors of those transfers. Unrelated D2H remains asynchronous. ACL
Graph replay keeps the existing Host callback and mapping-upload boundary: the
callback waits for required payloads before returning. DMA streams must never
wait for that callback's compute-stream tail, which would create a cycle.
Prefill transitions, reconfiguration, shutdown, and partial-submission cleanup
still drain both DMA streams before releasing or repurposing allocations.

Logical empty slots may still have pending DMA. Speculative H2D selects only
ready empty slots and ready Host sources; otherwise it skips the prediction
rather than inserting a wait at the front of H2D's FIFO. Maintenance likewise
prefers ready slots and ready Host spill. Reactive exchanges use independently
available spill allocations as D2H destinations when possible, returning their
replacements only after the batch completes. This adds no Host or NPU weight
allocations. Without independent storage, rotating-spare reuse retains its
necessary H2D -> D2H dependency. Two streams permit independent directions to
overlap; they do not remove dependencies on the same physical memory.

Prediction runs before current-layer GMM with the existing
exclusive_host_prefetch_num/tokens candidate limits. It is independent of
exclusive_host_prefetch_d2h. Setting that flag to false disables optional early
Host backups; necessary empty-buffer maintenance and reactive evictions may
still perform D2H. Host early-backup mode shares prediction and uses the same
transfer leases. Cache-only, early-backup, and Host-cache-disabled modes remain
supported. Ratio zero preserves the previous behavior and allocates no spill
or NPU prediction resources. Existing exclusive-storage restrictions still apply.

The predictor never writes device log2phy. Actual routing validates the prior
published snapshot and rebases against pool ownership before the existing mapping
upload. All-hit computation only joins pending H2D when it needs those slots.
Prefill drains pending H2D AND refill/backup D2H before reading payloads.
Submission/completion failures poison the pool and stop the worker.

[EXCLUSIVE-NPU-BUFFER] reports per-layer limits, active speculative entries,
empty slots, and pending_d2h (tracked slot reads awaiting retirement, not a live
hardware query). Counters accumulate across all layers of this worker:

- predictions: target-layer prediction attempts, including empty plans.
- prefetched / h2d_bytes: submitted speculative H2D experts / payload bytes.
- hits / reclaimed: promoted / discarded predictions on the next real routing.
- zero_capacity: actual-demand windows leaving a zero buffer budget.
- prefetch_d2h: retained for log compatibility; always zero in this implementation.
- refill_batches / refill_d2h / refill_cached: maintenance batches, experts
  downloaded, and experts retired using existing Host backups.
- d2h_bytes: maintenance D2H payload, excluding reactive and early-backup D2H
  accounted in the Host-cache counters.

The bidirectional benchmark reports median wall times for four pairs of 32 MiB
copies per direction, comparing a shared stream against separate streams. It
checks payload integrity and reports timings without a hardware-dependent
speedup assertion. The gated-progress case holds unrelated D2H behind an event
and verifies required H2D finishes before the gate is released. Full-model TPOT
and a device timeline remain necessary for workload-level performance claims.

A larger ratio lowers ordinary resident-cache capacity while buffers are reserved,
and may cause more transfers. Compare TPOT and DMA overlap as well as prediction
hit rate; these counters alone do not establish a speedup.

Dependency-free delayed-DMA and full-capacity regressions:

```bash
python tests/ut/expert_offload/test_exclusive_npu_buffer.py -v
python tests/ut/expert_offload/test_exclusive_dual_stream.py -v
```

Small NPU eager/ACL-graph regressions without a checkpoint, parameterized
over early Host backups enabled/disabled:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_npu_buffer_graph.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_dual_stream.py
```

If model-download test dependencies such as modelscope are unavailable,
run the same small hardware cases directly without the broad E2E conftest:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python - <<'PYTEST'
import runpy
cases = runpy.run_path(
    "tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_npu_buffer_graph.py")
for early_d2h in (False, True):
    for capture in (False, True):
        cases["test_dynamic_npu_buffers_reclaim_full_capacity"](capture, early_d2h)
for capture in (False, True):
    cases["test_dynamic_npu_buffers_without_host_shadow_cache"](capture)
dual = runpy.run_path(
    "tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_dual_stream.py")
dual["test_required_h2d_progresses_while_unrelated_d2h_is_gated"]()
dual["test_bidirectional_copy_benchmark"]()
print("All eight NPU cases passed")
PYTEST
```

## Optional parallel checkpoint loading

The checkpoint-loading pool described below is separate from the runtime
Host-copy cache; neither option enables NPU weight staging.

To overlap checkpoint iteration with parallel transpose/copies into the final
Host buffers, add these fields to `expert_offload_config`:

```json
{
  "exclusive_expert_storage": true,
  "exclusive_load_pool_enabled": true,
  "exclusive_load_pool_size_mb": 1024
}
```

`exclusive_load_pool_enabled` defaults to `false`. When enabled it requires
exclusive storage. `exclusive_load_pool_size_mb` is a positive integer in MiB
(1 MiB = 1,048,576 bytes), default 1024. It limits one shared, startup-only CPU
staging arena across all layers, not a per-layer allocation. The arena is
ordinary CPU memory; the final expert Host buffers remain pinned.

The first eligible nonresident shard lazily allocates the configured arena.
The loader copies checkpoint data synchronously into a leased arena range,
then returns while one of the existing 32 workers writes the final Host
destination. Ranges are aligned to 64 bytes and reused only after the writer
completes. Worker tasks do not retain checkpoint tensors or mmap views. This
also applies to gate/up scale shards, which write disjoint final slices.
Resident experts bypass Host staging entirely.

If the arena is full or fragmented, the producer waits for completed writers
and coalesces free ranges. At most 128 tasks are pending. A single shard too
large for the configured arena is copied synchronously after prior writers
finish, without allocating an oversized temporary. Thus a very small pool
can reduce parallelism or cause synchronous fallbacks.

Loading finalization waits for all writes, propagates worker errors, releases
the arena, and restores torch intra-op threads before NZ conversion, Prefill
pool initialization, and graph capture. The runtime exchange spare pool is
separate and unchanged. This option accelerates checkpoint-to-Host loading;
it does not batch or parallelize the later per-expert NZ conversion.

`[EXCLUSIVE-LOAD]` logs report capacity, peak leased bytes, staged/fallback
shard counts and backpressure wait time. The arena allocation equals its
configured capacity once created; peak leased bytes are not total RSS. The
budget excludes checkpoint mappings/page cache, final Host/NPU weights,
thread stacks, packing/scale-operation temporaries, allocator retention and
Prefill storage. Synchronous loading now also records Host load-phase wall
time rather than reporting zero.

On the serving machine, compare both modes with the same checkpoint and
thread settings, including the final drain and NZ-conversion phases. A CPU
transpose-copy microbenchmark (no checkpoint or model required) is available:

```bash
python benchmarks/benchmark_exclusive_load_pool.py --pool-size-mb 1024
```

It checks copied values and reports synchronous/pooled wall time including
drain, copy throughput, and peak staging leases. It excludes SSD I/O and NZ
conversion, so full-model startup timing and RSS still need separate checks.

## Prefill and graph execution

The original complete Prefill pool remains allocated. Resident experts are
copied D2D from decode slots; missing experts are copied H2D from current Host
owners. This automatically enables `prefill_delta_load`. Prefill copies are
synchronous in this version; the background layer-loading pipeline is disabled
so a Host source cannot be recycled while a Prefill reader is outstanding.
Prefill does not change long-lived ownership. Its temporary duplicate weights
are additional memory, so total memory is one persistent copy plus the full
Prefill pool and exchange buffers.

Small-batch decode keeps the existing ACL graph Host callback mechanism.
Every replay observes fresh Top-K IDs, exchanges experts on the load stream,
and publishes the new mapping before dispatch/GMM. Eager transfer errors
propagate. A replay callback failure terminates the worker: returning from a
partially destructive swap could otherwise silently execute incorrect weights.
Large-batch Prefill remains eager under the existing threshold/capture rules.

## Validation

Dependency-free orchestration tests:

```bash
python tests/ut/expert_offload/test_exclusive_pool.py -v
python tests/ut/expert_offload/test_load_buffer_pool.py -v
python tests/ut/expert_offload/test_exclusive_host_prefetch.py -v
```

Small NPU startup regression without loading a checkpoint. It checks that
resident MXFP4 slots already converted by the quantization loader retain
their allocations, strides and format when the manager finalizes them.
Both numeric format 29 and named `FRACTAL_NZ_C0_16` are recognized:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_expert_graph.py::test_mxfp4_finalization_preserves_real_nz_slots
```

Hardware tests also cover eager and graph-replayed swaps, including quant metadata:

```bash
pytest -v tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_expert_graph.py
pytest -v tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_load_pool.py
```

Before deployment, compare the same quantized model with the option disabled
and enabled in eager and graph modes. Alternate prompts to force repeated
evictions and reloads; include multiple prefill/decode transitions. Compare
outputs and live Host allocation bytes, measure startup peak separately, and
profile both D2H and H2D. The swap tests use plain byte tensors; the NZ startup
test checks format preservation only. Actual NZ/MXFP4 model execution must
additionally validate physical layout roundtrips.

## Optional asynchronous Host planning and buffer maintenance

Set `expert_offload_config.exclusive_async_host_enabled=true` to move
next-layer prediction planning and current-layer empty-slot maintenance onto
one private Host worker. The default is `false`, which retains the existing
inline callback implementation. This option requires exclusive expert storage;
it is independent of the Host-cache and NPU-buffer settings.

The stream-ordered prediction callback only snapshots the small CPU prediction
tensors and submits a job. It does not plan or submit weight transfers. Every
job owns its prediction snapshot, including across queued graph replays and
different captured batch sizes. The worker uses DMA `SyncLaunchStream` objects
created before capture: background commands cannot become trapped in the global
taskqueue behind a blocked compute callback.

A reactive callback joins queued Host work for **its own layer before acquiring
the pool lock**, then retains the existing per-slot/per-Host-allocation transfer
fences and required-payload joins. Background maintenance protects the latest
actual routing. Its D2H reads therefore cannot target an expert used by the
current GMM, and the next overwrite of that slot still depends on the D2H fence.
A late prefetch may still delay its target layer; unrelated background DMA is
not drained on every decode callback.

The worker never writes the shared captured `log2phy_h` staging tensor.
Maintenance retains the mapping snapshot preceding logical retirement in
`npu_mapping_before`; the next reactive callback accepts that snapshot and
rebases the mapping from committed pool ownership. Shutdown and eager Prefill
transitions synchronize all producer streams in the current process/device
while the worker remains alive, then drain Host jobs and DMA before reading or
releasing expert storage. This also covers replay launched from another stream;
the process/device barrier is never used in the ordinary decode callback.
Worker failures poison the pool and are propagated to reactive/lifecycle
barriers instead of publishing partially updated weights.

The single-weight launcher exposes the same switch without changing defaults:

```bash
# Existing path
bash /data/l00955465/single_weight/run_single_weight.sh --exclusive-async-host false

# Background Host planning/maintenance
bash /data/l00955465/single_weight/run_single_weight.sh --exclusive-async-host true

# Inspect the choice without starting the service
bash /data/l00955465/single_weight/run_single_weight.sh --exclusive-async-host true --print-exclusive-config
```

The switch only changes Host scheduling. In particular, it does not disable
NPU prefetch when `exclusive_npu_buffer_ratio > 0`. Keep all other settings
identical when comparing the old and new scheduling paths.

Targeted regressions:

```bash
python tests/ut/expert_offload/test_exclusive_host_worker.py
python tests/ut/expert_offload/test_exclusive_pool.py
python tests/ut/expert_offload/test_exclusive_dual_stream.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_async_host.py
```

The NPU regression covers a deliberately blocked prefetch planner and refill
worker (current graph computation must still finish), repeated eager and graph
routing with correct/incorrect predictions, full-capacity reclaim, Host-cache
and early-D2H combinations, two-layer queued graph replays, fixed weight
addresses, quantization metadata, and Decode/Prefill/Decode transitions.


## Optional Host submission fast path

Set `expert_offload_config.exclusive_host_fast_path_enabled=true` to reduce
Python descriptor construction and required-payload completion calls.
The default is `false`, preserving the existing exclusive submission/wait path.
The option requires `exclusive_expert_storage=true`; it is independent of
Host-cache, early-D2H, NPU-buffer and asynchronous-Host switches.

```json
{
  "expert_offload": true,
  "exclusive_expert_storage": true,
  "exclusive_host_fast_path_enabled": true
}
```

Source views are keyed by physical Host tensor identity and reshape layout,
rather than the logical expert ID. Destination views remain keyed by layer,
slot and field. Existing storage/layout signatures invalidate replaced
allocations; a noncontiguous reshape that would copy is still rebuilt.
Views retain their owners and observe in-place payload updates.

Immutable H2D and D2H tasks are reused for physical source/destination pairs.
Each device slot retains at most four recently used Host/layout batch pairs. This avoids
an experts-by-slots task table, allocates no additional weight buffers, and
never mutates descriptors held by outstanding DMA. Initialization and close
clear the caches after the existing stream drains.

On the dual-stream path, each submitted fence receives a monotonic sequence.
A required-payload join synchronizes the latest **required** event per FIFO,
then marks earlier required fences complete. Demand-list order is irrelevant;
later unneeded work is not included. Every original slot and physical-Host
read/write lease and cross-stream event remains in place, including rotating
spare H2D-to-D2H edges. The optimization does not replace resource events with
one global event or drain unrelated background D2H. Failure poisoning and
partial-submission cleanup remain unchanged.

```bash
# Original path (also the default)
bash /data/l00955465/single_weight/run_single_weight.sh --exclusive-host-fast-path false

# Optimized descriptors and required FIFO joins
bash /data/l00955465/single_weight/run_single_weight.sh --exclusive-host-fast-path true

# Inspect the selected configuration without starting a service
bash /data/l00955465/single_weight/run_single_weight.sh --exclusive-host-fast-path true --print-exclusive-config

python -m unittest discover -s tests/ut/expert_offload -p 'test_exclusive*.py'
pytest -q --confcutdir=tests/e2e/nightly/single_node/ops/singlecard_ops \
    tests/e2e/nightly/single_node/ops/singlecard_ops/test_exclusive_host_fast_path.py
python benchmarks/benchmark_exclusive_host_fast_path.py --iterations 1000
```

The benchmark measures descriptor preparation only (including a working set
larger than the bounded task cache), not model TPOT. Compare fresh full-model
profiling with identical routes and settings before claiming an end-to-end gain.

The descriptor-only microbenchmark on Ascend 950PR (3,000 preparations per
repeat, seven repeats) measured approximately 14.8 -> 9.3 microseconds for a
two-buffer working set, with hot task allocations dropping from eight to zero.
A cyclic 16-buffer working set that misses the four-pair cache measured
14.8 -> 17.0 microseconds. Cache reuse therefore matters; the switch is an A/B
option, and these numbers do not establish full-model TPOT improvement.

## Startup quantization layout prepack

Set `exclusive_quant_layout_prepack_enabled` in `expert_offload_config`:

```json
{
  "expert_offload": true,
  "exclusive_expert_storage": true,
  "exclusive_quant_layout_prepack_enabled": true
}
```

The switch is a boolean, defaults to `false`, and requires
`exclusive_expert_storage=true`. With `false`, Host quant buffers and typed
copies retain the existing behavior. It is independent of
`exclusive_host_fast_path_enabled` and `exclusive_async_host_enabled`.

With `true`, finalization reshapes/reorders each nonresident expert's
scale/offset/scale-bias buffer on CPU to match the device's logical shape and
physical strides. This happens before hot preload, Prefill initialization,
Host workers and graph capture. At most one extra quant tensor is live while
repacking; resident device parameters and their addresses are unchanged.
Exchange spares, per-layer Host caches and NPU-prefetch spill buffers preserve
the same strides. Pool layout keys include strides to prevent incompatible
cross-layer spare reuse.

Decode H2D/D2H and Prefill H2D/D2D use storage slices only for equal dtype,
shape and strides with a dense non-overlapping layout. Storage offsets are
respected, including nonzero device slots. Unsupported or mismatched layouts
keep typed copies. This removes the runtime MXFP scale layout transpose from
eligible transfers; it does not remove intentional scale dtype conversions or
change NZ weight packing. The startup log
`[EXCLUSIVE-QUANT-LAYOUT] enabled=True repacked_tensors=...` reports the mode.

Validate with identical service arguments and routes, toggling only this
switch. Compare output correctness and TPOT, and inspect the H2D/D2H streams
for `Transpose` kernels. Device kernel durations summed across streams are
not a prediction of wall-clock latency improvement.


### Callback-free prediction mailboxes (opt-in)

Set `expert_offload_config.exclusive_prefetch_mailbox_enabled=true` to remove
the exclusive prediction HostFunc from the compute stream. Default: false.
The configuration requires `exclusive_async_host_enabled=true`,
`exclusive_npu_buffer_ratio > 0` with at least one actual buffer slot, and
`exclusive_host_prefetch_d2h=false`. It supports the existing single-card
Torch transport and sequential model graph replay. Concurrent replay of the
same manager on multiple streams is unsupported.

| Mailbox | Async Host | Execution |
| --- | --- | --- |
| false | false | Original inline Host callback |
| false | true | Original ordered snapshot callback and private worker |
| true | true | Callback-free metadata publication and private worker |
| true | false | Configuration error |

The prediction kernels and small prediction D2H copies stay on compute.
An odd sequence publication precedes payload writes; an even publication
follows them on the same stream. A private C++ reader snapshots coherent
x86_64 pinned memory and validates the sequence again. There is no HostFunc,
consumer acknowledgement, external-event wait or graph-tail prefetch join.
Each capture site has independent staging storage; eager shapes reuse their
own sites. The fixed bank allows 64 sites per layer and stores metadata only.

Per-layer int64 demand counters are shared across all graph sizes and advance
on the device on every actual routing invocation. Predictions carry the next
demand epoch. Routing closes that epoch under the pool lock before planning.
Uncommitted late predictions are dropped; ownership and upload fences of
committed copies are published in the same critical section. Routing retains
only the required weight fences, without joining optional CPU jobs.
Maintenance is also epoch-tagged, so an old refill cannot retire a new route.
Optional tasks coalesce to at most one queued job per layer/task kind plus
one active job. Busy pools or unavailable resources cause speculation to yield.

The native source is shipped in the package and built once per manager using
`c++ -std=c++17` in a process-private temporary directory before capture.
No external user library, CPU affinity, taskqueue setting or server-wide
environment is changed. It adds a native polling consumer and reuses the
existing Host planning worker. Cold phase transitions pause dispatch while
draining worker/DMA; shutdown retires producers before freeing pinned buffers.

Deployment example (inside the container):

```bash
bash /data/l00955465/single_weight/run_single_weight.sh   --exclusive-async-host true --exclusive-prefetch-mailbox true
```

The launcher defaults the new option to false. Its async option now controls
the actual JSON rather than being ignored by a hardcoded true; its default
remains true to preserve the previous effective service behavior.
`--print-exclusive-config` checks the combination without starting vLLM.

Validation includes native snapshot/epoch tests, blocked-consumer and
blocked-worker graph tests, repeated graph-size changes, and exact expert
weight/scale checks with both descriptor paths. Use
`benchmarks/benchmark_exclusive_prefetch_mailbox.py` for a metadata-only
comparison; this does not measure model TPOT or guarantee an end-to-end gain.
