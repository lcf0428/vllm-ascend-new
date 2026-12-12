"""Expert Offload Manager — manages CPU-side expert weights and NPU paging."""

import atexit
import ctypes
import json
import logging
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.expert_offload.cpu_prefetch_diagnostics import (
    CpuPrefetchTrace,
    NullCpuPrefetchTrace,
)
from vllm_ascend.expert_offload.cpu_prefetch_diagnostics import (
    Phase as CpuPrefetchPhase,
)
from vllm_ascend.expert_offload.decode_stats import get_decode_stats
from vllm_ascend.expert_offload.exclusive_copy import EXCLUSIVE_COPY_TASK_VARIANTS, ExclusiveCopyDescriptorCache
from vllm_ascend.expert_offload.exclusive_host_worker import ExclusiveHostWorker
from vllm_ascend.expert_offload.exclusive_transfer import ExclusiveTransferFence, ExclusiveTransferQueue
from vllm_ascend.expert_offload.expert_predictor import maybe_create_driver
from vllm_ascend.expert_offload.h2d_transfer import (
    CopyDirection,
    H2DCopyTask,
    HostPointerSource,
    TorchCopyH2DTransport,
    create_h2d_transport,
)
from vllm_ascend.expert_offload.load_buffer_pool import LoadBufferPool
from vllm_ascend.expert_offload.lrc_policy import LRCExpertCachePolicy
from vllm_ascend.expert_offload.native_mxfp4_h2d import NativeExpertUploadTask, NativeMXFP4H2DTransport
from vllm_ascend.expert_offload.quant_layout import dense_quant_storage, quant_copy_views
from vllm_ascend.ops.fused_moe.experts_selector import (
    commit_expert_substitutions,
    maybe_prune_topk_experts,
    plan_expert_substitutions,
    substitute_experts_device,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

_SUBSCRIBED_COMPUTE_STREAMS = set()


def get_subscribed_compute_streams() -> set:
    return _SUBSCRIBED_COMPUTE_STREAMS


def _stable_int_checksum(values) -> int:
    """Return a deterministic checksum for small CPU-side integer tensors.

    Python's hash is process-randomized, so it cannot be compared across EP
    ranks. This helper is used only under ``moe_offload_debug`` and avoids an
    extra distributed collective in the decode path. Adding two preserves the
    distinction between the ``-1`` log2phy sentinel and physical slot zero.
    """
    flat = values.reshape(-1).tolist() if hasattr(values, "reshape") else values
    return sum((index + 1) * (int(value) + 2) for index, value in enumerate(flat))


def _stable_float_checksum(values, scale: int = 1_000_000) -> int:
    """Deterministic fixed-point checksum for cross-rank debug comparison."""
    flat = values.reshape(-1).tolist() if hasattr(values, "reshape") else values
    return sum((index + 1) * round(float(value) * scale) for index, value in enumerate(flat))


def _expert_weight(layer, name: str):
    """Resolve an expert weight tensor, packed-aware.

    ascend w4a8_mxfp4 with ``use_weight_packed=True`` (e.g. Kimi-K3 routed via
    compressed-tensors) stores weights as ``w13_weight_packed`` / ``w2_weight_packed``;
    otherwise plain ``w13_weight`` / ``w2_weight``. Scales (``*_scale``) are never
    packed. Return whichever attribute exists.
    """
    packed = getattr(layer, name + "_packed", None)
    if packed is not None:
        return packed
    return getattr(layer, name)


class ExpertOffloadManager:
    """Singleton manager for expert weight offloading.

    Stores all expert weights on CPU and pages the needed experts to NPU
    during forward based on routing topk_ids.
    """

    _instance: "ExpertOffloadManager | None" = None

    # Parallel weight-load pool. The strided transpose-copy in load_w13/
    # load_w2 is single-threaded (~0.2 GB/s into pinned memory); fanning the
    # ~99k shard copies out over this many workers hits ~2-4 GB/s.
    _LOAD_POOL_WORKERS = 32
    # Bound on in-flight futures before a partial drain (releases owned clones
    # early so transient memory stays small). >> workers, so no starvation.
    # 128 (= 4x workers): for big MoE (Kimi-K3 1.5T) the old 2048 piled ~0.8T
    # of owned clones on top of the 1.5T pinned buffer → host peak ~2.3T (near
    # the 2.9T limit). 128 bounds in-flight clones to ~50G with no throughput
    # loss (pool still runs 32-wide; only the drain point is denser).
    _LOAD_POOL_DRAIN_EVERY = 128
    # Keep the worker barrier dense for host-memory safety, but report loading
    # progress much less frequently. A final aggregate is always logged by
    # _finalize_offload, so small models do not need intermediate progress.
    _LOAD_PROGRESS_LOG_EVERY = 4096
    _DEBUG_EXPERT_SAMPLE_LIMIT = 16

    @classmethod
    def get_instance(cls) -> "ExpertOffloadManager":
        assert cls._instance is not None, "ExpertOffloadManager not initialized"
        return cls._instance

    def __init__(self, vllm_config: VllmConfig):
        from vllm_ascend.ascend_config import get_ascend_config

        self.offload_config = get_ascend_config().expert_offload_config
        self._exclusive_pool = None
        self._exclusive_prediction_buffers = {}
        if self.offload_config.exclusive_expert_storage:
            parallel = vllm_config.parallel_config
            if any(size != 1 for size in (
                parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size
            )):
                raise ValueError("exclusive_expert_storage currently requires TP=PP=DP=1")
        if get_ascend_config().benchmark_route_stats_enabled is True:
            if getattr(vllm_config.scheduler_config, "async_scheduling", False) is True:
                raise ValueError("benchmark_route_stats_enabled currently requires --no-async-scheduling for exact final-step acceptance")
            if self.offload_config.expert_prefetch_enabled:
                # Ablation measurement: keep counting with prefetch on. The
                # pre/post snapshots then include prefetch-migrated experts, so
                # the reported hit rate is the EFFECTIVE residency each forward
                # actually observed (prefetch benefit included) — the metric the
                # ablation compares across prefetch on/off runs.
                logger.warning("[BENCH-ROUTE-STATS] expert_prefetch_enabled=True: hit rates are effective (include prefetch-migrated experts)")
        cpu_config = self.offload_config.cpu_moe
        self._native_shared_weights = cpu_config.enabled and cpu_config.weight_format == "native_mxfp4"
        self._native_owners = {}
        self._native_loaded = {}
        self._native_tp_size = vllm_config.parallel_config.tensor_parallel_size
        if self._native_shared_weights and (
            self.offload_config.enable_multi_card
            or self._native_tp_size != 1 or cpu_config.threadpool_count != 1
        ):
            raise ValueError("Shared native MXFP4 requires single-card offload and one NUMA pool")
        # The minimum capacity is the conservative global dispatch threshold;
        # actual weight and placement sizes are resolved per MoE layer.
        self.num_device_experts = min(self.offload_config.num_device_experts_list)
        # topk: 标准 MoE 用 num_experts_per_tok;Kimi-K3 用 num_experts_per_token(在 text_config)
        _hf = vllm_config.model_config.hf_config
        _tc = getattr(_hf, "text_config", None)
        self.topk = (
            getattr(_hf, "num_experts_per_tok", None)
            or getattr(_hf, "num_experts_per_token", None)
            or getattr(_tc, "num_experts_per_tok", None)
            or getattr(_tc, "num_experts_per_token", None)
        )
        assert self.topk, "offload: cannot find num_experts_per_tok/num_experts_per_token on hf_config/text_config"
        self.topk = int(self.topk)
        self.offload_threshold = self.num_device_experts // self.topk

        # Multi-card EP offload (stages 1-2). ep_rank/ep_size are resolved
        # lazily on first read because the EP process group is not initialized
        # yet at manager construction time (model_runner.__init__ runs before
        # init_distributed_environment completes).
        self.enable_multi_card = self.offload_config.enable_multi_card
        self._ep_size = 1
        self._ep_rank = 0
        self._ep_info_resolved = False
        # Multi-card decode resident cache: per layer_idx, {slot: expert_id} of
        # the experts currently loaded in THIS rank's device slots. Used to turn
        # the per-step full H2D into skip-on-hit (only load misses) and to log
        # hit/miss. Keyed by slot (the planner assigns expert->slot via log2phy,
        # so a hit = same expert already in the same slot).
        self._mc_resident = {}
        # Two-timescale LRU: per-step local freq tracking + every-N-step gloo
        # all_reduce -> global hotness. Stable-slot placement uses prev_log2phy
        # (keep experts on same rank in their slot) + hotness (order new experts).
        self._mc_prev_log2phy = {}  # layer_idx -> prev step's log2phy (CPU)
        # LRC hotness policy (same one single-card uses: recent freq + EMA +
        # age), fed the GLOBAL active set each step. Built lazily in
        # _gather_global_counts_and_hotness. Replaces the old crude local-freq
        # + 32-step all_reduce hotness, which was stale and had no EMA/age.
        self._mc_lrc = None

        # Per-layer cap on experts actually H2D-loaded by _do_prefetch: only
        # the top-N highest-confidence predicted experts are loaded, the rest
        # are left to update_weights()'s reactive fallback. Clamped to
        # [1, topk]; >topk has no extra effect since the router selects at
        # most topk experts per token.
        self.expert_prefetch_num = self.offload_config.expert_prefetch_num
        # Single-card transfer cap only. _update_weights_multi_card never reads
        # it: multi-card re-plans the layer's whole global placement and loads
        # whatever that implies, so it has no per-layer transfer budget.
        self.prefetch_topk = max(1, min(self.topk, self.expert_prefetch_num))
        # How many tokens to predict from
        self.prefetch_tokens = max(1, self.offload_config.expert_prefetch_tokens)

        # CPU weight buffers (post-transpose format, matching device after
        # process_weights_after_loading):
        #   w13 per expert: [hidden_size, w13_up_dim]
        #   w2 per expert:  [intermediate_size_per_partition, hidden_size]
        self.w13_weights_cpu: list[list[torch.Tensor]] = []
        self.w2_weights_cpu: list[list[torch.Tensor]] = []

        # Registered AscendFusedMoE layers, indexed by moe_instance_id order
        self.moe_layers: list = []

        # CPU buffers for quantized model scale/offset parameters.
        # Keyed by attr_name (e.g. "w13_weight_scale", "w2_weight_offset").
        # Each value is a list of layers, each layer is a list of expert tensors.
        self.scale_cpu_buffers: dict[str, list[list[torch.Tensor]]] = {}
        self.offset_cpu_buffers: dict[str, list[list[torch.Tensor]]] = {}
        self.scale_bias_cpu_buffers: dict[str, list[list[torch.Tensor]]] = {}

        # Temporary per-expert storage for w13 scale/offset shard assembly.
        # Key: (layer_moe_idx, expert_id, attr_name), value: first shard.
        # Scale/offset arrive as w1 + w3 shards; we stash one until the
        # other arrives, then assemble and copy into scale_cpu_buffers.
        self._scale_shard_temp: dict[tuple[int, int, str], torch.Tensor] = {}

        self.num_device_layers = self.offload_config.num_device_layers
        self.num_total_experts = None  # set in init_layer_cpu_buffers
        self.cache_policy: LRCExpertCachePolicy | None = None
        self.cache_requests: list[int] = []
        self.cache_hits: list[int] = []
        self.cache_misses: list[int] = []
        self.cache_calls: list[int] = []
        self.last_hit_experts: list[list[int]] = []
        self.last_miss_experts: list[list[int]] = []
        # decode-statistics collector, resolved in _finalize_offload.
        self._stats = None
        self._benchmark_route_counters = None
        spec_config = vllm_config.speculative_config
        self._benchmark_service_config = {
            "model": vllm_config.model_config.model,
            "speculative_method": getattr(spec_config, "method", None),
            "num_speculative_tokens": getattr(spec_config, "num_speculative_tokens", 0),
        }
        # prefetch -> reactive handoff for the prefetch-accuracy fractions.
        self._prefetch_stats_pending: dict[int, tuple] = {}

        # Master debug switch for expert-offload diagnostics — UPDATE-W cache
        # trace, per-prefill-load logs, prefetch/update slot shortfalls.
        # Flipping it on surfaces them at info level (no need for global
        # VLLM_LOGGING_LEVEL=DEBUG).
        self._debug = self.offload_config.moe_offload_debug
        self._prune_activity_logged = False
        self._prune_debug = self.offload_config.experts_pruning_debug
        # Graph/collective diagnostics. Host callbacks may execute on report
        # threads, so keep the counters under a small CPU-only lock. These
        # fields are touched only when moe_offload_debug is enabled and never
        # read device tensors or introduce another distributed collective.
        self._mc_debug_lock = threading.Lock()
        self._mc_debug_schedule_seq = 0
        self._mc_debug_callback_seq = 0
        self._mc_debug_collective_seq = 0
        self._mc_debug_active_callbacks = 0
        self._mc_debug_layer_calls: dict[tuple[int, bool], int] = {}

        # Diagnostic: wall time of the Host weight-load phase (safetensors
        # → pinned CPU buffers), including synchronous exclusive loading.
        self._weight_load_secs: float = 0.0
        self._weight_load_calls: int = 0

        # Deferred weight-load pool. load_w13/load_w2/_load_scale_shard clone
        # loaded_weight synchronously (while the safetensors mmap is still
        # mapped) and submit the strided transpose-copy to this pool. The
        # deferred copy reads the owned clone, so it stays correct after the
        # safetensors mmap is unmapped (which happens before _finalize_offload).
        # drain_load_pool() is called from _finalize_offload before the buffers
        # are read by process_weights_after_loading().
        self._load_pool: ThreadPoolExecutor | None = None
        self._exclusive_load_pool: LoadBufferPool | None = None
        self._load_futures: list = []
        self._load_phase_start: float = 0.0
        self._saved_num_threads: int | None = None

        ExpertOffloadManager._instance = self

        self.load_stream = torch_npu.npu.Stream()
        self._exclusive_d2h_stream = None
        self._exclusive_host_worker = None
        self._exclusive_prefetch_mailbox = None
        # Side stream for the prefill delta D2D tasks (decode slots -> pool):
        # they write expert rows disjoint from the H2D batch on the load
        # stream, so they run in parallel with it and join back before the
        # fp32-scale refresh / host sync in _prefill_load_layer.
        self._prefill_d2d_stream = torch_npu.npu.Stream()
        # MemFabric SHARED initialization is collective and needs the EP group,
        # so defer it until the first layer allocates Host expert buffers.
        self.h2d_transport = None
        if not (self.offload_config.h2d_backend == "memfabric" and self.enable_multi_card):
            self.h2d_transport = self._create_h2d_transport()
        self._shared_h2d_sources = {}
        self._shared_h2d_sources_ready = False
        logger.info(
            "[EXPERT-OFFLOAD-H2D] backend=%s mode=%s memfabric_pool_size_gib=%d",
            self.offload_config.h2d_backend,
            ("shared" if self.enable_multi_card else "local")
            if self.offload_config.h2d_backend == "memfabric"
            else "copy",
            self.offload_config.memfabric_pool_size_gib,
        )

        self._init_prefill_pool_state()
        self._is_prefetch: bool = False
        self._init_prefetch_state()

    def _init_prefill_pool_state(self) -> None:
        """Prefill-pool attribute init (ndl layers × all experts on NPU)."""
        # Prefill pool: ndl layers × all experts on NPU, shared round-robin
        self._prefill_w13: list[torch.Tensor] = []
        self._prefill_w2: list[torch.Tensor] = []
        self._prefill_w13_scale: list[torch.Tensor] = []  # W8A8 / W4A8_DYNAMIC
        self._prefill_w13_scale_fp32: list[torch.Tensor] = []  # W8A8
        self._prefill_w13_offset: list[torch.Tensor] = []  # W8A8
        self._prefill_w2_scale: list[torch.Tensor] = []  # W8A8 / W4A8_DYNAMIC
        self._prefill_w2_offset: list[torch.Tensor] = []  # W8A8
        # W4A8_DYNAMIC scale_bias (float32), per-channel new_quant_version only.
        # Allocated lazily in create_prefill_pool when the layer has
        # w13_scale_bias / w2_scale_bias parameters.
        self._prefill_w13_scale_bias: list[torch.Tensor] = []
        self._prefill_w2_scale_bias: list[torch.Tensor] = []
        self._prefill_log2phy: torch.Tensor = None  # identity [0..127]
        self._prefill_initialized: bool = False
        self._skip_prefill: bool = False  # set during profile runs
        # Prefill expert-paging state: expert weights are immutable after
        # finalize, so a pool slot stays valid until a different model layer
        # overwrites it (round-robin p = L % ndl).
        # _prefill_pool_owner[p] = model layer_idx currently held by pool
        # slot p, or -1 when the slot content is unknown.
        self._prefill_pool_owner: list[int] = []
        # Per-layer host copy of the decode-pool residency (int32 [ntotal],
        # decode slot or -1), captured by the last prefill load of that layer
        # and re-uploaded on demand for the split-GMM path.
        self._prefill_residency_host: dict[int, torch.Tensor] = {}
        # --- prefill load pipeline (prefill expert paging) ---
        # 2-slot pipeline: compute / next-layer load.  Pending per-slot load
        # events (pool slot H2D/D2D completed); a prefill layer joins its
        # slot's event before the GMM reads the pool.
        self._prefill_slot_load_done: dict[int, "torch_npu.npu.Event"] = {}
        # Which layer each slot's pending load is for (consumer-side marker:
        # cleared after the joining layer consumed it).
        self._prefill_slot_load_target: dict[int, int] = {}
        # --- prefill pipeline staging (see _prefill_pipe_update) ---
        # update(L) stages layer L+1's residency D2H non-blockingly on the
        # compute stream (overlapping GMM(L)); on_prefill_layer_done(L)
        # waits it, publishes the mirror and kicks the next load.  A compute
        # event recorded after the slot join is handed to that kick so the
        # load stream cannot overwrite a slot the compute stream may still
        # be reading.
        self._pipe_stage_h: torch.Tensor | None = None  # pinned [ntotal]
        self._pipe_stage_evt = None
        self._pipe_stage_layer: int = -1
        self._pipe_comp_evt = None

    def _init_prefetch_state(self) -> None:
        """Next-layer expert-prefetch infrastructure init."""
        # Next-layer expert prefetch infrastructure
        self._prefetch_stream = torch_npu.npu.Stream()
        self._device_prefetch_candidates = {}
        self._device_prefetch_graph_refs = []
        self._device_prefetch_init_ready = None
        self._cpu_prefetch_dispatcher = None
        self._cpu_prefetch_dma_stream = None
        diag_library_path = "/mnt/sdc/y50063808/cpu_dma_dispatch_20261025/libcpu_prefetch_diag.so"
        if os.path.isfile(diag_library_path):
            self._prefetch_trace = CpuPrefetchTrace(
                library_path=diag_library_path,
                output_root="/mnt/sdc/y50063808/cpu_dma_dispatch_20261025",
            )
        else:
            logger.warning(
                "[PREFETCH-CPU-DIAG] native library not found: %s; "
                "using no-op diagnostics",
                diag_library_path,
            )
            self._prefetch_trace = NullCpuPrefetchTrace()
        # NPU copy of gate weights for graph-capturable on-device prediction
        # (predict_next_layer_experts_npu). Kept in fp32.
        self._gate_weights_npu: list[torch.Tensor | None] = []

        # Prefetch state: _prefetch_state_lock guards _prefetch_layer_npu_event,
        # which is shared by the forward thread and the graph host callback.
        self._prefetch_state_lock = threading.Lock()
        self._prefetch_layer_npu_event: dict[int, torch_npu.npu.Event] = {}

        # Pinned CPU staging buffer for graph-mode prefetch: trigger_next_
        # layer_prefetch stages the next layer's log2phy here with
        # non_blocking D2H around the host callback, mirroring update_weights
        # (blocking .cpu() on a live graph tensor would deadlock on replay).
        # Allocated lazily in _finalize_offload (num_total_experts is only
        # known after MoE layers register).
        self._prefetch_log2phy_h: torch.Tensor | None = None
        self._prefetch_log2phy_np = None

        # MoE-layer indices whose routing comes from a tid2eid table.
        # Filled in _finalize_offload; used by trigger_next_layer_prefetch to
        # keep the hash targets on this driver even when a trained predictor is configured.
        self._hash_layer_indices: frozenset[int] = frozenset()

        # the trained-predictor prefetch method, or None to leave
        # every target to the heuristic ("fate") method. Created HERE — before
        # the model is built — so decoder layers can resolve their capture site during construction
        self.expert_predictor = maybe_create_driver(self)

        # Prefetch-stall timing. Per-layer device event pairs bracketing the
        # join in update_weights[_multi_card]
        self._pf_wait_timing = bool(self.offload_config.expert_prefetch_wait_timing)
        self._pf_wait_begin: list = []
        self._pf_wait_end: list = []
        self._pf_wait_armed: list[bool] = []
        # Measured cost of the instrument itself (ms), subtracted from every
        # sample so pf_wait reports the stall and not the two event records
        # that bracket it. Calibrated in _finalize_offload.
        self._pf_wait_bias = 0.0
        self._pf_wait_ok = 0  # successful elapsed_time reads
        self._pf_wait_fail = 0  # failed reads; first one logs
        self._pf_wait_probed = False

    def _resolve_ep_info(self) -> None:
        """Lazily resolve ep_rank/ep_size from the EP group on first access.

        No-op (stays ep_size=1, ep_rank=0) when ``enable_multi_card`` is False,
        so the single-card path is unchanged.
        """
        if self._ep_info_resolved:
            return
        if self.enable_multi_card:
            from vllm.distributed.parallel_state import get_ep_group

            ep_group = get_ep_group()
            self._ep_size = ep_group.world_size
            self._ep_rank = ep_group.rank_in_group
        self._ep_info_resolved = True

    @property
    def ep_size(self) -> int:
        self._resolve_ep_info()
        return self._ep_size

    @property
    def ep_rank(self) -> int:
        self._resolve_ep_info()
        return self._ep_rank

    def _create_h2d_transport(self):
        enable_shared = self.offload_config.h2d_backend == "memfabric" and self.enable_multi_card
        return create_h2d_transport(
            self.offload_config.h2d_backend,
            device_id=torch_npu.npu.current_device(),
            memfabric_pool_size_gib=(self.offload_config.memfabric_pool_size_gib),
            memfabric_log_level=self.offload_config.memfabric_log_level,
            enable_multi_card=enable_shared,
            world_size=self.ep_size if enable_shared else 1,
            rank_id=self.ep_rank if enable_shared else 0,
        )

    # ------------------------------------------------------------------ #
    #  Lifecycle: called during model init and after weight loading       #
    # ------------------------------------------------------------------ #

    def num_device_experts_for_layer(self, layer_idx: int) -> int:
        """Per-layer device-expert buffer size (delegates to offload config).

        The config is the single source of truth: a scalar broadcasts, a list
        indexes by MoE-layer registration order.
        """
        return self.offload_config.num_device_experts_for_layer(layer_idx)

    @property
    def native_mxfp4_enabled(self) -> bool:
        return getattr(self, "_native_shared_weights", False)

    def _init_native_layer_buffers(self, layer, layer_idx, experts):
        # Optional KT dependency: only native CPU/NPU workers import this owner.
        from kt_kernel.utils.native_mxfp4 import NativeMXFP4Weights

        if self.ep_size != 1:
            raise ValueError("Shared native MXFP4 requires EP size one")
        # shard_per_rank defaults true even on one card; that shard is the
        # complete expert set and remains compatible with shared native storage.
        self._shard_base = 0
        self._shard_size = experts
        w13 = _expert_weight(layer, "w13_weight")
        w2 = _expert_weight(layer, "w2_weight")
        if w13.dtype != torch.uint8 or w2.dtype != torch.uint8 or w13.ndim != 3 or w2.ndim != 3:
            raise ValueError("Shared native storage requires unpacked uint8 MXFP4 expert parameters")
        hidden, intermediate = int(w13.shape[2]) * 2, int(w2.shape[2]) * 2
        if w13.shape[1] != 2 * intermediate or w2.shape[1] != hidden:
            raise ValueError("Unsupported native MXFP4 expert weight shapes")
        if not hasattr(layer, "w13_weight_scale") or not hasattr(layer, "w2_weight_scale"):
            raise ValueError("Native MXFP4 requires both E8M0 weight scales")
        # Allocate once through the selected pinned-host allocator. These six
        # buffers become the only routed-expert DRAM weight/scale owner.
        shapes = (
            (experts, intermediate, hidden // 2),
            (experts, intermediate, hidden // 2),
            (experts, hidden, intermediate // 2),
            (experts, intermediate, hidden // 32),
            (experts, intermediate, hidden // 32),
            (experts, hidden, intermediate // 32),
        )
        nodes = self.offload_config.cpu_moe.numa_nodes
        node = nodes[0] if nodes else 0
        previous_affinity = os.sched_getaffinity(0)
        with open(f"/sys/devices/system/node/node{node}/cpulist", encoding="utf-8") as cpu_file:
            cpu_list = cpu_file.read().strip()
        allowed = set()
        for part in cpu_list.split(","):
            bounds = part.split("-")
            allowed.update(range(int(bounds[0]), int(bounds[-1]) + 1))
        allowed &= previous_affinity
        if not allowed:
            raise ValueError(f"Native MXFP4 NUMA node {node} has no permitted CPUs")
        os.sched_setaffinity(0, allowed)
        try:
            buffers = [self._allocate_expert_host_tensor(shape, torch.uint8) for shape in shapes]
            for buffer in buffers:
                ctypes.memset(buffer.data_ptr(), 0, buffer.numel())
            owner = NativeMXFP4Weights(*buffers).validate(experts, hidden, intermediate)
        finally:
            os.sched_setaffinity(0, previous_affinity)
        self._native_owners[layer_idx] = owner
        self._native_loaded[layer_idx] = set()
        # Compatibility views for expert-count bookkeeping. Native transfers
        # never interpret the gate view as combined w13 storage.
        self.w13_weights_cpu.append(list(owner.gate.unbind(0)))
        self.w2_weights_cpu.append(list(owner.down.unbind(0)))
        self.scale_cpu_buffers.setdefault("w13_weight_scale", []).append(list(owner.gate_scale.unbind(0)))
        self.scale_cpu_buffers.setdefault("w2_weight_scale", []).append(list(owner.down_scale.unbind(0)))
        self.w13_expert_size_bytes = owner.gate[0].numel() + owner.up[0].numel()
        self.w2_expert_size_bytes = owner.down[0].numel()

    def _require_native_weights_loaded(self):
        for layer_idx, owner in self._native_owners.items():
            expected = {
                (expert, projection, kind)
                for expert in range(owner.gate.shape[0])
                for projection in ("w1", "w3", "w2")
                for kind in ("weight", "scale")
            }
            missing = expected - self._native_loaded[layer_idx]
            if missing:
                raise RuntimeError(f"Native MXFP4 layer {layer_idx} has unloaded expert fields: {sorted(missing)[:8]}")

    def _attach_native_cpu_backends(self):
        from vllm_ascend.expert_offload.cpu_backend.wiring import maybe_attach_cpu_expert_backend

        self._require_native_weights_loaded()
        borrowed_layers = 0
        for layer_idx, layer in enumerate(self.moe_layers):
            backend = maybe_attach_cpu_expert_backend(
                routed_experts=layer,
                layer_name=layer.layer_name,
                moe_config=layer.moe_config,
                cpu_moe_config=self.offload_config.cpu_moe,
                enable_multi_card=self.enable_multi_card,
                tp_size=self._native_tp_size,
                native_weights=self._native_owners[layer_idx],
            )
            if backend is not None:
                owner = self._native_owners[layer_idx]
                pointers = [tensor.data_ptr() for tensor in owner.tensors]
                if backend._wrapper.native_weights is not owner or backend._wrapper.moe.native_weight_pointers() != pointers:
                    raise RuntimeError("Native CPU backend is not borrowing the manager's weight storage")
                borrowed_layers += 1
        if os.environ.get("CPU_MOE_NUMA_AUDIT") == "1":
            # Read-only NUMA page-location query after loading all six owners.
            # Some driver-pinned allocations do not support Linux move_pages;
            # retain negative statuses instead of assuming their placement.
            from collections import Counter
            addresses = []
            page_size = os.sysconf("SC_PAGE_SIZE")
            for owner in self._native_owners.values():
                for tensor in owner.tensors:
                    size = tensor.numel() * tensor.element_size()
                    addresses.extend((tensor.data_ptr() + offset) & ~(page_size - 1)
                                     for offset in (0, size // 2, size - 1))
            try:
                lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
                query = lib.numa_move_pages
                query.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p),
                                  ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
                query.restype = ctypes.c_long
                pages = (ctypes.c_void_p * len(addresses))(*addresses)
                status = (ctypes.c_int * len(addresses))(*([-999] * len(addresses)))
                rc = query(0, len(addresses), pages, None, status, 0)
                logger.info("[NATIVE-NUMA-AUDIT] samples=%d rc=%d errno=%d page_nodes_or_errors=%s",
                            len(addresses), rc, ctypes.get_errno(), dict(Counter(status)))
            except Exception as error:
                logger.info("[NATIVE-NUMA-AUDIT] unavailable: %s", error)
        logger.info(
            "[NATIVE-SHARED] layers=%d cpu_borrowed_layers=%d expert_weight_scale_gib=%.3f "
            "persistent_host_format=native_mxfp4 cpu_weight_copies=0 host_nz_copies=0",
            len(self._native_owners), borrowed_layers,
            sum(owner.nbytes for owner in self._native_owners.values()) / (1024**3),
        )

    @staticmethod
    def _copy_native_field(target, owned):
        source = owned.view(torch.uint8)
        if tuple(source.shape) != tuple(target.shape):
            raise ValueError(f"Native MXFP4 checkpoint field shape mismatch: {source.shape} != {target.shape}")
        target.copy_(source)

    def _load_native_field(self, layer_idx, expert, projection, kind, loaded):
        owner = self._native_owners[layer_idx]
        field = {"w1": "gate", "w3": "up", "w2": "down"}[projection]
        if kind == "scale":
            field += "_scale"
        target = getattr(owner, field)[expert]
        # The mmap can close before background loading finishes. Keep only a
        # bounded transient clone, using the existing load-pool drain policy.
        owned = loaded.cpu().clone()
        future = self._get_load_pool().submit(self._copy_native_field, target, owned)
        self._track_load_future(future)
        self._native_loaded[layer_idx].add((expert, projection, kind))

    def _native_upload_task(self, layer_idx, source_eid, w13, w2, scale13, scale2, destination_eid, name):
        owner = self._native_owners[layer_idx]
        size13 = w13.untyped_storage().nbytes() // w13.shape[0]
        size2 = w2.untyped_storage().nbytes() // w2.shape[0]
        start13, start2 = destination_eid * size13, destination_eid * size2
        return NativeExpertUploadTask(
            owner=owner, expert=source_eid,
            w13_destination=w13.untyped_storage()[start13:start13 + size13],
            w2_destination=w2.untyped_storage()[start2:start2 + size2],
            scale13_destination=scale13[destination_eid],
            scale2_destination=scale2[destination_eid], name=name,
        )

    def init_layer_cpu_buffers(self, layer, layer_moe_idx: int):
        """Allocate CPU weight + scale/offset buffers for one MoE layer.

        Called from AscendFusedMoE.__init__ after device tensors are set up,
        so CPU buffers exist before the safetensors weight loader runs.
        """
        if getattr(self, "_exclusive_pool", None) is not None:
            raise RuntimeError("Cannot register additional MoE layers after exclusive storage initialization")
        ntotal = layer.global_num_experts
        if self.num_total_experts is None:
            self.num_total_experts = ntotal
        assert ntotal == self.num_total_experts, (
            f"MoE layers must have same expert count: {ntotal} vs {self.num_total_experts}"
        )

        if self.native_mxfp4_enabled:
            self._init_native_layer_buffers(layer, layer_moe_idx, ntotal)
            self.moe_layers.append(layer)
            self._extend_cache_for_layer()
            self._register_layer_gate(layer)
            return

        _w13 = _expert_weight(layer, "w13_weight")
        _w2 = _expert_weight(layer, "w2_weight")
        params_dtype = _w13.dtype
        w13_shape = (_w13.shape[2], _w13.shape[1])
        w2_shape = (_w2.shape[2], _w2.shape[1])

        use_shard = self.offload_config.shard_per_rank
        if use_shard:
            # shard-per-rank: each rank holds ONLY its EP shard of weight
            # experts (ntotal // ep_size), as per-expert pinned tensors (like
            # the non-shared path, but shard-sized). No mmap, no cross-process
            # sharing, no staging — H2D reads each expert's own pinned storage.
            # Scales/offsets are sharded the same way (see
            # _init_layer_scale_buffers). Placement must
            # be constrained to EP ownership (expert e → rank e // shard) so a
            # rank only loads experts it actually holds.
            shard = ntotal // max(1, self.ep_size)
            self._shard_size = shard
            self._shard_base = self.ep_rank * shard
            w13_list = self._allocate_layer_host_experts(w13_shape, params_dtype, shard, layer_moe_idx)
            w2_list = self._allocate_layer_host_experts(w2_shape, params_dtype, shard, layer_moe_idx)
            self.w13_weights_cpu.append(w13_list)
            self.w2_weights_cpu.append(w2_list)
        else:
            w13_list = self._allocate_layer_host_experts(w13_shape, params_dtype, ntotal, layer_moe_idx)
            w2_list = self._allocate_layer_host_experts(w2_shape, params_dtype, ntotal, layer_moe_idx)
            self.w13_weights_cpu.append(w13_list)
            self.w2_weights_cpu.append(w2_list)

        # Per-expert storage size (works for both list[0] and big_tensor[0]).
        first_w13 = next(t for t in self.w13_weights_cpu[-1] if t is not None)
        first_w2 = next(t for t in self.w2_weights_cpu[-1] if t is not None)
        self.w13_expert_size_bytes = first_w13.nelement() * first_w13.element_size()
        self.w2_expert_size_bytes = first_w2.nelement() * first_w2.element_size()

        # Scale / offset CPU buffers (W8A8)
        self._init_layer_scale_buffers(layer, layer_moe_idx, ntotal)

        self.moe_layers.append(layer)
        # If the cache policy was already built (this layer is registered
        # after _finalize_offload, e.g. an MTP draft MoE layer loaded after
        # the target model), extend the policy and per-layer stats so LRC
        # eviction applies uniformly to target and draft layers. Keeps the
        # invariant that every registered MoE layer has a matching cache
        # state and stats slot.
        self._extend_cache_for_layer()
        # Same post-finalize path for prefetch gate weights: register this
        # layer's gate so _gate_weights_npu stays index-aligned with
        # moe_layers. Without it, len(moe_layers) > len(_gate_weights_npu)
        # and predict_next_layer_experts_npu returns None for the boundary
        # layer. Pre-finalize layers are covered in bulk by
        # register_gate_weights(); the cache_policy sentinel skips them.
        self._register_layer_gate(layer)

    def _extend_cache_for_layer(self):
        """Grow cache_policy and stats lists to cover one more MoE layer.

        No-op before _finalize_offload has built the policy (the target
        layers are all covered in one shot there). Afterwards each newly
        registered layer (e.g. the MTP draft layer) gets its own fresh
        LRC state, so draft-layer hotness is tracked independently from
        the target layers.
        """
        if self.cache_policy is None:
            return
        new_idx = self.cache_policy.add_layer()
        self.cache_requests.append(0)
        self.cache_hits.append(0)
        self.cache_misses.append(0)
        self.cache_calls.append(0)
        self.last_hit_experts.append([])
        self.last_miss_experts.append([])
        logger.info(
            "[EXPERT-OFFLOAD-CACHE] extended cache policy to layer=%d (total_layers=%d)",
            new_idx,
            len(self.cache_policy.layer_states),
        )

    @staticmethod
    def _cpu_tensor_storage_bytes(tensors) -> int:
        """Count unique CPU tensor storages in a nested list structure."""
        total = 0
        seen: set[tuple[int, int]] = set()

        def visit(value):
            nonlocal total
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                key = (storage.data_ptr(), storage.nbytes())
                if key not in seen:
                    seen.add(key)
                    total += storage.nbytes()
            elif isinstance(value, dict):
                for child in value.values():
                    visit(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    visit(child)

        visit(tensors)
        return total

    @staticmethod
    def _host_memory_snapshot() -> tuple[int | None, int | None, int | None]:
        """Return Linux process RSS/HWM and system available bytes."""
        rss = hwm = available = None
        try:
            with open("/proc/self/status", encoding="utf-8") as status_file:
                for line in status_file:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
                    elif line.startswith("VmHWM:"):
                        hwm = int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        try:
            with open("/proc/meminfo", encoding="utf-8") as meminfo_file:
                for line in meminfo_file:
                    if line.startswith("MemAvailable:"):
                        available = int(line.split()[1]) * 1024
                        break
        except (OSError, ValueError, IndexError):
            pass
        return rss, hwm, available

    def _log_cpu_expert_memory(self) -> None:
        """Log per-rank expert buffers and host memory for replica auditing."""
        if not self._debug:
            return
        weights_bytes = self._cpu_tensor_storage_bytes((self.w13_weights_cpu, self.w2_weights_cpu))
        quant_bytes = self._cpu_tensor_storage_bytes(
            (
                self.scale_cpu_buffers,
                self.offset_cpu_buffers,
                self.scale_bias_cpu_buffers,
            )
        )
        if self.native_mxfp4_enabled:
            weights_bytes = self._cpu_tensor_storage_bytes([owner.tensors[:3] for owner in self._native_owners.values()])
            quant_bytes = self._cpu_tensor_storage_bytes([owner.tensors[3:] for owner in self._native_owners.values()])
        pool = getattr(self, "_exclusive_pool", None)
        if pool is not None:
            bundles = (list(pool.host.values()) + list(pool.spares.values()) + list(pool.shadows.values())
                       + [b for buffers in pool.shadow_free.values() for b in buffers]
                       + [b for buffers in pool.npu_host_free.values() for b in buffers])
            weights_bytes = self._cpu_tensor_storage_bytes(
                [[bundle["w13"], bundle["w2"]] for bundle in bundles])
            quant_bytes = self._cpu_tensor_storage_bytes(
                [{key: value for key, value in bundle.items() if key not in ("w13", "w2")}
                 for bundle in bundles])
        expert_bytes = weights_bytes + quant_bytes
        rss, hwm, available = self._host_memory_snapshot()
        cpu_mode = "sharded" if self.offload_config.shard_per_rank else "replicated"
        experts_per_layer = len(self.w13_weights_cpu[0]) if self.w13_weights_cpu else 0
        replica_factor = 1 if self.offload_config.shard_per_rank else self.ep_size
        if pool is not None:
            cpu_mode = "exclusive"
            experts_per_layer = sum(idx == 0 for idx, _ in pool.host)
            replica_factor = 0

        def mib(value):
            return None if value is None else round(value / (1024**2), 1)

        logger.info(
            "[CPU_MEM] rank=%s/%s pid=%s cpu_mode=%s "
            "experts_per_layer=%s global_experts=%s layers=%s "
            "expert_buffers_mib=%.1f weights_mib=%.1f quant_mib=%.1f "
            "process_rss_mib=%s process_hwm_mib=%s host_available_mib=%s "
            "expected_full_weight_copies_across_ep=%s",
            self.ep_rank,
            self.ep_size,
            os.getpid(),
            cpu_mode,
            experts_per_layer,
            self.num_total_experts,
            len(self.moe_layers),
            mib(expert_bytes),
            mib(weights_bytes),
            mib(quant_bytes),
            mib(rss),
            mib(hwm),
            mib(available),
            replica_factor,
        )

    def _init_layer_scale_buffers(self, layer, layer_moe_idx: int, ntotal: int):
        """Allocate CPU scale/offset buffers for a single MoE layer."""
        # shard-per-rank: like the weight buffers, each rank holds only its EP
        # shard (ntotal // ep_size) of scale/offset/scale_bias, indexed LOCALLY.
        # global<->local via _shard_local (mirrors the weight path); non-shard
        # (single-card) keeps the full ntotal, global==local.
        use_shard = self.offload_config.shard_per_rank
        nalloc = (ntotal // max(1, self.ep_size)) if use_shard else ntotal
        attr_specs = [
            ("scale_cpu_buffers", "w13_weight_scale"),
            ("scale_cpu_buffers", "w2_weight_scale"),
            ("offset_cpu_buffers", "w13_weight_offset"),
            ("offset_cpu_buffers", "w2_weight_offset"),
            ("scale_bias_cpu_buffers", "w13_scale_bias"),
            ("scale_bias_cpu_buffers", "w2_scale_bias"),
        ]
        for buffer_dict_name, attr_name in attr_specs:
            if not hasattr(layer, attr_name):
                continue
            dev_tensor = getattr(layer, attr_name)
            dtype = dev_tensor.dtype
            if "scale_bias" in attr_name:
                per_expert_shape = tuple(dev_tensor.shape[1:])
            elif dtype.itemsize == 1:
                from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import apply_mxfp4_weight_scale_layout

                dtype = torch.uint8
                per_expert_shape = tuple(apply_mxfp4_weight_scale_layout(dev_tensor[0].view(torch.uint8)).shape)
            else:
                per_expert_shape = (dev_tensor[0].numel(),)
            buffer_dict: dict = getattr(self, buffer_dict_name)
            if attr_name not in buffer_dict:
                buffer_dict[attr_name] = []
            buffers = buffer_dict[attr_name]
            while len(buffers) <= layer_moe_idx:
                buffers.append([])
            buffers[layer_moe_idx].extend(
                self._allocate_layer_host_experts(per_expert_shape, dtype, nalloc, layer_moe_idx))

    def _allocate_layer_host_experts(self, shape, dtype, count, layer_idx):
        """Allocate only experts not initially loaded by the device loader.

        The fixed initial device map is [0, K). None is metadata, not storage.
        Hot preload runs later through bounded swaps, never a full Host copy.
        """
        resident = (self.num_device_experts_for_layer(layer_idx)
                    if self.offload_config.exclusive_expert_storage else 0)
        return [None if eid < resident else self._allocate_expert_host_tensor(shape, dtype)
                for eid in range(count)]

    @staticmethod
    def _copy_exclusive_scale_shard(target, loaded, shard_id, attr_name):
        """Write shards directly to their final slice; retain no mmap clones."""
        if not attr_name.startswith("w13_"):
            ExpertOffloadManager._copy_scale_direct(target, loaded)
        elif target.dtype == torch.uint8:
            from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import apply_mxfp4_weight_scale_layout

            transformed = apply_mxfp4_weight_scale_layout(loaded.view(torch.uint8))
            # Post-layout shape is [k/2, gate+up rows, 2]. Gate/up shards
            # occupy distinct slices of the row dimension, even if interleaved.
            rows = transformed.shape[-2]
            offset = 0 if shard_id == "w1" else rows
            target.narrow(-2, offset, rows).copy_(transformed)
        else:
            size = loaded.numel()
            offset = 0 if shard_id == "w1" else size
            target.reshape(-1).narrow(0, offset, size).copy_(loaded.reshape(-1))

    def _finalize_offload(self, model):
        """Post-weight-loading finalization.

        Must be called AFTER get_model() has finished loading all weights.
        Performs NZ format conversion, cache policy init, forward buffer
        init, fp32 scale refresh, prefill pool creation, and gate weight
        registration.
        """
        if not self.moe_layers:
            return
        # Barrier: ensure all deferred load_w13/load_w2/_load_scale_shard
        # copies have landed before process_weights_after_loading reads them.
        self.drain_load_pool()
        if self.native_mxfp4_enabled:
            self._attach_native_cpu_backends()
        t0 = time.perf_counter()
        logger.info(
            "[OFFLOAD] weight load (safetensors→CPU buffer): %.1fs over %d calls",
            self._weight_load_secs,
            self._weight_load_calls,
        )
        t1 = time.perf_counter()
        self.process_weights_after_loading()
        self._publish_shared_h2d_sources()
        t2 = time.perf_counter()

        num_moe_layers = len(self.moe_layers)
        # Validate a per-layer num_device_experts list covers every MoE layer.
        # Scalars and single-element lists broadcast; a multi-element list is
        # indexed by MoE-layer registration order and must cover at least the
        # layers registered so far. It may be longer to also cover MoE layers
        # that register AFTER _finalize_offload — notably the MTP draft MoE,
        # which loads with the drafter after the target model is finalized, so
        # the count seen here (target layers only) is smaller than the final
        # total. Requiring equality would reject the extra draft-layer entry.
        nde_list = self.offload_config.num_device_experts_list
        self.offload_config.validate_num_moe_layers(num_moe_layers)
        if self._debug:
            logger.info(
                "[OFFLOAD] num_device_experts per layer (n_layers=%d): %s",
                num_moe_layers,
                nde_list if len(nde_list) > 1 else nde_list[0],
            )
        if self.offload_config.cache_policy_enabled:
            self.cache_requests = [0 for _ in range(num_moe_layers)]
            self.cache_hits = [0 for _ in range(num_moe_layers)]
            self.cache_misses = [0 for _ in range(num_moe_layers)]
            self.cache_calls = [0 for _ in range(num_moe_layers)]
            self.last_hit_experts = [[] for _ in range(num_moe_layers)]
            self.last_miss_experts = [[] for _ in range(num_moe_layers)]
            self.cache_policy = LRCExpertCachePolicy(
                num_layers=num_moe_layers,
                num_experts=self.num_total_experts,
                # cache_size is informational only (LRC eviction keys on
                # hotness, not slot count). Use the representative min; the
                # real per-layer slot count is each layer's device weight size,
                # set per layer via the expert_map_offload.
                cache_size=self.num_device_experts,
                topk=self.topk,
                recent_window=self.offload_config.cache_recent_window,
                ema_beta=self.offload_config.cache_ema_beta,
                recent_weight=self.offload_config.cache_recent_weight,
                ema_weight=self.offload_config.cache_ema_weight,
                router_weight=self.offload_config.cache_router_weight,
                age_weight=self.offload_config.cache_age_weight,
            )

        # Hash-routed layers are identified by their gate carrying a
        # tid2eid table — the same test predict_next_layer_experts_npu uses —
        # so no new config key is needed and the notion cannot drift.
        self._hash_layer_indices = frozenset(
            index
            for index, moe_layer in enumerate(self.moe_layers)
            if getattr(getattr(moe_layer, "gate", None), "tid2eid", None) is not None
        )

        # register the MoE-layer topology with the decode-statistics collector.
        self._stats = get_decode_stats()
        if self._stats is not None:
            self._stats.set_topology(num_moe_layers, set(self._hash_layer_indices), multi_card=self.enable_multi_card)
            logger.info(
                "[DECODE-STATS] topology: moe_layers=%d hash_layers=%s multi_card=%s",
                num_moe_layers,
                sorted(self._hash_layer_indices),
                self.enable_multi_card,
            )
        from vllm_ascend.ascend_config import get_ascend_config
        counter_config = get_ascend_config()
        if counter_config.benchmark_route_stats_enabled is True:
            if self.enable_multi_card or not counter_config.decode_stats_path or not counter_config.decode_stats_enabled:
                raise ValueError("benchmark_route_stats_enabled requires single-card offload, decode_stats_enabled and decode_stats_path")
            if self._benchmark_route_counters is None:
                from vllm_ascend.expert_offload.benchmark_counters import BenchmarkRouteCounters
                self._benchmark_route_counters = BenchmarkRouteCounters(
                    _expert_weight(self.moe_layers[0], "w13_weight").device,
                    counter_config.decode_stats_path)
                self._benchmark_route_counters.configuration = dict(
                    self._benchmark_service_config,
                    expert_offload_config=dict(self.offload_config.config),
                    cpu_moe=dict(self.offload_config.cpu_moe.config))
                logger.info("[BENCHMARK-COUNTERS] cumulative snapshots: %s",
                            self._benchmark_route_counters.path)
        t3 = time.perf_counter()

        ntotal = self.num_total_experts
        self.topk_ids_h = torch.zeros(
            [self.offload_threshold, self.topk], dtype=torch.int32, device="cpu", pin_memory=True
        )
        # pre-substitution routed ids. Substitution now runs on the NPU
        # before topk_ids_h is staged, so the host callback can no longer clone
        # the "before" ids out of topk_ids_h.
        self.topk_ids_gt_h = None
        if self.offload_config.expert_substitution_enabled:
            self.topk_ids_gt_h = torch.zeros(
                [self.offload_threshold, self.topk], dtype=torch.int32, device="cpu", pin_memory=True
            )
        self.topk_weights_h = torch.zeros(
            [self.offload_threshold, self.topk], dtype=torch.float32, device="cpu", pin_memory=True
        )
        self.prune_debug_h = torch.zeros(
            [self.offload_threshold, 3, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.router_logits_h = None
        self.e_score_correction_bias_h = None
        if self.offload_config.expert_substitution_enabled:
            self.router_logits_h = torch.zeros(
                [self.offload_threshold, ntotal], dtype=torch.float32, device="cpu", pin_memory=True
            )
            self.e_score_correction_bias_h = torch.zeros(ntotal, dtype=torch.float32, device="cpu", pin_memory=True)
        # Per-rank active-token mask (1=real, 0=pad), mirrored to pinned CPU so
        # the multi-card host callback can drop pad rows before counting. Under
        # single-batch TP, ranks past the real-token count route zero-hidden
        # PAD tokens whose topk is garbage; without this filter they pollute
        # global_counts (placement), the LRU freq, and hit/miss stats.
        self.mc2_mask_h = torch.zeros(self.offload_threshold, dtype=torch.int32, device="cpu", pin_memory=True)
        self.log2phy_h = torch.zeros(ntotal, dtype=torch.int32, device="cpu", pin_memory=True)
        self.log2phy_np = self.log2phy_h.numpy()
        t4 = time.perf_counter()

        self.refresh_fp32_scales()
        if self.offload_config.exclusive_expert_storage and self._exclusive_pool is None:
            self._init_exclusive_storage()
        t5 = time.perf_counter()
        self._preload_hot_experts()
        t_hot = time.perf_counter()
        self.create_prefill_pool()
        t6 = time.perf_counter()
        self._init_exclusive_host_prefetch(model, num_moe_layers)
        self._init_exclusive_host_worker()
        self._init_exclusive_prefetch_mailbox(num_moe_layers)
        if self.offload_config.expert_prefetch_enabled:
            self.register_gate_weights(model)
            # Pinned staging buffer for graph-mode prefetch: trigger_next_
            # layer_prefetch stages the next layer's log2phy here with
            # non_blocking D2H before launching the host callback, mirroring
            # update_weights (blocking .cpu() on a live graph tensor would
            # deadlock during replay).
            self._prefetch_log2phy_h = torch.zeros(
                self.num_total_experts, dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._prefetch_log2phy_np = self._prefetch_log2phy_h.numpy()
            # load the trained head and allocate its buffers —
            # after every weight has landed, and before graph capture, because
            # the head's parameters must be resident when the graph is
            # recorded and the model geometry is only known once the model exists.
            if self.expert_predictor is not None:
                self.expert_predictor.finalize(model)
            # Build device-owned candidates after all weight/NZ pointer tables,
            # hot preload, gate buffers, and CPU hybrid executors are ready,
            # but before any graph capture can record a replay.
            self._init_device_prefetch()
            if self._pf_wait_timing:
                # One pair per MoE layer, allocated ONCE and re-recorded every
                # step. Creating them per call would add 2 events per layer per
                # capture size and risk the 207008 stream/event ceiling; reusing
                # them keeps the graph's event-record nodes pointing at stable
                # handles, which is what makes elapsed_time meaningful on replay.
                n = len(self.moe_layers)
                self._pf_wait_begin = [torch_npu.npu.Event(enable_timing=True) for _ in range(n)]
                self._pf_wait_end = [torch_npu.npu.Event(enable_timing=True) for _ in range(n)]
                self._pf_wait_armed = [False] * n
                # Calibrate the bracket's own cost, and validate elapsed_time
                # HERE — before any graph is captured. A failure at this point
                # disables recording cleanly
                probe_a = torch_npu.npu.Event(enable_timing=True)
                probe_b = torch_npu.npu.Event(enable_timing=True)
                probe_stream = torch_npu.npu.current_stream()
                try:
                    samples = []
                    for _ in range(16):
                        probe_a.record(probe_stream)
                        probe_b.record(probe_stream)
                        probe_b.synchronize()
                        samples.append(float(probe_a.elapsed_time(probe_b)))
                    self._pf_wait_bias = min(samples)
                    logger.info(
                        "[PREFETCH-WAIT] timing enabled: %d event pairs; "
                        "bracket cost %.4f ms is subtracted from every sample. "
                        "pf_wait measures the compute stream's block at the "
                        "prefetch join, so TPOT from this run is NOT a baseline",
                        n,
                        self._pf_wait_bias,
                    )
                except Exception:
                    self._pf_wait_timing = False
                    self._pf_wait_begin = []
                    self._pf_wait_end = []
                    self._pf_wait_armed = []
                    logger.warning(
                        "[PREFETCH-WAIT] elapsed_time is not usable on this "
                        "build; prefetch-stall timing disabled and NOTHING will "
                        "be recorded into the graph. The run is otherwise "
                        "unaffected.",
                        exc_info=True,
                    )
        # Mapped addresses and descriptor buffers must be final before profiling
        # and capture. In particular, device format conversion may replace w.data.
        # The host transport remains available for fallback/diagnostics; armed
        # device candidates take the supported CPU-MoE NPU-scheduler path.
        if self._device_prefetch_candidates:
            logger.info("[PREFETCH-CPU-DMA] device candidates armed=%d; native poll/Event worker uses original CPU copy_ DMA",
                        len(self._device_prefetch_candidates))
        else:
            logger.info("[PREFETCH-CPU-DMA] no device candidates; host prefetch path remains active")
        for moe_layer in self.moe_layers:
            executor = getattr(moe_layer, "_hybrid_expert_executor", None)
            if executor is not None:
                executor.backend._cpu_prefetch_trace = self._prefetch_trace
        dma_transport = self._get_h2d_transport()
        if isinstance(dma_transport, TorchCopyH2DTransport):
            dma_transport._cpu_prefetch_trace = self._prefetch_trace
        logger.info("[PREFETCH-CPU-DIAG] disabled until mmap header is enabled: %s",
                    self._prefetch_trace.path)
        from vllm_ascend.expert_offload.cpu_prefetch_dispatch import create_manager_dispatcher
        self._cpu_prefetch_dispatcher = create_manager_dispatcher(
            self,
            library_path="/mnt/sdc/y50063808/cpu_dma_dispatch_20261025/libcpu_prefetch_ready_poll.so",
        )
        if self._cpu_prefetch_dispatcher is not None:
            self._cpu_prefetch_dma_stream = self._cpu_prefetch_dispatcher.dma_stream
            logger.info("[PREFETCH-CPU-WORKER] native ready polling + original CPU planner/DMA; capacity=%d",
                        self._cpu_prefetch_dispatcher.capacity)
        else:
            logger.info("[PREFETCH-CPU-WORKER] unsupported case; keeping ACL host dispatch")
        t7 = time.perf_counter()
        self._log_cpu_expert_memory()
        logger.info(
            "[OFFLOAD] finalize breakdown: process_weights=%.1fs "
            "cache_policy=%.1fs buffers=%.1fs init_device=%.1fs "
            "hot_preload=%.1fs prefill_pool=%.1fs gate=%.1fs | total=%.1fs",
            t2 - t1,
            t3 - t2,
            t4 - t3,
            t5 - t4,
            t_hot - t5,
            t6 - t_hot,
            t7 - t6,
            t7 - t0,
        )

    def _prepare_exclusive_quant_layouts(self, layer, fields):
        """Repack one Host quant tensor at a time before pool adoption/capture.

        Keep the device's logical shape and strides, as in the single-rank
        MXFP loader. CPU copy_ performs any layout conversion here; subsequent
        H2D/D2H can preserve the device bytes directly. Resident slots are never
        replaced, and the extra startup allocation is bounded to one tensor.
        """
        repacked = 0
        for name, values in fields.items():
            if name in ("w13", "w2"):
                continue
            destination = getattr(layer, name)[0]
            if dense_quant_storage(destination) is None:
                continue
            for eid, tensor in enumerate(values):
                if tensor is None:
                    continue
                if tensor.dtype != destination.dtype:
                    raise ValueError(f"Exclusive storage requires matching Host/device quant dtype: {name}")
                source = tensor.reshape(destination.shape)
                if source.stride() == destination.stride():
                    values[eid] = source
                    continue
                packed = self._allocate_expert_host_tensor(destination.shape, tensor.dtype)
                packed = packed.as_strided(destination.shape, destination.stride())
                packed.copy_(source)
                values[eid] = packed
                repacked += 1
        return repacked

    def _init_exclusive_storage(self):
        from vllm_ascend.expert_offload.exclusive_pool import ExclusiveExpertPool

        torch_npu.npu.synchronize()
        self._expert_h2d_views = {}
        self._expert_h2d_tasks = {}
        self._exclusive_copy_descriptors = None
        self._retired_expert_h2d_views = []
        pool = ExclusiveExpertPool()
        prepack = getattr(self.offload_config, "exclusive_quant_layout_prepack_enabled", False)
        repacked = 0

        def allocate_spare(template):
            result = {name: self._allocate_expert_host_tensor(t.shape, t.dtype)
                      for name, t in template.items()}
            if prepack:
                result = {name: tensor.as_strided(template[name].shape, template[name].stride())
                          for name, tensor in result.items()}
            return result

        for idx, layer in enumerate(self.moe_layers):
            fields = {"w13": self.w13_weights_cpu[idx], "w2": self.w2_weights_cpu[idx]}
            for buffers in (self.scale_cpu_buffers, self.offset_cpu_buffers, self.scale_bias_cpu_buffers):
                fields.update({name: layers[idx] for name, layers in buffers.items()
                               if idx < len(layers) and layers[idx]})
            if prepack:
                repacked += self._prepare_exclusive_quant_layouts(layer, fields)
            bundles = [None if fields["w13"][eid] is None else
                       {name: values[eid] for name, values in fields.items()}
                       for eid in range(self.num_total_experts)]
            template = next(bundle for bundle in bundles if bundle is not None)
            for name, tensor in template.items():
                if name not in ("w13", "w2") and tensor.dtype != getattr(layer, name).dtype:
                    raise ValueError(f"Exclusive storage requires matching Host/device quant dtype: {name}")
                if not tensor.is_contiguous() and not (prepack and dense_quant_storage(tensor) is not None):
                    raise ValueError(f"Exclusive Host slots must be contiguous: {name}")
            pool.add_layer(idx, bundles, layer.log2phy.cpu().tolist(), allocate_spare=allocate_spare)
            for values in fields.values():
                values[:] = [None] * len(values)
        if self.offload_config.exclusive_host_prefetch_enabled:
            pool.configure_shadow_cache(self.offload_config.exclusive_host_cache_experts_per_layer,
                                        allocate_spare)
            logger.info("[EXCLUSIVE-HOST-PREFETCH] experts_per_layer=%d layers=%d cache_bytes=%d early_d2h=%s",
                        pool.shadow_experts_per_layer, len(pool.layouts), pool.shadow_capacity_bytes,
                        self.offload_config.exclusive_host_prefetch_d2h)
        ratio = self.offload_config.exclusive_npu_buffer_ratio
        if ratio:
            pool.configure_npu_buffers(ratio, allocate_spare)
            dual_stream = any(pool.npu_buffer_limits.values())
            if dual_stream:
                # Create outside capture; replay callbacks submit runtime DMA.
                self._exclusive_d2h_stream = torch_npu.npu.Stream(device=self.load_stream.device)
                logger.info("[EXCLUSIVE-DMA] h2d_stream=%s d2h_stream=%s",
                            self.load_stream.npu_stream, self._exclusive_d2h_stream.npu_stream)
            logger.info("[EXCLUSIVE-NPU-BUFFER] ratio=%s per_layer_limits=%s "
                        "dynamic=true dual_stream=%s extra_npu_weight_bytes=0 "
                        "spill_host_bytes=%d offload_threshold=%d",
                        ratio, pool.npu_buffer_limits, dual_stream, pool.npu_host_capacity_bytes,
                        self.offload_threshold)
        self._exclusive_pool = pool
        logger.info("[EXCLUSIVE-QUANT-LAYOUT] enabled=%s repacked_tensors=%d", prepack, repacked)
        logger.info("[EXCLUSIVE-HOST-FAST-PATH] enabled=%s task_variants_per_slot=%d fifo_tail_wait=%s",
                    getattr(self.offload_config, "exclusive_host_fast_path_enabled", False),
                    EXCLUSIVE_COPY_TASK_VARIANTS,
                    getattr(self.offload_config, "exclusive_host_fast_path_enabled", False))
        host_bytes = self._cpu_tensor_storage_bytes((pool.host, pool.spares, pool.shadow_free, pool.npu_host_free))
        logger.info("[EXPERT-EXCLUSIVE] host_bytes=%d exchange_layouts=%d "
                    "direct_placement=true conversion_batch_experts=1", host_bytes, len(pool.spares))

    def _init_exclusive_host_worker(self):
        if not getattr(self.offload_config, "exclusive_async_host_enabled", False):
            return
        if getattr(self, "_exclusive_host_worker", None) is not None:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize exclusive Host work before graph capture")
        device = self.load_stream.device
        # A normal Python thread lacks the report callback's sync-launch guard.
        # Bypass the global taskqueue so a reactive callback cannot wait on DMA
        # queued behind the compute stream that is waiting for that callback.
        self.load_stream.synchronize()
        self.load_stream = torch_npu.npu.SyncLaunchStream(device=device)
        if self._exclusive_d2h_stream is not None:
            self._exclusive_d2h_stream.synchronize()
            self._exclusive_d2h_stream = torch_npu.npu.SyncLaunchStream(device=device)
        self._exclusive_host_worker = ExclusiveHostWorker(
            initialize=lambda: torch.npu.set_device(device),
            on_error=self._exclusive_host_worker_failed,
        )
        atexit.register(self.close)
        logger.info("[EXCLUSIVE-ASYNC-HOST] enabled=true private_worker=true sync_launch_dma=true")

    def _exclusive_host_worker_failed(self, error):
        self._exclusive_pool.failed = True
        logger.error("[EXCLUSIVE-ASYNC-HOST] worker failed: %s", error)

    def _init_exclusive_prefetch_mailbox(self, num_moe_layers):
        if not getattr(self.offload_config, "exclusive_prefetch_mailbox_enabled", False):
            return
        if self._exclusive_host_worker is None:
            raise RuntimeError("Exclusive mailbox requires the private Host worker")
        if not any(self._exclusive_pool.npu_buffer_limits.values()):
            raise ValueError("Exclusive mailbox requires at least one NPU prefetch buffer")
        from vllm_ascend.expert_offload.exclusive_prefetch_mailbox import ExclusivePrefetchMailbox

        self._exclusive_prefetch_mailbox = ExclusivePrefetchMailbox(
            device=self.load_stream.device,
            layers=num_moe_layers,
            rows=min(self.offload_threshold, self.offload_config.exclusive_host_prefetch_tokens),
            width=self.topk,
            on_prediction=self._queue_exclusive_mailbox_prefetch,
            on_error=self._exclusive_host_worker_failed,
        )
        logger.info("[EXCLUSIVE-MAILBOX] enabled=true compute_host_callback=false latest_wins=true")

    def _queue_exclusive_mailbox_prefetch(self, layer_idx, epoch, ids, weights):
        self._exclusive_host_worker.submit_latest(
            layer_idx,
            ("prefetch", layer_idx),
            lambda: self._exclusive_mailbox_prefetch(layer_idx, epoch, ids, weights),
        )

    def _exclusive_mailbox_prefetch(self, layer_idx, epoch, ids, weights):
        # Parse/rank CPU metadata before trying the shared pool lock. Optional
        # work yields to demand and never waits for a busy pool or DMA lease.
        scores = {}
        for id_row, weight_row in zip(ids.tolist(), weights.tolist()):
            for eid, weight in zip(id_row, weight_row):
                if 0 <= eid < self.num_total_experts:
                    scores[eid] = max(scores.get(eid, float("-inf")), float(weight))
        pool, mailbox = self._exclusive_pool, self._exclusive_prefetch_mailbox
        if not pool.lock.acquire(blocking=False):
            mailbox.stats["busy"] += 1
            return
        try:
            if not mailbox.can_prefetch(layer_idx, epoch):
                return
            with torch.inference_mode(), torch_npu.npu.stream(self.load_stream):
                self._retire_exclusive_transfers()
                loads = self._select_exclusive_npu_prefetch(layer_idx, None, None, scores=scores)
                self._exclusive_swap_batch(self.moe_layers[layer_idx], layer_idx, loads, prefetch=True)
                # Pool ownership and upload fences are now published together.
                mailbox.stats["committed"] += bool(loads)
        finally:
            pool.lock.release()

    def _maintain_exclusive_mailbox_buffers(self, layer, layer_idx, epoch):
        pool, mailbox = self._exclusive_pool, self._exclusive_prefetch_mailbox
        if not pool.lock.acquire(blocking=False):
            mailbox.stats["maintenance_skipped"] += 1
            return
        try:
            if mailbox.can_maintain(layer_idx, epoch):
                self._maintain_exclusive_npu_buffers_background(layer, layer_idx)
        finally:
            pool.lock.release()

    def _drain_exclusive_host_work(self, *, close_mailbox=False):
        worker = getattr(self, "_exclusive_host_worker", None)
        if worker is not None:
            # Replay may be launched from a stream other than its capture
            # stream. Keep the consumer alive until ALL producers in this
            # process/device finish publishing. Cold phase transitions/shutdown
            # only: never synchronize the device from a replay callback.
            torch.npu.synchronize(self.load_stream.device)
            mailbox = getattr(self, "_exclusive_prefetch_mailbox", None)
            if mailbox is not None:
                mailbox.pause()
            try:
                worker.drain()
                self._synchronize_h2d()
            finally:
                if mailbox is not None:
                    if close_mailbox:
                        mailbox.close()
                        logger.info("[EXCLUSIVE-MAILBOX] final counters=%s", mailbox.stats)
                    else:
                        mailbox.resume()

    def _queue_exclusive_host_prefetch(self, args):
        layer_idx, ids_h, weights_h = args
        # The graph reuses pinned D2H buffers. Snapshot the bounded prediction
        # before returning from its ordered callback; the worker never reads
        # a buffer that a later graph/replay may overwrite.
        snapshot = (layer_idx, ids_h.clone(), weights_h.clone())
        self._exclusive_host_worker.submit(
            layer_idx, lambda: self._exclusive_host_prefetch(snapshot),
        )

    def _maintain_exclusive_npu_buffers_background(self, layer, layer_idx):
        pool = self._exclusive_pool
        with pool.lock, torch.inference_mode():
            before = {slot: eid for (idx, slot), eid in pool.resident.items() if idx == layer_idx}
            retired = self._maintain_exclusive_npu_buffers(layer, layer_idx)
            if retired:
                # Never mutate the shared captured log2phy_h in the worker.
                # The device still publishes the pre-retirement map; accept it
                # at the next reactive callback and rebase from pool ownership.
                pool.npu_mapping_before.setdefault(layer_idx, before)

    def _exclusive_transfer_stream(self, direction):
        """H2D and scale refreshes use load_stream; D2H has its own FIFO."""
        if direction == CopyDirection.D2H:
            return self._exclusive_d2h_stream
        return self.load_stream

    def _submit_exclusive_transfer(self, direction, dependencies, operation):
        stream = self._exclusive_transfer_stream(direction)
        with torch_npu.npu.stream(stream):
            for dependency in dependencies:
                dependency.wait_on(stream)
            operation()
            event = torch_npu.npu.Event()
            stream.record_event(event)
        fence = ExclusiveTransferFence(stream, event, dependencies, keepalive=operation)
        if getattr(self.offload_config, "exclusive_host_fast_path_enabled", False):
            sequence = getattr(self, "_exclusive_transfer_sequence", 0)
            self._exclusive_transfer_sequence = sequence + 1
            fence.sequence = sequence
        return fence

    def _exclusive_resources_ready(self, resources):
        queue = getattr(self, "_exclusive_transfers", None)
        try:
            return queue is None or queue.ready(resources)
        except BaseException:
            self._exclusive_pool.failed = True
            raise

    def _enqueue_exclusive_npu_transfer(self, layer, layer_idx, direction, plan):
        """Fence each expert, including source reads and derived scale writes."""
        queue = getattr(self, "_exclusive_transfers", None)
        if queue is None:
            queue = ExclusiveTransferQueue(self._submit_exclusive_transfer)
            self._exclusive_transfers = queue
        fences = []
        for slot, eid, bundle in plan:
            copies = self._build_expert_h2d_tasks(layer, layer_idx, eid, slot, host_bundle=bundle)
            if direction == CopyDirection.D2H:
                if getattr(self.offload_config, "exclusive_host_fast_path_enabled", False):
                    copies = self._cached_exclusive_d2h_tasks(copies)
                else:
                    copies = [H2DCopyTask(t.destination, t.source, t.nbytes,
                                          name="exclusive-refill-" + t.name, direction=CopyDirection.D2H)
                              for t in copies]

            def operation(copies=copies, slot=slot):
                self._get_h2d_transport().copy_batch(copies)
                if direction == CopyDirection.H2D:
                    self._refresh_expert_fp32_scale(layer, slot)

            resources = (("slot", layer_idx, slot), ("host", id(bundle)))
            fence = queue.enqueue(direction, resources, operation)
            self._exclusive_pool.track_npu_dma(layer_idx, slot, fence, upload=direction == CopyDirection.H2D)
            fences.append(fence)
        return fences

    def _retire_exclusive_transfers(self):
        with self._exclusive_pool.lock:
            try:
                self._exclusive_pool.retire_npu_dma()
                queue = getattr(self, "_exclusive_transfers", None)
                if queue is not None:
                    queue.retire_completed()
            except BaseException:
                self._exclusive_pool.failed = True
                raise

    def _wait_exclusive_fences(self, fences):
        """Join required payloads, leaving unrelated background D2H in flight."""
        try:
            if getattr(self.offload_config, "exclusive_host_fast_path_enabled", False):
                ExclusiveTransferFence.synchronize_fifos(fences)
            else:
                for fence in dict.fromkeys(fences):
                    fence.synchronize()
            self._retire_exclusive_transfers()
        except BaseException:
            with self._exclusive_pool.lock:
                self._exclusive_pool.failed = True
            raise

    def _wait_exclusive_needed(self, layer_idx, needed):
        pool = self._exclusive_pool
        with pool.lock:
            fences = [pool.npu_upload_fences[key] for key, eid in pool.resident.items()
                      if key[0] == layer_idx and eid in needed and key in pool.npu_upload_fences]
            self._wait_exclusive_fences(fences)

    def _maintain_exclusive_npu_buffers(self, layer, layer_idx):
        pool = self._exclusive_pool
        with pool.lock:
            count = max(0, pool.npu_buffer_capacity(layer_idx)
                        - len(pool.npu_empty[layer_idx]) - len(pool.npu_buffers[layer_idx]))

            def host_ready(bundle):
                return self._exclusive_resources_ready((("host", id(bundle)),))

            count = min(count, sum(host_ready(bundle) for bundle in pool.npu_host_free[layer_idx]))
            owners = {slot: eid for (idx, slot), eid in pool.resident.items()
                      if idx == layer_idx and self._exclusive_resources_ready((("slot", idx, slot),))}
            protected = pool.npu_last_needed[layer_idx]
            if not count:
                return []
            if self.cache_policy is not None:
                victims = self.cache_policy.choose_victims(layer_idx, owners, protected=protected, count=count)
            else:
                victims = [eid for slot, eid in sorted(owners.items(), reverse=True) if eid not in protected][:count]
            return pool.maintain_npu_buffers(
                layer_idx, victims, lambda plan: plan,
                lambda plan: self._enqueue_exclusive_npu_transfer(layer, layer_idx, CopyDirection.D2H, plan),
                self._synchronize_h2d, host_ready=host_ready,
            )

    def _exclusive_swap(self, layer, layer_idx, slot, eid):
        self._exclusive_swap_batch(layer, layer_idx, [(slot, eid)])

    def _exclusive_swap_batch(self, layer, layer_idx, loads, *, prefetch=False):
        npu_buffers = any(self._exclusive_pool.npu_buffer_limits.values())
        required = []

        def prepare(plan):
            if npu_buffers:
                return tuple(plan)
            tasks = []
            for step in plan:
                if step.download:
                    reverse = self._build_expert_h2d_tasks(
                        layer, layer_idx, step.incoming, step.slot, host_bundle=step.destination
                    )
                    if getattr(self.offload_config, "exclusive_host_fast_path_enabled", False):
                        tasks.extend(self._cached_exclusive_d2h_tasks(reverse))
                    else:
                        tasks.extend(H2DCopyTask(t.destination, t.source, t.nbytes,
                                                 name="exclusive-evict-" + t.name, direction=CopyDirection.D2H)
                                     for t in reverse)
                tasks.extend(self._build_expert_h2d_tasks(
                    layer, layer_idx, step.incoming, step.slot, host_bundle=step.source
                ))
            return tasks, tuple(step.slot for step in plan)

        def enqueue(prepared):
            if npu_buffers:
                # Preserve planning order: the rotating Host spare can create
                # H2D -> D2H edges. Independent spill destinations pipeline.
                for step in prepared:
                    if step.download:
                        self._enqueue_exclusive_npu_transfer(layer, layer_idx, CopyDirection.D2H,
                                                             [(step.slot, step.victim, step.destination)])
                    required.extend(self._enqueue_exclusive_npu_transfer(
                        layer, layer_idx, CopyDirection.H2D, [(step.slot, step.incoming, step.source)]))
                return
            tasks, slots = prepared
            # Do not group by direction: the next D2H may reuse the previous
            # H2D source. copy_batch must preserve the complete field order.
            self._get_h2d_transport().copy_batch(tasks)
            for slot in slots:
                self._refresh_expert_fp32_scale(layer, slot)

        with torch_npu.npu.stream(self.load_stream):
            if npu_buffers and not prefetch:
                self._exclusive_pool.swap_batch(
                    layer_idx, loads, prepare, enqueue, lambda: self._wait_exclusive_fences(required),
                    drain=self._synchronize_h2d,
                    host_ready=lambda bundle: self._exclusive_resources_ready((("host", id(bundle)),)),
                )
            else:
                exchange = (self._exclusive_pool.prefetch_npu_batch if prefetch
                            else self._exclusive_pool.swap_batch)
                exchange(layer_idx, loads, prepare, enqueue, self._synchronize_h2d)

    def process_weights_after_loading(self):
        """Convert resident CPU expert buffers to the on-device weight format.

        W8A8 (int8): fractal NZ cast on the transpose-after buffer layout
        (the device path transposes first, then casts NZ).
        W4A8_DYNAMIC (int8 cpu, int32 device): mirror the device path which
        transposes, casts NZ, then packs 4 int8 → 1 int32.
        W4A8_MXFP (uint8): mirror the device process_weights_after_loading,
        which casts29 (mxfp4) on the *pre-transpose* shape and then
        transposes — so we restore the pre-transpose shape first, cast, and
        transpose back to match the device slot layout byte-for-byte.

        After this runs each w13/w2 CPU tensor still reports its original
        shape but its storage holds on-device-format bytes — a "liar tensor".
        Touch it only via untyped_storage() slicing, never through the tensor
        view. No-op for non-quantized (other dtype) models.
        """
        if self.native_mxfp4_enabled:
            self._require_native_weights_loaded()
            # Keep native bytes/scales on the host. Only device slot metadata
            # is prepared here; every actual miss converts in HBM.
            self._cast_device_slots_to_mxfp4_nz()
            return

        first_w13 = next(t for t in self.w13_weights_cpu[0] if t is not None)
        first_layer = self.moe_layers[0]
        # Detect W4A8_DYNAMIC by scale dtype: process_scale converts float32
        # to int64 on the device for both modelslim and compressed_tensors
        # paths. The weight dtype is NOT a reliable signal — modelslim leaves
        # it as int8 (no pack_to_int32) while compressed_tensors packs to
        # int32. Without this check, modelslim W4A8 would be misrouted to the
        # W8A8 branch, skipping scale encoding and producing garbled output.
        is_w4a8 = hasattr(first_layer, "w13_weight_scale") and first_layer.w13_weight_scale.dtype == torch.int64
        if first_w13.dtype == torch.int8:
            first_dev = _expert_weight(first_layer, "w13_weight")
            if first_dev.dtype == torch.int32:
                # compressed_tensors W4A8: weight packed to int32
                self._cast_cpu_weights_to_device_format(w4a8_dynamic=True)
            else:
                # W8A8 or modelslim W4A8: weight is int8, just NZ cast
                self._cast_cpu_weights_to_device_format(mxfp4=False)
            # Scale encoding for W4A8 (both modelslim and compressed_tensors).
            # Must run AFTER _cast_cpu_weights_to_device_format so the CPU
            # buffers are already in device byte layout.
            if is_w4a8:
                self._process_scale_bias_cpu_buffers()
                self._encode_w4a8_dynamic_weight_scales()
        elif first_w13.dtype == torch.uint8:
            self._cast_cpu_weights_to_device_format(mxfp4=True)
            # W4A8_MXFP: also stamp the on-device expert weight slots with
            # format-29 (NZ) so the format METADATA matches the NZ bytes that
            # _cast_cpu_weights_to_device_format produced in the CPU buffer and
            # that decode/prefill H2D writes into the slots at runtime. Without
            # this the slot stays base-format; the fused-swiglu GMM reads it via
            # raw storage (V4 works), but the SiTU raw npu_grouped_matmul path
            # (Kimi-K3) checks the format and rejects fp4_e2m1 on base format
            # (AclNN EZ1001 / error 161002). Bytes set here are overwritten by
            # H2D; only the format persists.
            self._cast_device_slots_to_mxfp4_nz()
        # else: non-quantized model, no-op

    def _cast_cpu_weights_to_device_format(self, mxfp4: bool = False, w4a8_dynamic: bool = False):
        """Relayout resident CPU w13/w2 expert buffers into the device format.

        NZ (W8A8) and format-29 mxfp4 (W4A8_MXFP) are equal-length relayouts,
        so per-expert on-device bytes == nelement * element_size; we still
        recompute from the cast storage to stay correct if that ever changes.

        W4A8_DYNAMIC mirrors the device path: transpose → NZ cast →
        pack 4 int8 into 1 int32 (view as int32).  The storage size is
        preserved (4× fewer elements at 4× element size), so the CPU buffer
        can hold the packed bytes without reallocation.
        """
        for layer_id, weights in enumerate(self.w13_weights_cpu):
            indices = [i for i, tensor in enumerate(weights) if tensor is not None]
            if self.offload_config.exclusive_expert_storage:
                for index in indices:
                    self._cast_cpu_expert_batch(layer_id, [index], mxfp4, w4a8_dynamic)
            else:
                self._cast_cpu_expert_batch(layer_id, indices, mxfp4, w4a8_dynamic)

    def _cast_cpu_expert_batch(self, layer_id, indices, mxfp4, w4a8_dynamic):
        """Temporary CPU/NPU weight conversion is bounded by len(indices)."""
        num_experts = len(indices)
        use_shard = self.offload_config.shard_per_rank
        w13 = torch.stack([self.w13_weights_cpu[layer_id][i] for i in indices]).to("npu")
        w2 = torch.stack([self.w2_weights_cpu[layer_id][i] for i in indices]).to("npu")
        if mxfp4:
            w13 = w13.transpose(1, 2).contiguous()
            w2 = w2.transpose(1, 2).contiguous()
            w13 = torch_npu.npu_format_cast(
                w13.view(torch.uint8),
                29,
                customize_dtype=torch.float8_e4m3fn,
                input_dtype=torch_npu.float4_e2m1fn_x2,
            )
            w2 = torch_npu.npu_format_cast(
                w2.view(torch.uint8),
                29,
                customize_dtype=torch.float8_e4m3fn,
                input_dtype=torch_npu.float4_e2m1fn_x2,
            )
            w13 = w13.transpose(1, 2)
            w2 = w2.transpose(1, 2)
        elif w4a8_dynamic:
            # CPU buffer is already (E, H, dim2) — _copy_w13_shard stored
            # owned.t(), matching the post-transpose device layout. The
            # device path (process_weights_after_loading_modelslim) does
            # transpose(1,2) → NZ cast → pack_to_int32, where transpose
            # converts (E, dim2, H) → (E, H, dim2). Since the CPU buffer
            # is already (E, H, dim2), we NZ-cast directly — NO extra
            # transpose. A double transpose here would apply NZ blocking
            # to (dim2, H) instead of (H, dim2), producing wrong block
            # layout and garbled output.
            w13 = torch_npu.npu_format_cast(w13, ACL_FORMAT_FRACTAL_NZ)
            w2 = torch_npu.npu_format_cast(w2, ACL_FORMAT_FRACTAL_NZ)
            w13 = w13.view(torch.int32)
            w2 = w2.view(torch.int32)
        else:
            w13 = torch_npu.npu_format_cast(w13, ACL_FORMAT_FRACTAL_NZ)
            w2 = torch_npu.npu_format_cast(w2, ACL_FORMAT_FRACTAL_NZ)
        w13_storage = w13.untyped_storage()
        w2_storage = w2.untyped_storage()
        per_w13 = w13_storage.nbytes() // num_experts
        per_w2 = w2_storage.nbytes() // num_experts
        self.w13_expert_size_bytes = per_w13
        self.w2_expert_size_bytes = per_w2
        for batch_i, local_i in enumerate(indices):
            # _expert_dst_storage takes a GLOBAL eid (shard-per-rank
            # remaps it to the local slot); w13/w2_storage are indexed by
            # the local position in the stacked tensor (== global id when
            # not sharded).
            geid = (self._shard_base + local_i) if use_shard else local_i
            if self.offload_config.exclusive_expert_storage:
                for name, size in (("w13", per_w13), ("w2", per_w2)):
                    if self._expert_dst_storage(layer_id, geid, name).nbytes() != size:
                        raise ValueError("Exclusive expert conversion requires equal-size Host/NZ storage")
            self._expert_dst_storage(layer_id, geid, "w13").copy_(
                w13_storage[batch_i * per_w13 : (batch_i + 1) * per_w13]
            )
            self._expert_dst_storage(layer_id, geid, "w2").copy_(
                w2_storage[batch_i * per_w2 : (batch_i + 1) * per_w2]
            )

    def _cast_device_slots_to_mxfp4_nz(self):
        """Stamp on-device W4A8_MXFP expert weight slots with format-29 (NZ).

        Some quantization loaders already cast and transpose resident slots;
        preserve those NZ allocations verbatim. For base-format slots already
        transposed by process_weights, mirror the cast-then-transpose and CPU
        relayout in _cast_cpu_weights_to_device_format — by transposing back
        to the original shape, casting 29, then transposing forward again, so
        the slot's format-29 layout is transpose(cast(original)). That is the
        form npu_grouped_matmul's NZ kernel accepts for fp4_e2m1: it infers
        transposeWeight from the layout (EZ1001 if base format, EZ0026 if the
        cast landed on the transposed shape). Slot bytes are refreshed by
        decode/prefill H2D at runtime (CPU buffer holds the matching NZ bytes);
        this call fixes the format + layout metadata.

        Fallback: some NPU devices/drivers only allow base format
        (allow_internal_format=False) and reject the format-29 cast at the ACL
        layer (device error 361001). This call only stamps format *metadata* on
        the resident slots — the bytes themselves are refreshed by decode/prefill
        H2D at runtime, and the fused-swiglu GMM path (DeepSeek-V4) reads them
        via raw storage, so skipping it is safe for V4. The SiTU raw
        npu_grouped_matmul path (Kimi-K3) checks the format and would reject
        fp4_e2m1 on base format (EZ1001); such models are unsupported on these
        devices. On the first cast failure we warn once and return, leaving the
        slots in base format. w.data is reassigned only after a successful cast,
        so a raised exception never leaves a slot half-mutated.
        """
        for layer in self.moe_layers:
            for name in ("w13_weight", "w2_weight"):
                w = _expert_weight(layer, name)
                if w is None:
                    continue
                source_format = torch_npu.get_npu_format(w)
                # torch_npu versions may report a numeric ACL format, a
                # format name, or an enum. In particular, packed MXFP4 NZ
                # can report FRACTAL_NZ_C0_16 rather than integer 29.
                format_name = str(getattr(source_format, "name", source_format)).rsplit(".", 1)[-1]
                if source_format == ACL_FORMAT_FRACTAL_NZ or format_name in ("FRACTAL_NZ", "FRACTAL_NZ_C0_16"):
                    # DeepSeek MXFP4 loaders also produce NZ before manager
                    # finalization, not only the native CPU backend. Recasting
                    # their packed storage is unnecessary and may fail with
                    # aclnnNpuFormatCast error 361001. Keep bytes, strides and
                    # the original device allocation unchanged.
                    continue
                d = w.data.transpose(1, 2).contiguous()
                try:
                    d = torch_npu.npu_format_cast(
                        d.view(torch.uint8),
                        ACL_FORMAT_FRACTAL_NZ,
                        customize_dtype=torch.float8_e4m3fn,
                        input_dtype=torch_npu.float4_e2m1fn_x2,
                    )
                except RuntimeError as e:
                    if self.offload_config.exclusive_expert_storage:
                        # There is no Host backup to refill these resident
                        # slots with NZ bytes. The legacy metadata-only
                        # fallback is therefore not safe in exclusive mode.
                        raise RuntimeError(
                            "Exclusive resident MXFP4 format conversion failed: "
                            f"weight={name}, source_format={source_format}, "
                            f"shape={tuple(w.shape)}, dtype={w.dtype}"
                        ) from e
                    logger.warning(
                        "[OFFLOAD] npu_format_cast to format-29 (mxfp4 NZ) "
                        "failed on layer slot %r; leaving expert slots in base "
                        "format. Safe for DeepSeek-V4 (fused-swiglu GMM reads "
                        "raw storage); breaks the Kimi-K3 SiTU "
                        "npu_grouped_matmul path. Error: %s",
                        name,
                        e,
                    )
                    return
                w.data = d.transpose(1, 2)

    def _process_scale_bias_cpu_buffers(self):
        """Apply update_bias transformation to scale_bias CPU buffers.

        Mirrors the device-side update_bias for W4A8_DYNAMIC new_quant_version:
        w13_scale_bias: (D1, 1) -> transpose -> (1, D1) -> sum(axis=0) -> (D1,)
        w2_scale_bias: (D1, D2) -> transpose -> (D2, D1) -> sum(axis=0) -> (D1,)
        """
        for attr_name, layer_buffers in self.scale_bias_cpu_buffers.items():
            for layer_idx, expert_buffers in enumerate(layer_buffers):
                for eid, buf in enumerate(expert_buffers):
                    if buf is None:
                        continue
                    transformed = buf.transpose(0, 1).contiguous().sum(dim=0)
                    backend_buffer = self._allocate_expert_host_tensor(transformed.shape, transformed.dtype)
                    backend_buffer.copy_(transformed)
                    expert_buffers[eid] = backend_buffer

    def _encode_w4a8_dynamic_weight_scales(self):
        """Encode W4A8_DYNAMIC weight_scale CPU buffers to device int64 format.

        The safetensors checkpoint stores ``w13_weight_scale`` /
        ``w2_weight_scale`` as float32 tensors, but the device-side
        ``AscendW4A8DynamicFusedMoEMethod.process_scale`` reinterprets the
        float32 bytes as uint32 and zero-extends to int64 before storing it
        on the NPU. The decode-path H2D ``copy_`` therefore must write
        int64-encoded bytes — copying raw float32 into an int64 device tensor
        would corrupt the kernel's scale decoding.

        This method mirrors the per-channel branch of ``process_scale``
        (the only branch supported by expert offload today): float32 →
        uint32 bit-reinterpret → int64 zero-extension. Each expert buffer is
        encoded independently (per-channel encoding is element-wise), so the
        transformation is applied per-expert without cross-expert ops.

        After this runs the CPU buffer dtype changes from float32 to int64,
        matching ``layer.w13_weight_scale.dtype`` on the NPU.
        """
        import numpy as np

        for attr_name in ("w13_weight_scale", "w2_weight_scale"):
            if attr_name not in self.scale_cpu_buffers:
                continue
            for layer_idx, expert_buffers in enumerate(self.scale_cpu_buffers[attr_name]):
                for eid, buf in enumerate(expert_buffers):
                    if buf is None:
                        continue
                    # buf: float32, shape per-expert (e.g. (2*IN,) for w13)
                    scale_np = np.ascontiguousarray(buf.cpu().numpy()).astype(np.float32)
                    # Bit-reinterpret float32 bytes as uint32, then
                    # zero-extend to int64 — identical to device process_scale
                    # per-channel branch.
                    scale_np.dtype = np.uint32
                    encoded = scale_np.astype(np.int64)
                    encoded_tensor = torch.from_numpy(np.ascontiguousarray(encoded.copy()))
                    encoded_buf = self._allocate_expert_host_tensor(encoded_tensor.shape, encoded_tensor.dtype)
                    encoded_buf.copy_(encoded_tensor)
                    expert_buffers[eid] = encoded_buf

    # ------------------------------------------------------------------ #
    #  Deferred weight-load pool                                          #
    # ------------------------------------------------------------------ #
    #
    # Weight loading is callback-driven: the safetensors loader calls
    # load_w13/load_w2/_load_scale_shard once per shard (~99k calls), serially
    # in the main thread. The per-call strided transpose-copy into pinned
    # memory is ~0.2 GB/s single-threaded, which dominated startup (~9 min).
    #
    # Strategy: each loader callback (a) owns the shard via a synchronous
    # .clone() while the safetensors mmap is still mapped, then (b) submits
    # the strided transpose-copy to a worker pool and returns immediately.
    # The main thread keeps pulling shards while the pool churns through
    # copies concurrently. drain_load_pool() barriers before _finalize_offload
    # reads the buffers. Because the deferred copy reads the owned clone (not
    # the mmap view), it stays correct after the safetensors mmap is unmapped
    # (which happens before _finalize_offload runs).

    def _get_load_pool(self) -> ThreadPoolExecutor:
        if self._load_pool is None:
            # Pin torch intra-op threads to 1: otherwise each copy_ spawns
            # nproc libgomp threads and 32 workers x 640 cores exhausts the
            # thread limit (EAGAIN). Parallelism comes from the pool itself.
            self._saved_num_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            self._load_pool = ThreadPoolExecutor(max_workers=self._LOAD_POOL_WORKERS, thread_name_prefix="offload-load")
            if not self._load_phase_start:
                self._load_phase_start = time.perf_counter()
            logger.info("[OFFLOAD] starting parallel weight load (workers=%d)", self._LOAD_POOL_WORKERS)
        return self._load_pool

    def _copy_exclusive_loaded_shard(self, target, loaded, copy_fn, *args):
        """Own checkpoint input in a bounded arena, or copy synchronously."""
        if not self._load_phase_start:
            self._load_phase_start = time.perf_counter()
        try:
            if self.offload_config.exclusive_load_pool_enabled:
                if self._exclusive_load_pool is None:
                    capacity = self.offload_config.exclusive_load_pool_size_mb * 1024 * 1024
                    self._exclusive_load_pool = LoadBufferPool(
                        capacity,
                        self._get_load_pool(),
                        lambda size: torch.empty(size, dtype=torch.uint8, device="cpu"),
                        max_pending=self._LOAD_POOL_DRAIN_EVERY,
                    )
                    logger.info(
                        "[EXCLUSIVE-LOAD] staging enabled: capacity_bytes=%d workers=%d",
                        capacity, self._LOAD_POOL_WORKERS,
                    )
                nbytes = loaded.numel() * loaded.element_size()
                shape, dtype = tuple(loaded.shape), loaded.dtype
                if self._exclusive_load_pool.submit(
                    nbytes,
                    lambda storage, offset: storage.narrow(0, offset, nbytes).view(dtype).reshape(shape),
                    lambda staging: staging.copy_(loaded),
                    lambda staging: copy_fn(target, staging, *args),
                ):
                    return
            copy_fn(target, loaded, *args)
        except BaseException:
            # A failed copy/worker must not leave writers running or torch
            # intra-op threads changed while startup unwinds.
            self.drain_load_pool()
            raise

    def _track_load_future(self, fut) -> None:
        self._load_futures.append(fut)
        if len(self._load_futures) >= self._LOAD_POOL_DRAIN_EVERY:
            self._drain_futures()

    def _drain_futures(self) -> None:
        if not self._load_futures:
            return
        # f.result() re-raises any worker exception (e.g. shape mismatch).
        n = len(self._load_futures)
        for f in self._load_futures:
            f.result()
        self._load_futures.clear()
        previously_drained = getattr(self, "_drained_shards", 0)
        self._drained_shards = previously_drained + n
        t0 = getattr(self, "_load_phase_start", None)
        crossed_progress_boundary = (
            self._drained_shards // self._LOAD_PROGRESS_LOG_EVERY > previously_drained // self._LOAD_PROGRESS_LOG_EVERY
        )
        if t0 and crossed_progress_boundary:
            elapsed = time.perf_counter() - t0
            logger.info(
                "[OFFLOAD] weight load progress: %d shards copied (%.0f shards/s, %.0fs elapsed)",
                self._drained_shards,
                self._drained_shards / max(elapsed, 1e-6),
                elapsed,
            )

    def drain_load_pool(self) -> None:
        """Wait for all deferred weight copies to finish.

        Safe to call after the safetensors mmap is unmapped: deferred copies
        read owned clones or arena views, not checkpoint mmap views.
        """
        try:
            if self._exclusive_load_pool is not None:
                pool = self._exclusive_load_pool
                try:
                    pool.close()
                finally:
                    logger.info(
                        "[EXCLUSIVE-LOAD] capacity_bytes=%d peak_in_use_bytes=%d "
                        "staged_shards=%d synchronous_shards=%d backpressure_wait=%.2fs",
                        pool.capacity_bytes, pool.peak_in_use_bytes,
                        pool.submitted, pool.synchronous, pool.wait_seconds,
                    )
                    self._exclusive_load_pool = None
            self._drain_futures()
        finally:
            if self._load_pool is not None:
                self._load_pool.shutdown(wait=True)
                self._load_pool = None
            if self._saved_num_threads is not None:
                torch.set_num_threads(self._saved_num_threads)
                self._saved_num_threads = None
            if self._load_phase_start:
                self._weight_load_secs = time.perf_counter() - self._load_phase_start
                self._load_phase_start = 0.0

    # -- int4 packing helper for W4A8_DYNAMIC checkpoints -- #

    @staticmethod
    def _pack_int4_dim0(weight: torch.Tensor) -> torch.Tensor:
        """Pack pairs of int4 values along dim 0.

        W4A8_DYNAMIC (msModelSlim new_quant_version) checkpoint weights store
        one int4 value per int8 element along the output dimension.  The
        device tensor expects two int4 values packed into one int8 byte,
        halving dim 0.  This helper performs that packing.

        For w1/w3 shard ``(IN, H)`` -> ``(IN // 2, H)``.
        For w2 ``(H, IN)`` -> ``(H // 2, IN)``.
        """
        if weight.dtype != torch.int8:
            weight = weight.to(torch.int8)
        assert weight.shape[0] % 2 == 0, f"dim 0 must be even for int4 packing, got {weight.shape[0]}"
        pairs = weight.reshape(weight.shape[0] // 2, 2, *weight.shape[1:])
        lo = pairs[:, 0] & 0x0F
        hi = pairs[:, 1] & 0x0F
        return ((hi << 4) | lo).contiguous()

    # -- worker copy kernels (static: no self, no shared mutable state) -- #

    @staticmethod
    def _copy_w13_shard(cpu: torch.Tensor, owned: torch.Tensor, shard_id: str, intermed: int) -> None:
        if shard_id == "w1":
            cpu[:, :intermed].copy_(owned.t())
        elif shard_id == "w3":
            cpu[:, intermed : intermed + owned.shape[0]].copy_(owned.t())

    @staticmethod
    def _copy_w2(dst: torch.Tensor, owned: torch.Tensor) -> None:
        dst.copy_(owned.t())

    @staticmethod
    def _copy_scale_assembled(target: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor) -> None:
        assembled = torch.cat([w1, w3], dim=0)
        if target.dtype == torch.uint8:
            # W4A8_MXFP: store the post-layout bytes so the 1D buffer matches
            # the post-process device slot element order (the device path
            # applies reshape(...,k//2,2).transpose to the e8m0 scale).
            from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import apply_mxfp4_weight_scale_layout

            assembled = apply_mxfp4_weight_scale_layout(assembled.view(torch.uint8))
        target.copy_(assembled.reshape(target.shape))

    @staticmethod
    def _copy_scale_direct(target: torch.Tensor, owned: torch.Tensor) -> None:
        if target.dtype == torch.uint8:
            from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import apply_mxfp4_weight_scale_layout

            owned = apply_mxfp4_weight_scale_layout(owned.view(torch.uint8))
        target.copy_(owned.reshape(target.shape))

    # ------------------------------------------------------------------ #
    #  Weight-load entry points (called by the safetensors loader)        #
    # ------------------------------------------------------------------ #

    def register_gate_weights(self, _model):
        """Store an fp32 NPU copy of gate.weight for each MoE layer.

        Called from _finalize_offload() after all MoE layers are registered.
        Used by predict_next_layer_experts_npu() so prediction runs on-device
        and can be captured in a CUDA/NPU graph.
        """
        # moe_layers is the authoritative registration order used by every
        # per-layer offload array. Its entries are RoutedExperts objects, so
        # the runner propagates the owning model gate onto each entry. This is
        # model-agnostic (DeepSeek and Kimi K3 use different wrapper classes)
        # and keeps missing gates represented by None rather than shifting all
        # later layer indices.
        self._gate_weights_npu = []
        for layer in self.moe_layers:
            gate = getattr(layer, "gate", None)
            gate_param = getattr(gate, "weight", None)
            self._gate_weights_npu.append(None if gate_param is None else gate_param.data.float().clone())
        logger.info("[PREFETCH] registered gate weights for %d MoE layers", len(self._gate_weights_npu))

    def _register_layer_gate(self, layer):
        """Stage one MoE layer's gate.weight for prefetch prediction.

        Single-layer counterpart to register_gate_weights(), for layers
        registered after _finalize_offload (e.g. the MTP draft MoE). Keeps
        _gate_weights_npu index-aligned with moe_layers so
        predict_next_layer_experts_npu can look up
        _gate_weights_npu[next_idx] for every registered layer.

        No-op before _finalize_offload has built the runtime buffers (the
        target layers are covered in bulk there). A missing gate is appended
        as None to preserve index alignment.
        """
        if not self.offload_config.expert_prefetch_enabled:
            return
        if not hasattr(self, "topk_ids_h"):
            return
        gate = getattr(layer, "gate", None)
        gate_param = getattr(gate, "weight", None)
        self._gate_weights_npu.append(None if gate_param is None else gate_param.data.float().clone())
        logger.info(
            "[PREFETCH] registered gate weight for post-finalize layer (total gates=%d, moe_layers=%d)",
            len(self._gate_weights_npu),
            len(self.moe_layers),
        )

    def _shard_local(self, global_eid: int) -> int | None:
        """Map a GLOBAL expert id to the CPU weight buffer's local index.

        shard-per-rank: this rank owns shard [base, base+shard); return the
        local index, or None if the expert isn't owned here (caller skips the
        load). Other modes: identity — the buffer is full (global-indexed) or
        shared (global-indexed mmap slice).
        """
        if not self.offload_config.shard_per_rank:
            return global_eid
        local = global_eid - self._shard_base
        return local if 0 <= local < self._shard_size else None

    def load_w13(self, layer_moe_idx: int, expert_id: int, loaded_weight: torch.Tensor, shard_id: str):
        """Store w1/w3 shard to CPU buffer (transposed) via the load pool."""
        self._weight_load_calls += 1
        if self.native_mxfp4_enabled:
            self._load_native_field(layer_moe_idx, expert_id, shard_id, "weight", loaded_weight)
            return
        idx = self._shard_local(expert_id)
        if idx is None:
            return  # shard-per-rank: expert not owned by this rank
        cpu = self.w13_weights_cpu[layer_moe_idx][idx]
        if cpu is None:
            return  # Resident expert is loaded directly by the original NPU loader.
        intermed = cpu.shape[1] // 2
        if loaded_weight.ndim > 0 and loaded_weight.shape[0] > intermed:
            if loaded_weight.shape[0] == 2 * intermed:
                loaded_weight = self._pack_int4_dim0(loaded_weight)
            else:
                loaded_weight = loaded_weight.narrow(0, 0, intermed)
        if self.offload_config.exclusive_expert_storage:
            self._copy_exclusive_loaded_shard(cpu, loaded_weight, self._copy_w13_shard, shard_id, intermed)
            return
        owned = loaded_weight.cpu().clone()
        fut = self._get_load_pool().submit(self._copy_w13_shard, cpu, owned, shard_id, intermed)
        self._track_load_future(fut)

    def load_w2(self, layer_moe_idx: int, expert_id: int, loaded_weight: torch.Tensor):
        """Store w2 weight to CPU buffer (transposed) via the load pool."""
        self._weight_load_calls += 1
        if self.native_mxfp4_enabled:
            self._load_native_field(layer_moe_idx, expert_id, "w2", "weight", loaded_weight)
            return
        idx = self._shard_local(expert_id)
        if idx is None:
            return  # shard-per-rank: expert not owned by this rank
        dst = self.w2_weights_cpu[layer_moe_idx][idx]
        if dst is None:
            return
        if self.offload_config.exclusive_expert_storage:
            self._copy_exclusive_loaded_shard(dst, loaded_weight, self._copy_w2)
            return
        owned = loaded_weight.cpu().clone()
        fut = self._get_load_pool().submit(self._copy_w2, dst, owned)
        self._track_load_future(fut)

    # ------------------------------------------------------------------ #
    #  Scale / offset helpers (quantized models only)                     #
    # ------------------------------------------------------------------ #

    def _load_scale_shard(
        self, layer_moe_idx: int, expert_id: int, attr_name: str, shard_id: str, loaded_weight: torch.Tensor
    ):
        """Load a scale/offset shard into its CPU buffer via the load pool.

        w13 scale/offset arrives as two shards (w1, w3) that must be
        concatenated along dim 0. We stash the first-arriving owned clone in
        _scale_shard_temp and assemble when the second shard arrives.
        w2 scale/offset is a single shard — clone and defer directly.
        """
        self._weight_load_calls += 1
        if self.native_mxfp4_enabled:
            if attr_name not in ("w13_weight_scale", "w2_weight_scale"):
                raise ValueError(f"Unsupported native MXFP4 quantization attribute {attr_name}")
            self._load_native_field(layer_moe_idx, expert_id, shard_id, "scale", loaded_weight)
            return
        assert shard_id in ("w1", "w2", "w3"), f"unexpected shard_id: {shard_id}"
        if "scale_bias" in attr_name:
            target_dict = self.scale_bias_cpu_buffers
        elif "scale" in attr_name:
            target_dict = self.scale_cpu_buffers
        else:
            target_dict = self.offset_cpu_buffers
        # shard-per-rank: skip scales for non-owned experts and index the
        # shard-sized buffer locally (mirrors load_w13/load_w2).
        local_eid = self._shard_local(expert_id)
        if local_eid is None:
            return  # shard-per-rank: scale not owned by this rank
        target = target_dict[attr_name][layer_moe_idx][local_eid]
        if target is None:
            return
        if self.offload_config.exclusive_expert_storage:
            self._copy_exclusive_loaded_shard(
                target, loaded_weight, self._copy_exclusive_scale_shard, shard_id, attr_name
            )
            return
        if attr_name.startswith("w13_"):
            key = (layer_moe_idx, expert_id, attr_name)
            pending_shard = self._scale_shard_temp.pop(key, None)
            if pending_shard is not None:
                # Second shard — own it, then defer cat + copy.
                cur_shard = loaded_weight.cpu().clone()
                if shard_id == "w1":
                    w1, w3 = cur_shard, pending_shard
                else:
                    w1, w3 = pending_shard, cur_shard
                fut = self._get_load_pool().submit(self._copy_scale_assembled, target, w1, w3)
                self._track_load_future(fut)
            else:
                # First shard — stash an owned clone.
                self._scale_shard_temp[key] = loaded_weight.cpu().clone()
        else:
            # w2 scale/offset — single shard.
            owned = loaded_weight.cpu().clone()
            fut = self._get_load_pool().submit(self._copy_scale_direct, target, owned)
            self._track_load_future(fut)

    def refresh_fp32_scales(self):
        """Recompute the derived fp32 per-expert scale after weight loading.

        Device experts are already in place (loaded by the weight loader and
        process_weights_after_loading); this only refreshes
        w13_weight_scale_fp32 from the freshly-loaded w13_weight_scale.
        """
        for i, layer in enumerate(self.moe_layers):
            ndev = min(self.num_device_experts_for_layer(i), _expert_weight(layer, "w13_weight").shape[0])
            if hasattr(layer, "w13_weight_scale_fp32"):
                for j in range(ndev):
                    layer.w13_weight_scale_fp32[j].copy_(layer.w13_weight_scale.data[j].to(torch.float32))

    def create_prefill_pool(self):
        """Allocate prefill pool tensors on NPU with full expert count.

        Called from _finalize_offload() after decode buffers are set up.
        Creates ndl device tensors each holding all experts (e.g. 128).
        These are used when num_tokens > offload_threshold (large-batch
        prefill), loaded via full-overwrite in _prefill_load_layer.
        """
        if self._prefill_initialized:
            return
        if not self.moe_layers:
            return
        ndl = self.num_device_layers
        pool_layer = self.moe_layers[0]
        _pool_w13 = _expert_weight(pool_layer, "w13_weight")
        dev = _pool_w13.device
        dt = _pool_w13.dtype
        # Size the pool to the per-rank EP shard, NOT the global expert count.
        # The All2All prefill GMM (aclnnGroupedMatmulWeightNz) requires
        # groupList == weight.dim0; groupList = shard, so the pool must hold
        # exactly `shard` experts per rank. mc_shard_size == num_total//ep_size,
        # which is ntotal for single-card (ep_size=1) — so single-card is
        # unchanged (pool holds all experts), multi-card holds the rank's shard.
        ntotal = self.mc_shard_size

        for _ in range(ndl):
            self._alloc_prefill_pool_slot(pool_layer, dev, dt, ntotal)

        # Cast prefill pool weight tensors to the on-device format (kernel
        # requires it). Must happen BEFORE loading data — same order as decode
        # path: create → format-cast → copy_(cpu → npu).
        self._cast_prefill_pool_format(dev, dt)

        # Prefill log2phy: identity — all experts mapped to their slots
        self._prefill_log2phy = torch.arange(ntotal, dtype=torch.int32, device=dev)

        # Pre-initialize all pool slots with layer 0 weights so that
        # profile_run / _dummy_run (which may use prefill path) has
        # valid data.  Subsequent _prefill_load_layer calls will
        # overwrite with the correct per-layer weights.
        self._init_prefill_pool_data(dev, ntotal, ndl)
        self._prefill_pool_owner = [-1] * ndl
        self._prefill_initialized = True
        logger.info(
            "[PREFILL_POOL] allocated %d layers × %d experts, w13[0].shape=%s w2[0].shape=%s",
            ndl,
            ntotal,
            tuple(self._prefill_w13[0].shape),
            tuple(self._prefill_w2[0].shape),
        )

    def _alloc_prefill_pool_slot(self, pool_layer, dev, dt, ntotal: int):
        """Append one prefill-pool slot (weights always; scales/offsets/scale_bias
        only if the layer carries them). Weights use the layer dtype `dt`;
        per-channel fp32 scales use float32; the rest use their source dtype."""
        # (target_attr, source_attr, dtype_override)
        quant_specs = [
            ("_prefill_w13_scale", "w13_weight_scale", None),
            ("_prefill_w13_scale_fp32", "w13_weight_scale_fp32", torch.float32),
            ("_prefill_w13_offset", "w13_weight_offset", None),
            ("_prefill_w2_scale", "w2_weight_scale", None),
            ("_prefill_w2_offset", "w2_weight_offset", None),
            ("_prefill_w13_scale_bias", "w13_scale_bias", None),
            ("_prefill_w2_scale_bias", "w2_scale_bias", None),
        ]
        self._prefill_w13.append(
            torch.empty((ntotal,) + tuple(_expert_weight(pool_layer, "w13_weight").shape[1:]), dtype=dt, device=dev)
        )
        self._prefill_w2.append(
            torch.empty((ntotal,) + tuple(_expert_weight(pool_layer, "w2_weight").shape[1:]), dtype=dt, device=dev)
        )
        for tgt, src, dtype_override in quant_specs:
            if not hasattr(pool_layer, src):
                continue
            src_t = getattr(pool_layer, src)
            dtype = dtype_override if dtype_override is not None else src_t.dtype
            # MXFP scales are reshape(..., N, K//2, 2).transpose(-3, -2)
            # views. GMM consumes that physical layout: matching shape and
            # logical values alone is insufficient. Preserve the source strides
            # when expanding the expert dimension for the prefill pool.
            getattr(self, tgt).append(
                torch.empty_strided((ntotal,) + tuple(src_t.shape[1:]), src_t.stride(), dtype=dtype, device=dev)
            )

    def _cast_prefill_pool_format(self, dev, dt):
        """Cast prefill-pool weight tensors to the on-device (kernel) format.

        Must run BEFORE data is loaded (same create → format-cast ordering as
        the decode path). dtype-dispatched:
          - int8 (W8A8): straight FRACTAL_NZ cast.
          - int32 (W4A8_DYNAMIC): rebuild via int8 backing → NZ → view int32
            (an empty int32 tensor can't be NZ-cast directly).
          - uint8 (W4A8_MXFP): cast29 on the pre-transpose shape, then transpose.
        """
        n = len(self._prefill_w13)
        if dt == torch.int8:
            from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

            for i in range(n):
                self._prefill_w13[i] = torch_npu.npu_format_cast(self._prefill_w13[i], ACL_FORMAT_FRACTAL_NZ)
                self._prefill_w2[i] = torch_npu.npu_format_cast(self._prefill_w2[i], ACL_FORMAT_FRACTAL_NZ)
        elif dt == torch.int32:
            from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

            for i in range(n):
                t13 = self._prefill_w13[i]
                t2 = self._prefill_w2[i]
                t13_nz = torch_npu.npu_format_cast(
                    torch.empty(t13.shape[:-1] + (t13.shape[-1] * 4,), dtype=torch.int8, device=dev),
                    ACL_FORMAT_FRACTAL_NZ,
                )
                t2_nz = torch_npu.npu_format_cast(
                    torch.empty(t2.shape[:-1] + (t2.shape[-1] * 4,), dtype=torch.int8, device=dev),
                    ACL_FORMAT_FRACTAL_NZ,
                )
                self._prefill_w13[i] = t13_nz.view(torch.int32)
                self._prefill_w2[i] = t2_nz.view(torch.int32)
        elif dt == torch.uint8:
            for i in range(n):
                for attr in ("_prefill_w13", "_prefill_w2"):
                    t = getattr(self, attr)[i]
                    t = torch_npu.npu_format_cast(
                        t.transpose(1, 2).contiguous().view(torch.uint8),
                        29,
                        customize_dtype=torch.float8_e4m3fn,
                        input_dtype=torch_npu.float4_e2m1fn_x2,
                    )
                    getattr(self, attr)[i] = t.transpose(1, 2)

    def _build_prefill_h2d_tasks(
        self,
        layer_idx: int,
        pool_slot: int,
        source_eid: int,
        destination_eid: int,
    ) -> list[H2DCopyTask]:
        """Build weight and quant tasks for one prefill-pool expert."""
        if self.native_mxfp4_enabled:
            return [self._native_upload_task(
                layer_idx, source_eid, self._prefill_w13[pool_slot], self._prefill_w2[pool_slot],
                self._prefill_w13_scale[pool_slot], self._prefill_w2_scale[pool_slot],
                destination_eid, f"native-prefill[L{layer_idx},E{source_eid}->P{pool_slot}:E{destination_eid}]",
            )]
        w13_start = destination_eid * self.w13_expert_size_bytes
        w2_start = destination_eid * self.w2_expert_size_bytes
        w13_dst = self._prefill_w13[pool_slot].untyped_storage()[w13_start : w13_start + self.w13_expert_size_bytes]
        w2_dst = self._prefill_w2[pool_slot].untyped_storage()[w2_start : w2_start + self.w2_expert_size_bytes]
        tasks = [
            H2DCopyTask(
                source=self._expert_src_storage(layer_idx, source_eid, "w13"),
                destination=w13_dst,
                nbytes=self.w13_expert_size_bytes,
                name=(f"prefill-w13[L{layer_idx},E{source_eid}->P{pool_slot}:E{destination_eid}]"),
            ),
            H2DCopyTask(
                source=self._expert_src_storage(layer_idx, source_eid, "w2"),
                destination=w2_dst,
                nbytes=self.w2_expert_size_bytes,
                name=(f"prefill-w2[L{layer_idx},E{source_eid}->P{pool_slot}:E{destination_eid}]"),
            ),
        ]

        local_eid = self._shard_local(source_eid)
        quant_specs = (
            (self.scale_cpu_buffers, "w13_weight_scale", self._prefill_w13_scale),
            (self.scale_cpu_buffers, "w2_weight_scale", self._prefill_w2_scale),
            (self.offset_cpu_buffers, "w13_weight_offset", self._prefill_w13_offset),
            (self.offset_cpu_buffers, "w2_weight_offset", self._prefill_w2_offset),
            (self.scale_bias_cpu_buffers, "w13_scale_bias", self._prefill_w13_scale_bias),
            (self.scale_bias_cpu_buffers, "w2_scale_bias", self._prefill_w2_scale_bias),
        )
        for cpu_buffers, attr_name, prefill_buffers in quant_specs:
            if (
                pool_slot >= len(prefill_buffers)
                or attr_name not in cpu_buffers
                or layer_idx >= len(cpu_buffers[attr_name])
            ):
                continue
            dst = prefill_buffers[pool_slot][destination_eid]
            if local_eid is not None and local_eid < len(cpu_buffers[attr_name][layer_idx]):
                pool = getattr(self, "_exclusive_pool", None)
                src_tensor = (pool.source(layer_idx, source_eid)[attr_name] if pool is not None
                              else cpu_buffers[attr_name][layer_idx][local_eid])
                source = src_tensor.reshape(dst.shape)
                nbytes = src_tensor.numel() * src_tensor.element_size()
            else:
                source = self._shared_h2d_source(layer_idx, source_eid, attr_name)
                nbytes = dst.numel() * dst.element_size()
            if getattr(self.offload_config, "exclusive_quant_layout_prepack_enabled", False):
                source, dst = quant_copy_views(source, dst)
            tasks.append(
                H2DCopyTask(
                    source=source,
                    destination=dst,
                    nbytes=nbytes,
                    name=(f"prefill-{attr_name}[L{layer_idx},E{source_eid}->P{pool_slot}:E{destination_eid}]"),
                )
            )
        return tasks

    def _refresh_prefill_fp32_scale(self, pool_slot: int, num_experts: int) -> None:
        if pool_slot >= len(self._prefill_w13_scale_fp32) or pool_slot >= len(self._prefill_w13_scale):
            return
        count = min(num_experts, self._prefill_w13_scale[pool_slot].shape[0])
        for eid in range(count):
            self._prefill_w13_scale_fp32[pool_slot][eid].copy_(
                self._prefill_w13_scale[pool_slot][eid].to(torch.float32), non_blocking=True
            )

    def _init_prefill_pool_data(self, dev, ntotal: int, ndl: int):
        """Load layer 0 weights into all prefill pool slots.

        Prefill pool tensors are already NZ-cast at this point (done in
        create_prefill_pool). Route the initial full overwrite through the
        configured H2D transport, just like runtime prefill/decode loading.
        """
        del dev
        num_source_experts = min(ntotal, len(self.w13_weights_cpu[0]))
        with torch_npu.npu.stream(self.load_stream):
            for slot in range(ndl):
                tasks = []
                for local_eid in range(num_source_experts):
                    source_eid = self._shard_base + local_eid if self.offload_config.shard_per_rank else local_eid
                    pool = getattr(self, "_exclusive_pool", None)
                    resident_slot = next((s for (idx, s), e in pool.resident.items()
                                          if idx == 0 and e == source_eid), -1) if pool is not None else -1
                    if resident_slot >= 0:
                        tasks.extend(self._build_prefill_local_d2d_tasks(0, slot, resident_slot, local_eid, source_eid))
                    else:
                        tasks.extend(self._build_prefill_h2d_tasks(0, slot, source_eid, local_eid))
                self._get_h2d_transport().copy_batch(tasks)
                self._refresh_prefill_fp32_scale(slot, num_source_experts)
            self._synchronize_h2d()

    def _prefill_load_layer(self, layer_idx: int, log2phy: torch.Tensor):
        """Load experts for model layer layer_idx into the prefill pool.

        For W8A8: loads into normal-format scratch, then casts to NZ.
        For unquantized: loads directly into pool tensors via copy_().
        Pool slot = layer_idx % ndl.  No slot_owner tracking needed —
        log2phy is set to identity for prefill.

        With ``prefill_delta_load`` / ``prefill_split_gmm``
        (prefill expert paging) the load becomes residency-aware:

        * experts resident in the decode pool (``log2phy[eid] >= 0``) are
          copied D2D from their decode slot (split mode: not loaded at all —
          the split GMM reads them in place);
        * experts already held by this pool slot from an earlier forward of
          the SAME layer are skipped entirely (weights are immutable);
        * everything else is H2D from the pinned CPU buffers.

        NOTE: Do NOT modify the layer's own log2phy here — decode path
        relies on it staying with 32-expert mapping.  Prefill path in
        apply() explicitly uses self._prefill_log2phy instead.
        """
        if getattr(self, "_exclusive_host_worker", None) is not None:
            self._drain_exclusive_host_work()
        ndl = self.num_device_layers
        pool_slot = layer_idx % ndl
        ntotal = self.num_total_experts
        is_w8a8 = self._prefill_w13[pool_slot].dtype == torch.int8
        exclusive = getattr(self, "_exclusive_pool", None)
        npu_buffers = exclusive is not None and any(exclusive.npu_buffer_limits.values())
        if npu_buffers and (exclusive.npu_pending_slots or exclusive.npu_pending_downloads):
            # A phase transition may precede the target's reactive callback.
            # Retire ordered ownership before Prefill reads Host/decode payloads.
            self._synchronize_h2d()

        split = self.offload_config.prefill_split_gmm
        delta = self.offload_config.prefill_delta_load or split

        if self._debug:
            logger.info(
                "[PREFILL_LOAD] layer=%d pool_slot=%d ntotal=%d is_w8a8=%s delta=%s split=%s",
                layer_idx, pool_slot, ntotal, is_w8a8, delta, split,
            )

        # Split mode reads the decode slots LIVE during the GMM, so the
        # residency must be re-captured every forward even when the pool
        # itself is already up to date (decode LRC may have swapped experts
        # between prefill forwards).  FUSED_MC2 fuses dispatch+MLP+combine
        # and cannot be row-split — fall back to a full (non-holey) pool.
        if split:
            from vllm_ascend.ascend_forward_context import MoECommType

            if _EXTRA_CTX.moe_comm_type == MoECommType.FUSED_MC2:
                split = False
                delta = delta and self.offload_config.prefill_delta_load

        owner_hit = delta and self._prefill_pool_owner[pool_slot] == layer_idx
        residency = None
        if delta and (split or not owner_hit):
            # Decode-pool residency for THIS layer, host side.  log2phy
            # tracks the decode slots (hot-expert preload initially, LRC
            # swaps when decode runs on this card); on a PD-split P node it
            # stays at the initial hot set.  One small synchronous D2H per
            # layer per forward, on the already-synchronizing load path.
            if npu_buffers:
                with exclusive.lock:
                    values = [-1] * ntotal
                    for (idx, slot), eid in exclusive.resident.items():
                        if idx == layer_idx:
                            values[eid] = slot
                # The device map can still be the pre-prediction snapshot.
                residency = torch.tensor(values, dtype=torch.int32, device="cpu")
            else:
                residency = log2phy.detach().to("cpu", non_blocking=False)
            self._prefill_residency_host[layer_idx] = residency

        if owner_hit:
            # Same model layer re-loaded into the same pool slot: expert
            # weights are immutable, so every pool expert is already in
            # place — zero copies (scales included).
            if self._debug:
                logger.info(
                    "[PREFILL_DELTA] layer=%d pool=%d all %d experts already resident, no copies",
                    layer_idx, pool_slot, ntotal,
                )
            return

        tasks, n_h2d, n_d2d, n_skip = self._build_prefill_load_tasks(layer_idx, pool_slot, residency)
        # Split the batch by direction: the resident-expert D2D copies
        # (decode slots -> pool) go to a side stream and overlap the
        # pinned H2D copies on the load stream.  The two sets write
        # disjoint expert rows of the same pool slot, so the only ordering
        # needed is the join below, ahead of the fp32-scale refresh and
        # the host sync.
        d2d_tasks = [t for t in tasks if t.direction == CopyDirection.D2D]
        h2d_tasks = [t for t in tasks if t.direction != CopyDirection.D2D]
        d2d_evt = None
        if d2d_tasks:
            # Anchor the D2D stream at the load stream's current queue
            # position so anything the load stream was already ordered
            # after also orders these decode-slot reads.
            entry_evt = torch_npu.npu.Event()
            self.load_stream.record_event(entry_evt)
            with torch_npu.npu.stream(self._prefill_d2d_stream):
                self._prefill_d2d_stream.wait_event(entry_evt)
                self._get_h2d_transport().copy_batch(d2d_tasks)
                d2d_evt = torch_npu.npu.Event()
                self._prefill_d2d_stream.record_event(d2d_evt)
        with torch_npu.npu.stream(self.load_stream):
            if d2d_evt is not None:
                self.load_stream.wait_event(d2d_evt)
            self._get_h2d_transport().copy_batch(h2d_tasks)
            self._refresh_prefill_fp32_scale(pool_slot, ntotal)
            self._synchronize_h2d()
        self._prefill_pool_owner[pool_slot] = layer_idx

        if self._debug:
            logger.info(
                "[PREFILL_DELTA] layer=%d pool=%d h2d=%d d2d=%d skip_resident=%d split=%s par_d2d=%s",
                layer_idx, pool_slot, n_h2d, n_d2d, n_skip, split, d2d_evt is not None,
            )

    def _build_prefill_load_tasks(self, layer_idx: int, pool_slot: int, residency):
        """Build the (delta-aware) copy tasks that fill pool_slot for
        layer_idx.  Returns (tasks, n_h2d, n_d2d, n_skip)."""
        ntotal = self.num_total_experts
        split = self.offload_config.prefill_split_gmm
        tasks = []
        n_h2d = n_d2d = n_skip = 0
        for eid in range(ntotal):
            src_slot = int(residency[eid]) if residency is not None else -1
            if src_slot >= 0:
                if split:
                    # Split mode: resident experts are read in place from
                    # their decode slots by GMM-1; the pool keeps a hole at
                    # this id (group_list count 0 keeps the GMM away).
                    n_skip += 1
                    continue
                tasks.extend(self._build_prefill_local_d2d_tasks(layer_idx, pool_slot, src_slot, eid, eid))
                n_d2d += 1
                continue
            tasks.extend(self._build_prefill_h2d_tasks(layer_idx, pool_slot, eid, eid))
            n_h2d += 1
        return tasks, n_h2d, n_d2d, n_skip

    def _build_prefill_local_d2d_tasks(
        self,
        layer_idx: int,
        pool_slot: int,
        source_slot: int,
        destination_slot: int,
        expert_id: int,
    ) -> list[H2DCopyTask]:
        """Build same-rank prefill copies without typed weight ``copy_``.

        The 950DT aclnn-only runtime rejects ``Tensor.copy_`` when the weight
        tensor carries an internal format.  The single-card path avoids that
        dispatch by copying the raw weight storages.  Keep the same
        representation for the resident-expert D2D; quantization metadata
        remains ordinary-format typed tensors.
        """
        layer = self.moe_layers[layer_idx]
        tasks = []
        weight_specs = (
            ("w13", self._prefill_w13, self.w13_expert_size_bytes),
            ("w2", self._prefill_w2, self.w2_expert_size_bytes),
        )
        for name, prefill_buffers, nbytes in weight_specs:
            start = destination_slot * nbytes
            source = self._expert_device_storage(layer, source_slot, name)
            destination = prefill_buffers[pool_slot].untyped_storage()[start : start + nbytes]
            tasks.append(
                H2DCopyTask(
                    source=source,
                    destination=destination,
                    nbytes=nbytes,
                    name=(
                        f"prefill-local-d2d-{name}[L{layer_idx},"
                        f"E{expert_id},S{source_slot}->P{pool_slot}:"
                        f"E{destination_slot}]"
                    ),
                    direction=CopyDirection.D2D,
                )
            )

        for name, source, destination in self._prefill_device_components(
            layer_idx, pool_slot, source_slot, destination_slot, include_weights=False
        ):
            nbytes = source.numel() * source.element_size()
            if getattr(self.offload_config, "exclusive_quant_layout_prepack_enabled", False):
                source, destination = quant_copy_views(source, destination)
            tasks.append(
                H2DCopyTask(
                    source=source,
                    destination=destination,
                    nbytes=nbytes,
                    name=(
                        f"prefill-local-d2d-{name}[L{layer_idx},"
                        f"E{expert_id},S{source_slot}->P{pool_slot}:"
                        f"E{destination_slot}]"
                    ),
                    direction=CopyDirection.D2D,
                )
            )
        return tasks

    def _expert_device_storage(self, layer, slot: int, which: str):
        """Return one decode slot's raw device bytes without changing layout."""
        size = self.w13_expert_size_bytes if which == "w13" else self.w2_expert_size_bytes
        start = slot * size
        return _expert_weight(layer, f"{which}_weight").data.untyped_storage()[start : start + size]

    def _prefill_device_components(
        self,
        layer_idx: int,
        pool_slot: int,
        source_slot: int,
        destination_slot: int,
        *,
        include_weights: bool = True,
    ) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
        """Return matching typed views for local prefill copies."""
        layer = self.moe_layers[layer_idx]
        components = []
        if include_weights:
            components.extend(
                [
                    (
                        "w13",
                        _expert_weight(layer, "w13_weight").data[source_slot],
                        self._prefill_w13[pool_slot][destination_slot],
                    ),
                    (
                        "w2",
                        _expert_weight(layer, "w2_weight").data[source_slot],
                        self._prefill_w2[pool_slot][destination_slot],
                    ),
                ]
            )
        quant_specs = (
            ("w13_weight_scale", self._prefill_w13_scale),
            ("w2_weight_scale", self._prefill_w2_scale),
            ("w13_weight_offset", self._prefill_w13_offset),
            ("w2_weight_offset", self._prefill_w2_offset),
            ("w13_scale_bias", self._prefill_w13_scale_bias),
            ("w2_scale_bias", self._prefill_w2_scale_bias),
        )
        for attr_name, prefill_buffers in quant_specs:
            source = getattr(layer, attr_name, None)
            if source is None or pool_slot >= len(prefill_buffers):
                continue
            components.append(
                (attr_name, source.data[source_slot], prefill_buffers[pool_slot][destination_slot])
            )
        for name, source, destination in components:
            if source.shape != destination.shape or source.dtype != destination.dtype:
                raise RuntimeError(
                    "Prefill copies require matching expert tensors: "
                    f"layer={layer_idx}, name={name}, "
                    f"source={tuple(source.shape)}/{source.dtype}, "
                    f"destination={tuple(destination.shape)}/{destination.dtype}"
                )
        return components

    def get_prefill_resident_slots(self, layer_idx: int) -> torch.Tensor:
        """Device int32 [ntotal]: decode slot index per expert, -1 if the
        expert is not in this layer's decode pool.  Consumed by the split-GMM
        path (prefill_split.PrefillSplitCtx) to partition dispatch rows.

        Uses the host residency captured by the last delta prefill load of
        this layer; falls back to reading the live log2phy when the layer was
        loaded by the legacy full-overwrite path.
        """
        host = self._prefill_residency_host.get(layer_idx)
        if host is None:
            layer = self.moe_layers[layer_idx]
            host = layer.log2phy.detach().to("cpu", non_blocking=False)
            self._prefill_residency_host[layer_idx] = host
        dev = self._prefill_w13[layer_idx % self.num_device_layers].device
        return host.to(device=dev, dtype=torch.int32, non_blocking=True)

    # ------------------------------------------------------------------ #
    #  Prefill load pipeline: slot events, blocking fallback, async kick  #
    # ------------------------------------------------------------------ #
    def _prefill_join_load(self, layer_idx: int) -> bool:
        """Join the pending async pool load for this layer's slot, if this
        exact layer was prefetched into it.  True => pool ready."""
        pool_slot = layer_idx % self.num_device_layers
        if self._prefill_slot_load_target.get(pool_slot) != layer_idx:
            return False
        evt = self._prefill_slot_load_done.get(pool_slot)
        if evt is not None:
            torch_npu.npu.current_stream().wait_event(evt)
        self._prefill_slot_load_target[pool_slot] = -1
        return True

    def _prefill_residency_for(self, layer_idx: int):
        """Host residency mirror for layer_idx; D2H once and cache."""
        host = self._prefill_residency_host.get(layer_idx)
        if host is None:
            layer = self.moe_layers[layer_idx]
            host = layer.log2phy.detach().to("cpu", non_blocking=False)
            self._prefill_residency_host[layer_idx] = host
        return host

    def _prefill_pipe_active(self) -> bool:
        """Pipelined prefill loads are available whenever the prefill pool
        is in use: _prefill_kick_load relies only on the slot-event table."""
        # No background Prefill reader may outlive rotating Host ownership.
        return (self._prefill_initialized and not self._skip_prefill
                and getattr(self, "_exclusive_pool", None) is None)

    def _prefill_pipe_update(self, layer_idx: int) -> None:
        """update_weights prefill branch, pipelined.

        Nothing here may block the host: stage the NEXT layer's residency
        D2H non-blockingly (submitted before the slot join so the tiny copy
        is not parked behind the whole load window), record a compute event
        for the next kick's overwrite safety, then join this layer's slot
        event (or fall back to the blocking load on cold start / pipeline
        break).  The next load is kicked from on_prefill_layer_done(layer_idx)
        — after the GMM is submitted — so the kick's host work (task build
        + copy submission) overlaps the GMM execution instead of stalling
        the layer boundary.
        """
        next_idx = layer_idx + 1
        if next_idx < len(self.moe_layers):
            # Fresh residency: the decode LRC may have swapped slots since
            # any cached mirror was written (e.g. across chunked prefill
            # chunks), so the D2H is mandatory — staged BEFORE the slot
            # join (else the compute-stream wait would park this tiny copy
            # behind the whole load window) and blocking-deferred to the
            # post-GMM hook.
            self._prefill_stage_residency(next_idx)
        comp_evt = torch_npu.npu.Event()
        torch_npu.npu.current_stream().record_event(comp_evt)
        self._pipe_comp_evt = comp_evt
        if not self._prefill_join_load(layer_idx):
            if self._debug:
                logger.info("[PREFILL_PIPE] layer=%d not prefetched, blocking fallback", layer_idx)
            self._prefill_load_layer(layer_idx, self.moe_layers[layer_idx].log2phy)

    def _prefill_stage_residency(self, layer_idx: int) -> None:
        """Stage layer_idx's decode-pool residency D2H non-blockingly on
        the current (compute) stream; on_prefill_layer_done consumes it
        (event wait + mirror publish) before kicking the next load."""
        if self._pipe_stage_h is None:
            self._pipe_stage_h = torch.zeros(
                self.num_total_experts, dtype=torch.int32, device="cpu", pin_memory=True
            )
        if self._pipe_stage_evt is not None:
            # A previous stage may still be in flight (its consumer hook
            # never ran, e.g. an aborted forward); retire it before reuse.
            self._pipe_stage_evt.synchronize()
        self._pipe_stage_h.copy_(self.moe_layers[layer_idx].log2phy, non_blocking=True)
        evt = torch_npu.npu.Event()
        torch_npu.npu.current_stream().record_event(evt)
        self._pipe_stage_evt = evt
        self._pipe_stage_layer = layer_idx

    def _prefill_kick_load(self, layer_idx: int, wait_event=None) -> None:
        """Asynchronously fill pool_slot for layer_idx on the load stream.

        Delta-aware (same task builder as the blocking path).  ``wait_event``
        (a compute event recorded after the consuming layer's slot join) is
        joined on the load stream so this load cannot overwrite a pool slot
        the compute stream may still be reading.
        """
        pool_slot = layer_idx % self.num_device_layers
        residency = self._prefill_residency_for(layer_idx)
        with torch_npu.npu.stream(self.load_stream):
            if wait_event is not None:
                self.load_stream.wait_event(wait_event)
            tasks, _, _, _ = self._build_prefill_load_tasks(layer_idx, pool_slot, residency)
            self._get_h2d_transport().copy_batch(tasks)
            self._refresh_prefill_fp32_scale(pool_slot, self.num_total_experts)
            evt = torch_npu.npu.Event()
            self.load_stream.record_event(evt)
        self._prefill_slot_load_done[pool_slot] = evt
        self._prefill_slot_load_target[pool_slot] = layer_idx
        self._prefill_pool_owner[pool_slot] = layer_idx
        if self._debug:
            logger.info("[PREFILL_PIPE] kicked load layer=%d slot=%d", layer_idx, pool_slot)

    def on_prefill_layer_done(self, layer) -> None:
        """Post-GMM hook (called by the quant methods after the prefill GMM
        submitted).  Publish the staged next-layer residency (its D2H ran
        under the GMM submit) and kick the NEXT layer's load here —
        post-GMM-submit — so the kick's host work overlaps the GMM
        execution instead of stalling the layer boundary."""
        try:
            layer_idx = self.moe_layers.index(layer)
        except ValueError:
            return
        if torch.npu.is_current_stream_capturing():
            # Capture dummy run: consuming the staged D2H (event sync) or
            # kicking the next load would operate on a capturing stream.
            # Leave pipe state pending; the next eager forward resumes it.
            return
        if not self._prefill_pipe_active():
            return
        # Plain pipeline: the staged D2H (submitted in _prefill_pipe_update
        # before the slot join) has by now executed under the GMM submit;
        # publish the mirror and kick the next load.
        next_idx = layer_idx + 1
        if next_idx >= len(self.moe_layers):
            return
        if self._pipe_stage_layer == next_idx and self._pipe_stage_evt is not None:
            self._pipe_stage_evt.synchronize()
            self._prefill_residency_host[next_idx] = self._pipe_stage_h.clone()
            self._pipe_stage_layer = -1
            self._pipe_stage_evt = None
        elif next_idx not in self._prefill_residency_host:
            # Stage missed (hook ordering surprise): fresh blocking D2H.
            next_layer = self.moe_layers[next_idx]
            self._prefill_residency_host[next_idx] = next_layer.log2phy.detach().to(
                "cpu", non_blocking=False
            )
        comp_evt = self._pipe_comp_evt
        self._pipe_comp_evt = None
        # comp_evt covers everything the compute stream had done before this
        # layer's slot join — including the previous GMM that read the pool
        # slot this kick is about to overwrite.
        self._prefill_kick_load(next_idx, wait_event=comp_evt)


    # ------------------------------------------------------------------ #
    #  Multi-card prefill: per-rank EP shard into the prefill pool        #
    # ------------------------------------------------------------------ #
    @property
    def mc_shard_size(self) -> int:
        """Experts per rank in standard EP shard (num_total_experts // ep_size)."""
        return self.num_total_experts // max(1, self.ep_size)

    def _get_shard_expert_map(self) -> torch.Tensor:
        """Standard EP shard expert_map for THIS rank, len = num_total_experts.
        Maps global experts in this rank's shard [base, base+shard) to local
        index [0..shard), everything else to -1. Consumed by the AllGather
        dispatcher (it masks topk_ids to local via expert_map != -1 and uses
        active_expert_range = [rank*nel, rank*nel+nel]).
        """
        if getattr(self, "_mc_shard_expert_map", None) is not None:
            return self._mc_shard_expert_map
        shard = self.mc_shard_size
        base = self.ep_rank * shard
        emap = torch.full((self.num_total_experts,), -1, dtype=torch.int32)
        for i in range(shard):
            emap[base + i] = i
        self._mc_shard_expert_map = emap
        return emap

    def _prefill_load_layer_shard(self, layer_idx: int):
        """Multi-card prefill: load THIS rank's EP shard into the prefill pool.

        Standard EP AllGather has rank r own global experts [r*shard:(r+1)*shard]
        and compute them in LOCAL slots [0:shard]. So we load only the rank's
        shard (not all experts) into pool local slots [0:shard]. The pool buffer
        is sized for num_total_experts; slots [shard:] stay unused this forward.
        Mirrors _prefill_load_layer but sharded + per-rank.
        """
        if not self._prefill_initialized or not self.moe_layers:
            return
        ndl = self.num_device_layers
        pool_slot = layer_idx % ndl
        shard = self.mc_shard_size
        base = self.ep_rank * shard

        if self.offload_config.h2d_backend == "memfabric":
            with torch_npu.npu.stream(self.load_stream):
                tasks = []
                for local_i, eid in enumerate(range(base, base + shard)):
                    tasks.extend(self._build_prefill_h2d_tasks(layer_idx, pool_slot, eid, local_i))
                self._get_h2d_transport().copy_batch(tasks)
                self._refresh_prefill_fp32_scale(pool_slot, shard)
                self._synchronize_h2d()
            return

        with torch_npu.npu.stream(self.load_stream):
            for local_i in range(shard):
                eid = base + local_i
                self._prefill_w13[pool_slot].untyped_storage()[
                    local_i * self.w13_expert_size_bytes : (local_i + 1) * self.w13_expert_size_bytes
                ].copy_(self._expert_src_storage(layer_idx, eid, "w13"))
                self._prefill_w2[pool_slot].untyped_storage()[
                    local_i * self.w2_expert_size_bytes : (local_i + 1) * self.w2_expert_size_bytes
                ].copy_(self._expert_src_storage(layer_idx, eid, "w2"))
            # quant scales / offsets / scale_bias (w4a8) — shard only
            for scale_name, prefill_list in [
                ("w13_weight_scale", self._prefill_w13_scale),
                ("w2_weight_scale", self._prefill_w2_scale),
            ]:
                if (
                    pool_slot < len(prefill_list)
                    and scale_name in self.scale_cpu_buffers
                    and layer_idx < len(self.scale_cpu_buffers[scale_name])
                ):
                    for local_i in range(min(shard, len(self.scale_cpu_buffers[scale_name][layer_idx]))):
                        src = self.scale_cpu_buffers[scale_name][layer_idx][local_i]
                        prefill_list[pool_slot][local_i].copy_(src.reshape(prefill_list[pool_slot][local_i].shape))
            for off_name, prefill_list in [
                ("w13_weight_offset", self._prefill_w13_offset),
                ("w2_weight_offset", self._prefill_w2_offset),
            ]:
                if (
                    pool_slot < len(prefill_list)
                    and off_name in self.offset_cpu_buffers
                    and layer_idx < len(self.offset_cpu_buffers[off_name])
                ):
                    for local_i in range(min(shard, len(self.offset_cpu_buffers[off_name][layer_idx]))):
                        src = self.offset_cpu_buffers[off_name][layer_idx][local_i]
                        prefill_list[pool_slot][local_i].copy_(src.reshape(prefill_list[pool_slot][local_i].shape))
            for sb_name, prefill_list in [
                ("w13_scale_bias", self._prefill_w13_scale_bias),
                ("w2_scale_bias", self._prefill_w2_scale_bias),
            ]:
                if (
                    pool_slot < len(prefill_list)
                    and sb_name in self.scale_bias_cpu_buffers
                    and layer_idx < len(self.scale_bias_cpu_buffers[sb_name])
                ):
                    for local_i in range(min(shard, len(self.scale_bias_cpu_buffers[sb_name][layer_idx]))):
                        src = self.scale_bias_cpu_buffers[sb_name][layer_idx][local_i]
                        prefill_list[pool_slot][local_i].copy_(src.reshape(prefill_list[pool_slot][local_i].shape))
            # Sync the load stream so the pool data is valid before the GMM reads
            # it (the apply path continues on the default stream after we return;
            # the host-side block here guarantees the copies are done before the
            # next op is queued).
            self._synchronize_h2d()

    # ------------------------------------------------------------------ #
    #  Forward path: page in experts based on topk_ids                   #
    # ------------------------------------------------------------------ #

    def _read_pf_wait(self, layer_idx: int):
        """Milliseconds the compute stream was blocked at this layer's join.

        Called from the reactive host callback, which is stream-ordered after
        the `end` record, so under graph replay both timestamps are already
        committed. The explicit `end.synchronize()` covers eager, where the
        callback runs inline on the forward thread and the compute stream may
        not have reached the record yet.

        `_pf_wait_bias` is the calibrated cost of the bracket itself (see
        _finalize_offload) and is subtracted so the number approximates the
        stall alone rather than stall + instrument.

        Returns None rather than raising: a device that cannot time events
        inside a captured graph must degrade to "no samples", not kill the run.
        An all-None series makes the summary row VANISH rather than print zeros
        (decode_stats._summarize_series returns None for an empty series), so
        the log lines below are the only way to tell "no stall measured" apart
        from "feature never applied".
        """
        if not self._pf_wait_timing:
            return None
        if layer_idx >= len(self._pf_wait_armed):
            return None
        if not self._pf_wait_probed:
            # One line, on the first read attempt of the run, that separates
            # every failure mode at once: armed=0 means no layer had a wait node
            # to bracket, armed=N with no later "first sample" line means
            # elapsed_time is failing inside the graph.
            self._pf_wait_probed = True
            logger.info(
                "[PREFETCH-WAIT] first read: layer=%d armed=%d/%d bias=%.4f ms",
                layer_idx,
                sum(self._pf_wait_armed),
                len(self._pf_wait_armed),
                self._pf_wait_bias,
            )
        if not self._pf_wait_armed[layer_idx]:
            return None
        try:
            end = self._pf_wait_end[layer_idx]
            end.synchronize()
            raw = float(self._pf_wait_begin[layer_idx].elapsed_time(end))
        except Exception:
            self._pf_wait_fail += 1
            if self._pf_wait_fail == 1:
                # count and carry on. Latching _pf_wait_timing off here
                # also stopped the RECORDING, and because the eager warmup runs
                # before the capture, that silently emptied the captured graph.
                logger.warning(
                    "[PREFETCH-WAIT] elapsed_time failed; pf_wait samples will "
                    "be dropped (recording left on so a warmup-only failure "
                    "does not empty the captured graph)",
                    exc_info=True,
                )
            return None
        # Clamp: a stall shorter than the bracket's own cost is indistinguishable
        # from no stall, and a negative millisecond in the summary is worse than
        # a zero.
        value = raw - self._pf_wait_bias
        if value < 0.0:
            value = 0.0
        self._pf_wait_ok += 1
        if self._pf_wait_ok == 1:
            # Mirrors '[DECODE-STATS] first sample recorded' — a positive
            # signal, so an empty summary row is never ambiguous.
            logger.info(
                "[PREFETCH-WAIT] first sample: layer=%d stall=%.3f ms (raw=%.3f bias=%.4f)",
                layer_idx,
                value,
                raw,
                self._pf_wait_bias,
            )
        return value

    def _finish_pending_predict(self, layer_idx: int) -> None:
        """Consume a trained predictor's in-flight prediction for this layer.

        Called from update_weights and update_weights_multi_card as their first
        act, before the prefetch event pop — the latest point at which the
        prefetch can still be dispatched, and the first at which the real
        routed experts are known.

        It lives here rather than in the decoder layer because the decoder
        layer's forward is traced by Dynamo (DeepseekV4Model is
        @support_torch_compile with fullgraph) and nothing the driver's
        finish() does is traceable. This method is on the apply() side, already
        behind the MoE custom-op boundary — the same boundary that has always
        made this class's own streams, locks and host callbacks safe.

        All four apply() implementations call update_weights /
        update_weights_multi_card unconditionally inside their
        `enable_expert_offload` block, before any prefill-regime branch, and a
        layer can only have launched if it is one of those layers — so the
        launch/finish pairing is structural.

        No-op with the heuristic method (no driver), and for hash layers and
        any layer that did not launch (no pending entry).
        """
        predictor = self.expert_predictor
        if predictor is not None:
            predictor.finish(layer_idx)

    def _finish_next_layer_predict(self, layer_idx: int, compute_stream) -> None:
        """Dispatch a layer-shifted predictor's prediction for layer_idx + 1.

        Called at the END of update_weights[_multi_card], after this layer's
        reactive host callback has been enqueued. The event recorded here is the
        ordering edge that keeps the prefetch H2D for layer_idx + 1 off the
        report thread and off load_stream until layer_idx's on-demand load has
        drained — the reactive callback internally synchronizes load_stream, so
        the compute stream cannot reach this record until that transfer is done.

        No-op for fate and for mode2_har (nothing is ever pending under the
        next layer's key), and the event is only allocated when there is
        something to dispatch, so neither method pays an extra Event per layer
        per capture size.
        """
        predictor = self.expert_predictor
        if predictor is None or not predictor.has_pending(layer_idx + 1):
            return
        ondemand_done = torch_npu.npu.Event()
        compute_stream.record_event(ondemand_done)
        predictor.finish(layer_idx + 1, ondemand_done)

    def update_weights(
        self,
        layer,
        topk_ids: torch.Tensor,
        log2phy: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        router_logits: torch.Tensor | None = None,
        renormalize: bool = False,
        scoring_func: str = "softmax",
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float = 1.0,
        is_hash_routed: bool = False,
    ) -> int:
        """Incrementally page in needed experts, overwriting unused slots.

        Routes to prefill pool (full-overwrite) when num_tokens exceeds
        offload_threshold, otherwise uses per-expert paging (decode path).

        Args:
            layer: AscendFusedMoE instance.
            topk_ids: [num_tokens, top_k] routed expert indices.
            log2phy: [global_num_experts] CPU tensor, modified in-place.
            topk_weights: Optional routing weights for cache policy.
            hidden_states: Optional [num_tokens, hidden_dim] tensor used
                           for next-layer expert prefetch prediction.

        Returns: number of CPU→NPU copies performed (decode path),
                 0 for prefill path (full-overwrite via pool).
        """
        try:
            layer_idx = self.moe_layers.index(layer)
        except ValueError:
            return 0
        self._finish_pending_predict(layer_idx)
        # Wait for prefetch NPU copies to complete before using the weights.
        # Use stream wait (graphable) instead of host synchronize.
        with self._prefetch_state_lock:
            npu_event = self._prefetch_layer_npu_event.pop(layer_idx, None)
        if npu_event is not None:
            wait_stream = torch_npu.npu.current_stream()
            # Bracket the join with device events so the stall is measurable
            # under graph replay, where no Python runs. Both records are graph
            # nodes re-executed every replay; _read_pf_wait consumes them from
            # the reactive callback. Nothing is recorded when the key is off.
            if self._pf_wait_timing:
                self._pf_wait_begin[layer_idx].record(wait_stream)
            wait_stream.wait_event(npu_event)
            if self._pf_wait_timing:
                self._pf_wait_end[layer_idx].record(wait_stream)
                self._pf_wait_armed[layer_idx] = True
        elif (
            self._pf_wait_timing
            and layer_idx < len(self._pf_wait_armed)
            # only a DECODE-regime call may clear the flag
            and topk_ids.size(0) <= self.offload_threshold
        ):
            # No prefetch for this layer this step: no wait node exists, so
            # there is nothing to time and the layer contributes no sample.
            self._pf_wait_armed[layer_idx] = False

        # Multi-card offload sets routed layers' log2phy=None (standard-EP
        # dispatch) and uses update_weights_multi_card instead. Shared experts
        # (per-card replicated, not dispatched) may still reach here with
        # log2phy=None — bail out to avoid copy_(None). TODO: give shared
        # experts a proper single-card log2phy so they still page in.
        if log2phy is None:
            return 0
        num_tokens = topk_ids.size(0)
        if num_tokens > self.offload_threshold:
            # Prefill: layerwise reuse + (delta-aware) expert paging.
            # Graph-capture dummy runs exceed offload_threshold once
            # cudagraph sizes grow past it (max_num_seqs > threshold);
            # the paging path issues blocking D2H/H2D which is illegal
            # on a capturing stream — bail like the pool-not-ready case.
            if (
                self._prefill_initialized
                and not self._skip_prefill
                and not torch.npu.is_current_stream_capturing()
            ):
                # reuse the layer_idx resolved above
                if self._prefill_pipe_active():
                    # Pipelined: consume the prefetch or fall back, then
                    # kick the next layer's load so it overlaps this layer's
                    # GMM (compute hidden inside the next load window).
                    self._prefill_pipe_update(layer_idx)
                else:
                    self._prefill_load_layer(layer_idx, log2phy)
                return 0
            else:
                # Profile run or pool not ready — bail out gracefully
                return 0

        prune_debug = None
        if self.offload_config.experts_pruning_enabled and topk_weights is not None:
            logger.info_once(
                "[EXPERT-PRUNE] entered NPU pruning path: topk=%d thresholds=%s",
                self.topk,
                tuple(self.offload_config.experts_pruning_threshold),
            )
            pruned_weights, pruned_ids, prune_debug = maybe_prune_topk_experts(
                topk_weights,
                topk_ids,
                log2phy=log2phy,
            )
            # 必须原地写回，因为w4a8.py仍然持有原Tensor。
            topk_weights.copy_(pruned_weights)
            topk_ids.copy_(pruned_ids)
        prune_debug_h = None
        if prune_debug is not None:
            prune_debug_npu = prune_debug.permute(1, 0, 2).contiguous()
            prune_debug_h = self.prune_debug_h[:num_tokens]
            prune_debug_h.copy_(
                prune_debug_npu,
                non_blocking=_EXTRA_CTX.capturing,
            )
        topk_ids_h = self.topk_ids_h[:num_tokens]
        do_substitution = (
            self.offload_config.expert_substitution_enabled
            and not is_hash_routed
            and router_logits is not None
            and router_logits.shape[-1] == self.num_total_experts
        )
        if (
            self.offload_config.expert_substitution_enabled
            and not is_hash_routed
            and router_logits is not None
            and router_logits.shape[-1] != self.num_total_experts
        ):
            logger.warning_once(
                "[SUBST] router_logits width %d != num_total_experts %d; "
                "expert substitution is disabled for this layer",
                router_logits.shape[-1],
                self.num_total_experts,
            )

        topk_weights_h = None
        if topk_weights is not None and self.cache_policy is not None and self.offload_config.cache_router_weight != 0:
            topk_weights_h = self.topk_weights_h[:num_tokens]
            topk_weights_h.copy_(topk_weights.to(dtype=torch.float32), non_blocking=_EXTRA_CTX.capturing)
        # substitution now runs on the NPU
        # Replaces the router_logits_h / e_score_correction_bias_h staging (an
        # [n, 256] fp32 D2H per layer per step) and the whole
        # plan_expert_substitutions Python block
        topk_ids_gt_h = None
        if do_substitution:
            if self.topk_ids_gt_h is not None:
                # Ground truth G for hit_pre / pred_acc / subst (§3.6), staged
                # BEFORE the mutation below. Deliberately NOT gated on
                # stats.collecting the way the old host clone was: this line is
                # captured, so a branch on a flag that flips at arming time
                # would be frozen to whatever it was at capture. 72 bytes.
                topk_ids_gt_h = self.topk_ids_gt_h[:num_tokens]
                topk_ids_gt_h.copy_(topk_ids[:, : self.topk], non_blocking=_EXTRA_CTX.capturing)
            substituted_ids = substitute_experts_device(
                router_logits,
                topk_ids[:, : self.topk],
                log2phy,
                expert_substitution_threshold=(self.offload_config.expert_substitution_threshold),
                scoring_func=scoring_func,
                e_score_correction_bias=e_score_correction_bias,
            )
            # In-place so every downstream consumer (log2phy gather, dispatch,
            # GMM) sees the substituted ids. The previous code mutated this
            # same tensor the same way, just after the callback instead of
            # before. Same stream, so the gt D2H above reads pre-mutation.
            topk_ids[:, : self.topk].copy_(substituted_ids)
        log2phy_h = self.log2phy_h
        log2phy_np = self.log2phy_np
        topk_ids_h.copy_(topk_ids, non_blocking=_EXTRA_CTX.capturing)
        log2phy_h.copy_(log2phy, non_blocking=_EXTRA_CTX.capturing)

        current_compute_stream = torch_npu.npu.current_stream()
        subscribed_compute_streams = get_subscribed_compute_streams()
        if current_compute_stream not in subscribed_compute_streams:
            torch_npu.npu._subscribe_report(current_compute_stream)
            subscribed_compute_streams.add(current_compute_stream)
        self._is_prefetch = False
        # router_logits_h / scoring_func / correction_bias_h
        # are gone (the callback no longer substitutes); topk_ids_gt_h carries
        # the pre-substitution ids the statistics need. The 6-tuple prefetch
        # form built by _build_prefetch_call is unchanged.
        args = (
            topk_ids_h,
            log2phy_np,
            layer,
            layer_idx,
            topk_weights_h,
            self._is_prefetch,
            do_substitution,
            topk_ids_gt_h,
            prune_debug_h,
        )
        mailbox = getattr(self, "_exclusive_prefetch_mailbox", None)
        if mailbox is not None:
            # The captured device counter advances on EVERY replay, shared by
            # all graph sizes. The ordered reactive callback owns this CPU view.
            epoch_h = mailbox.stage_demand(layer_idx, capturing=bool(_EXTRA_CTX.capturing))
            args += (epoch_h,)
        # launch the guarded wrapper — see _note_cb_failure.
        if _EXTRA_CTX.capturing:
            torch_npu.npu._launch_host_func(
                current_compute_stream,
                (self._update_exclusive_weights_callback if getattr(self, "_exclusive_pool", None) is not None
                 else self._update_weights_guarded),
                args,
            )
        elif getattr(self, "_exclusive_pool", None) is not None:
            self._update_weights(args)
        else:
            self._update_weights_guarded(args)

        # The substituted ids were written into topk_ids on the device above,
        # so this H2D write-back has nothing left to publish.
        log2phy.copy_(log2phy_h, non_blocking=_EXTRA_CTX.capturing)

        # dispatch a layer-shifted predictor's prediction for the NEXT
        # layer here, behind an event recorded after this layer's on-demand
        # load. No-op for fate and mode2_har.
        self._finish_next_layer_predict(layer_idx, current_compute_stream)

    def _mc_handle_prefill_regime(self, layer_idx) -> bool:
        """Multi-card PREFILL (non-MC2 comm): load this rank's EP shard into the
        prefill pool. Returns True when handled so the caller returns early.

        We load even during profile_run: the decode buffer is too small for the
        EP shard, so multi-card prefill MUST use the pool, and real weights
        avoid GMM errors on garbage scales (single-card can skip during profile
        because its AllGather reuses decode weights; multi-card All2All cannot).
        """
        from vllm_ascend.ascend_forward_context import MoECommType

        if _EXTRA_CTX.moe_comm_type == MoECommType.MC2:
            return False
        if self._prefill_initialized:
            self._prefill_load_layer_shard(layer_idx)
            if self._debug and logger.isEnabledFor(logging.DEBUG):
                base = self.ep_rank * self.mc_shard_size
                logger.debug(
                    "[MC_OBS] rank=%s L=%s PREFILL: loaded EP shard "
                    "experts[%d..%d] (%d experts) into pool on rank%d "
                    "(static shard, reloaded each prefill forward)",
                    self.ep_rank,
                    layer_idx,
                    base,
                    base + self.mc_shard_size - 1,
                    self.mc_shard_size,
                    self.ep_rank,
                )
        return True

    def _log_mc_debug_event(self, event: str, context=None, **details) -> None:
        """Emit one parseable CPU-only multi-card diagnostic record."""
        if not self._debug:
            return
        context = context or {}
        details_text = " ".join(f"{key}={value}" for key, value in details.items())
        logger.info(
            "[MC_DEBUG] event=%s rank=%s layer=%s layer_call=%s "
            "callback_seq=%s source=%s prefetch=%s pid=%s thread=%s "
            "ts_ns=%s %s",
            event,
            self.ep_rank,
            context.get("layer_idx", "-"),
            context.get("layer_call", "-"),
            context.get("callback_seq", "-"),
            context.get("source", "-"),
            context.get("is_prefetch", False),
            os.getpid(),
            threading.get_ident(),
            time.time_ns(),
            details_text,
        )

    def _log_mc_debug_schedule(self, layer_idx: int, is_prefetch: bool) -> None:
        if not self._debug:
            return
        with self._mc_debug_lock:
            self._mc_debug_schedule_seq += 1
            schedule_seq = self._mc_debug_schedule_seq
        self._log_mc_debug_event(
            "CB_SCHEDULE",
            {
                "layer_idx": layer_idx,
                "source": "graph_callback",
                "is_prefetch": is_prefetch,
            },
            schedule_seq=schedule_seq,
        )

    def _begin_mc_debug_callback(self, layer_idx: int, is_prefetch: bool, from_graph_callback: bool):
        if not self._debug:
            return None
        with self._mc_debug_lock:
            self._mc_debug_callback_seq += 1
            callback_seq = self._mc_debug_callback_seq
            layer_key = (layer_idx, is_prefetch)
            layer_call = self._mc_debug_layer_calls.get(layer_key, 0) + 1
            self._mc_debug_layer_calls[layer_key] = layer_call
            self._mc_debug_active_callbacks += 1
            active_callbacks = self._mc_debug_active_callbacks
        context = {
            "layer_idx": layer_idx,
            "layer_call": layer_call,
            "callback_seq": callback_seq,
            "source": ("graph_callback" if from_graph_callback else "eager_inline"),
            "is_prefetch": is_prefetch,
            "start_ns": time.perf_counter_ns(),
        }
        self._log_mc_debug_event("CB_ENTER", context, active_callbacks=active_callbacks)
        return context

    def _end_mc_debug_callback(self, context, status: str) -> None:
        if context is None:
            return
        with self._mc_debug_lock:
            self._mc_debug_active_callbacks = max(0, self._mc_debug_active_callbacks - 1)
            active_callbacks = self._mc_debug_active_callbacks
        elapsed_us = (time.perf_counter_ns() - context["start_ns"]) // 1000
        self._log_mc_debug_event(
            "CB_EXIT",
            context,
            status=status,
            active_callbacks=active_callbacks,
            elapsed_us=elapsed_us,
        )

    def _gather_cpu_with_mc_debug(self, local_values, cpu_group, kind: str, context):
        """Wrap one Gloo all-reduce with enter/exit sequence diagnostics."""
        from vllm_ascend.expert_offload.multi_card_planner import gather_global_counts_cpu

        if context is None:
            return gather_global_counts_cpu(local_values, cpu_group)
        with self._mc_debug_lock:
            self._mc_debug_collective_seq += 1
            collective_seq = self._mc_debug_collective_seq
        start_ns = time.perf_counter_ns()
        group_name = getattr(cpu_group, "group_name", "none")
        group_id = hex(id(cpu_group)) if cpu_group is not None else "none"
        self._log_mc_debug_event(
            "GLOO_ENTER",
            context,
            kind=kind,
            collective_seq=collective_seq,
            group_name=group_name,
            local_group_id=group_id,
            dtype=local_values.dtype,
            numel=local_values.numel(),
        )
        try:
            global_values = gather_global_counts_cpu(local_values, cpu_group)
        except BaseException as exc:
            self._log_mc_debug_event(
                "GLOO_ERROR",
                context,
                kind=kind,
                collective_seq=collective_seq,
                error_type=type(exc).__name__,
            )
            raise
        elapsed_us = (time.perf_counter_ns() - start_ns) // 1000
        self._log_mc_debug_event(
            "GLOO_EXIT",
            context,
            kind=kind,
            collective_seq=collective_seq,
            elapsed_us=elapsed_us,
        )
        return global_values

    def update_weights_multi_card(
        self,
        layer,
        topk_ids,
        log2phy,
        topk_weights=None,
        hidden_states=None,
        mc2_mask=None,
        router_logits=None,
        renormalize=False,
        scoring_func="softmax",
        e_score_correction_bias=None,
        routed_scaling_factor=1.0,
        is_hash_routed=False,
    ):
        """Multi-card EP offload: planner decides global placement; this rank
        H2D-loads only its assigned experts and writes the placement into
        ``log2phy`` (which the MC2 dispatcher then consumes).

        MVP: full H2D of this rank's assigned experts every layer. No
        skip-if-resident, no LRC victim selection, no hot pool yet (those are
        later stages). Determinism comes from the planner (decision 8): every
        rank feeds the same all-reduced counts and gets the same placement.
        """
        try:
            layer_idx = self.moe_layers.index(layer)
        except ValueError:
            return
        self._finish_pending_predict(layer_idx)
        # Wait for this layer's prefetch (if any) to finish H2D before reading
        # the device slots — mirror the single-card update_weights stream-join
        # (graphable: stream wait_event, not host sync). Without it the reactive
        # GMM could read a slot before the prefetch's load_stream H2D lands.
        with self._prefetch_state_lock:
            npu_event = self._prefetch_layer_npu_event.pop(layer_idx, None)
        if npu_event is not None:
            wait_stream = torch_npu.npu.current_stream()
            if self._pf_wait_timing:
                self._pf_wait_begin[layer_idx].record(wait_stream)
            wait_stream.wait_event(npu_event)
            if self._pf_wait_timing:
                self._pf_wait_end[layer_idx].record(wait_stream)
                self._pf_wait_armed[layer_idx] = True
        elif (
            self._pf_wait_timing
            and layer_idx < len(self._pf_wait_armed)
            # decode-regime calls only
            and topk_ids.size(0) <= self.offload_threshold
        ):
            self._pf_wait_armed[layer_idx] = False

        num_tokens = topk_ids.size(0)

        # NOTE: the decode profile dummy must use the real dynamic placement
        # (NOT a spread shortcut) — spread maps dummy topk all to rank0 and
        # deadlocks MC2. Debug observability + the overflow-spread fallback now
        # live in _update_weights_multi_card (graph-safe: they read the pinned
        # CPU topk_ids_h, not the live NPU tensor).

        # PREFILL regime: the MC2 dispatch kernel caps at 512 tokens, so prefill
        # uses AllGather + a per-rank EP shard loaded into the prefill pool
        # (selected by select_moe_comm_method -> ALLGATHER for multi-card large
        # batches). Drive off the comm TYPE (MC2=decode, else prefill) — the
        # single source of truth — so this stays in lockstep with apply().
        if self._mc_handle_prefill_regime(layer_idx):
            return
        # ---- DECODE (MC2) branch: graph-aware (mirror single-card) ----
        # Dynamic placement varies per step (router-driven) and is incompatible
        # with cudagraph's fixed op sequence. Mirror single-card update_weights:
        # D2H router outputs into pinned CPU buffers, run planning+H2D as a host
        # callback (_launch_host_func, re-executed every replay with the current
        # topk) or inline (eager), H2D log2phy back. The host callback's
        # load_stream.synchronize() gates the compute stream until H2D is done.
        # The cross-rank expert-count all_reduce uses gloo cpu_group
        # (get_ep_group().cpu_group), while HCCL all_reduce cannot be a captured
        # graph op and the planner needs the counts on host. Every EP rank must
        # still enter the Gloo collectives in exactly the same order; MC_DEBUG
        # traces that ordering across graph host callbacks.
        per_rank_slots = self.offload_config.num_device_experts_for_rank(layer_idx, self.ep_size)
        topk_ids_h = self.topk_ids_h[:num_tokens]
        log2phy_h = self.log2phy_h
        topk_ids_h.copy_(topk_ids, non_blocking=_EXTRA_CTX.capturing)
        log2phy_h.copy_(log2phy, non_blocking=_EXTRA_CTX.capturing)
        do_substitution = (
            self.offload_config.expert_substitution_enabled
            and not is_hash_routed
            and router_logits is not None
            and router_logits.shape[-1] == self.num_total_experts
        )
        if (
            self.offload_config.expert_substitution_enabled
            and not is_hash_routed
            and router_logits is not None
            and router_logits.shape[-1] != self.num_total_experts
        ):
            logger.warning_once(
                "[SUBST-MC] router_logits width %d != num_total_experts %d; "
                "expert substitution is disabled for this layer",
                router_logits.shape[-1],
                self.num_total_experts,
            )
        router_logits_h = None
        correction_bias_h = None
        if do_substitution:
            router_logits_h = self.router_logits_h[:num_tokens]
            router_logits_h.copy_(router_logits.to(dtype=torch.float32), non_blocking=_EXTRA_CTX.capturing)
            if e_score_correction_bias is not None:
                correction_bias_h = self.e_score_correction_bias_h
                correction_bias_h.copy_(
                    e_score_correction_bias.to(dtype=torch.float32), non_blocking=_EXTRA_CTX.capturing
                )
        # Mirror the per-rank active-token mask to pinned CPU on the same
        # stream as topk_ids_h, so the host callback (graph replay) reads it
        # after the copy lands — same ordering contract as topk_ids_h. None
        # means all-active (e.g. non-uniform global_bs path): no filtering,
        # fully backward compatible.
        if mc2_mask is not None:
            mc2_mask_h = self.mc2_mask_h[:num_tokens]
            # Cast bool->int32 on the NPU first: a direct bool D2H on the
            # captured stream forces a sync ("stream is captured", rtMemcpy
            # 107027) because Ascend has no async bool memcpy path. int32 D2H
            # is the same async path topk_ids_h.copy_ already uses, so it
            # records cleanly into the graph.
            mc2_mask_h.copy_(mc2_mask.to(torch.int32), non_blocking=_EXTRA_CTX.capturing)
        else:
            mc2_mask_h = None
        current_compute_stream = torch_npu.npu.current_stream()
        subscribed = get_subscribed_compute_streams()
        if current_compute_stream not in subscribed:
            torch_npu.npu._subscribe_report(current_compute_stream)
            subscribed.add(current_compute_stream)
        topk_weights_h = None
        if topk_weights is not None and self.cache_policy is not None and self.offload_config.cache_router_weight != 0:
            topk_weights_h = self.topk_weights_h[:num_tokens]
            topk_weights_h.copy_(topk_weights.to(dtype=torch.float32), non_blocking=_EXTRA_CTX.capturing)
        from_graph_callback = _EXTRA_CTX.capturing
        args = (
            topk_ids_h,
            log2phy_h,
            layer,
            layer_idx,
            per_rank_slots,
            False,
            mc2_mask_h,
            do_substitution,
            router_logits_h,
            scoring_func,
            correction_bias_h,
            topk_weights_h,
        )
        if self._debug:
            args += (from_graph_callback,)

        # dispatch through the guarded wrapper rather than calling the tracer directly
        if from_graph_callback:
            self._log_mc_debug_schedule(layer_idx, is_prefetch=False)
            torch_npu.npu._launch_host_func(current_compute_stream, self._update_weights_multi_card_guarded, args)
        else:
            self._update_weights_multi_card_guarded(args)
        if do_substitution:
            topk_ids[:, : self.topk].copy_(topk_ids_h[:, : self.topk], non_blocking=True)
        # Copy the (host-func-mutated) log2phy_h back to the NPU tensor so the
        # MC2 dispatcher reads the fresh placement.
        log2phy.copy_(log2phy_h, non_blocking=_EXTRA_CTX.capturing)

        # same layer-shifted dispatch as single-card update_weights.
        self._finish_next_layer_predict(layer_idx, current_compute_stream)

    def _expert_src_storage(self, layer_idx, eid, which="w13"):
        """Return expert eid's bytes as UntypedStorage for H2D **read**.

        shard-per-rank: eid is GLOBAL; remap to this rank's local shard slot.
        Otherwise: the expert tensor's own (already pinned) storage, global eid.
        """
        if getattr(self, "_exclusive_pool", None) is not None:
            return self._exclusive_pool.source(layer_idx, eid)[which].untyped_storage()
        if self.native_mxfp4_enabled:
            raise RuntimeError("Native MXFP4 sources must use the shared owner and native upload tasks")
        cpu_buf = getattr(self, f"{which}_weights_cpu")[layer_idx]
        if self.offload_config.shard_per_rank:
            local_eid = self._shard_local(eid)
            if local_eid is not None:
                tensor = cpu_buf[local_eid]
            else:
                return self._shared_h2d_source(layer_idx, eid, which)
        else:
            tensor = cpu_buf[eid]
        return self._cached_expert_h2d_view(("source", layer_idx, eid, which), tensor, "storage")

    def _expert_dst_storage(self, layer_idx, eid, which="w13"):
        """Return expert eid's storage for fill **write**.

        shard-per-rank: eid is GLOBAL; remap to this rank's local shard slot.
        Otherwise: the expert tensor's own storage, global eid.
        """
        if self.native_mxfp4_enabled:
            raise RuntimeError("Native MXFP4 sources must use the shared owner and native upload tasks")
        cpu_buf = getattr(self, f"{which}_weights_cpu")[layer_idx]
        if self.offload_config.shard_per_rank:
            return cpu_buf[eid - self._shard_base].untyped_storage()
        return cpu_buf[eid].untyped_storage()

    def _shared_h2d_source(self, layer_idx, eid, name):
        pointer = self._shared_h2d_sources.get((layer_idx, eid, name))
        if pointer is None:
            raise RuntimeError(f"Missing MemFabric SHARED source pointer: layer={layer_idx}, expert={eid}, name={name}")
        return HostPointerSource(pointer)

    def _shared_h2d_layer_ready(self, layer_idx: int) -> bool:
        if not getattr(self, "_shared_h2d_sources_ready", False):
            return False
        shared_sources = getattr(self, "_shared_h2d_sources", {})
        return all(
            (layer_idx, eid, name) in shared_sources for eid in range(self.num_total_experts) for name in ("w13", "w2")
        )

    def _publish_shared_h2d_sources(self) -> None:
        """All-gather peer shard pointers once after format conversion."""
        transport = self._get_h2d_transport()
        if not getattr(transport, "supports_remote_sources", False):
            return

        local_sources = {}
        for layer_idx in range(len(self.w13_weights_cpu)):
            for local_eid, tensor in enumerate(self.w13_weights_cpu[layer_idx]):
                eid = self._shard_base + local_eid
                local_sources[(layer_idx, eid, "w13")] = tensor.data_ptr()
                local_sources[(layer_idx, eid, "w2")] = self.w2_weights_cpu[layer_idx][local_eid].data_ptr()
        for buffer_dict in (self.scale_cpu_buffers, self.offset_cpu_buffers, self.scale_bias_cpu_buffers):
            for name, layer_buffers in buffer_dict.items():
                for layer_idx, expert_buffers in enumerate(layer_buffers):
                    for local_eid, tensor in enumerate(expert_buffers):
                        eid = self._shard_base + local_eid
                        local_sources[(layer_idx, eid, name)] = tensor.data_ptr()

        from torch import distributed as dist
        from vllm.distributed.parallel_state import get_ep_group

        gathered_sources = [None] * self.ep_size
        dist.all_gather_object(gathered_sources, local_sources, group=get_ep_group().cpu_group)
        shared_sources = {}
        for rank_sources in gathered_sources:
            overlap = shared_sources.keys() & rank_sources.keys()
            if overlap:
                raise RuntimeError(f"Duplicate MemFabric SHARED expert sources: {list(overlap)[:4]}")
            shared_sources.update(rank_sources)
        self._shared_h2d_sources = shared_sources
        self._shared_h2d_sources_ready = True
        if not all(self._shared_h2d_layer_ready(layer_idx) for layer_idx in range(len(self.w13_weights_cpu))):
            raise RuntimeError("Incomplete MemFabric SHARED source table")
        logger.info(
            "[EXPERT-OFFLOAD-H2D] published %d SHARED source pointers across %d EP ranks",
            len(shared_sources),
            self.ep_size,
        )

    def _build_quant_attr_h2d_tasks(self, layer, layer_idx, eid, slot, host_bundle=None) -> list[H2DCopyTask]:
        """Build scale/offset/scale_bias H2D tasks for one expert slot."""
        tasks = []
        for buffer_dict in (self.scale_cpu_buffers, self.offset_cpu_buffers, self.scale_bias_cpu_buffers):
            for attr_name, buffers in buffer_dict.items():
                local_eid = self._shard_local(eid)
                dev_tensor = getattr(layer, attr_name, None)
                if dev_tensor is None or layer_idx >= len(buffers):
                    continue
                dst = self._cached_expert_h2d_view(
                    ("destination", layer_idx, slot, attr_name), dev_tensor, "index", slot
                )
                if local_eid is not None and local_eid < len(buffers[layer_idx]):
                    src_tensor = host_bundle[attr_name] if host_bundle is not None else buffers[layer_idx][local_eid]
                    source = self._cached_expert_h2d_view(
                        ("source", layer_idx, eid, attr_name), src_tensor, "reshape", tuple(dst.shape)
                    )
                    nbytes = src_tensor.numel() * src_tensor.element_size()
                elif getattr(self._get_h2d_transport(), "supports_remote_sources", False):
                    source = self._shared_h2d_source(layer_idx, eid, attr_name)
                    nbytes = dst.numel() * dst.element_size()
                else:
                    continue
                if host_bundle is not None and getattr(
                    self.offload_config, "exclusive_quant_layout_prepack_enabled", False
                ):
                    source, dst = quant_copy_views(source, dst)
                tasks.append(
                    self._cached_expert_h2d_task(
                        (layer_idx, slot, attr_name),
                        source=source,
                        destination=dst,
                        nbytes=nbytes,
                        name=f"{attr_name}[L{layer_idx},E{eid}->S{slot}]",
                    )
                )
        return tasks

    def _copy_quant_attrs_into_slot(self, layer, layer_idx, eid, slot):
        """Copy one expert's quant attributes through the H2D transport."""
        self._get_h2d_transport().copy_batch(self._build_quant_attr_h2d_tasks(layer, layer_idx, eid, slot))

    def _apply_multi_card_substitution(
        self,
        layer_idx,
        topk_ids_h,
        router_logits_h,
        log2phy_h,
        mc2_mask_h,
        scoring_func,
        correction_bias_h,
        cpu_group=None,
    ):
        """Atomically substitute source experts across all active EP rows."""
        if mc2_mask_h is None:
            active_rows = torch.arange(topk_ids_h.shape[0])
        else:
            active_rows = mc2_mask_h.bool().nonzero(as_tuple=True)[0]

        original_ids = topk_ids_h.index_select(0, active_rows)[:, : self.topk]
        active_logits = router_logits_h.index_select(0, active_rows)
        plan = plan_expert_substitutions(
            active_logits,
            original_ids,
            log2phy_h,
            expert_substitution_threshold=(self.offload_config.expert_substitution_threshold),
            scoring_func=scoring_func,
            e_score_correction_bias=correction_bias_h,
        )
        from vllm_ascend.expert_offload.multi_card_planner import (
            gather_global_substitution_state_cpu,
        )

        global_referenced, global_blocked = gather_global_substitution_state_cpu(
            plan.referenced, plan.blocked, cpu_group
        )
        allowed = global_referenced & ~global_blocked
        substituted_ids = commit_expert_substitutions(
            plan,
            allowed,
            original_ids,
        )
        if self._debug:
            self._log_expert_substitution(layer_idx, original_ids, substituted_ids)
        updated_ids = topk_ids_h.index_select(0, active_rows)
        updated_ids[:, : self.topk].copy_(substituted_ids)
        topk_ids_h.index_copy_(0, active_rows, updated_ids)

    def _update_weights_multi_card(self, args):
        """Trace and run one multi-card decode callback or eager update."""
        if not self._debug:
            return self._update_weights_multi_card_impl(args)
        layer_idx = args[3]
        is_prefetch = bool(args[5])
        from_graph_callback = (len(args) == 8 and bool(args[7])) or (len(args) == 13 and bool(args[12]))
        context = self._begin_mc_debug_callback(layer_idx, is_prefetch, from_graph_callback)
        status = "ok"
        try:
            return self._update_weights_multi_card_impl(args, context)
        except BaseException as exc:
            status = f"error:{type(exc).__name__}"
            self._log_mc_debug_event("CB_ERROR", context, error_type=type(exc).__name__)
            raise
        finally:
            self._end_mc_debug_callback(context, status)

    def _update_weights_multi_card_impl(self, args, debug_context=None):
        """Host callback (graph replay) / inline (eager) for multi-card DECODE
        placement + H2D. Reads the pinned CPU topk_ids_h, does CPU bincount +
        gloo all_reduce (cpu_group) for global expert counts, plans the
        load-balanced placement, H2D-loads misses on load_stream (synced to gate
        the compute stream), and writes placement.log2phy into the pinned
        log2phy_h (the wrapper H2D-copies it back to the NPU tensor).
        """
        if len(args) in (7, 8):
            (topk_ids_h, log2phy_h, layer, layer_idx, per_rank_slots, is_prefetch, mc2_mask_h) = args[:7]
            do_substitution = False
            topk_weights_h = None
        else:
            (
                topk_ids_h,
                log2phy_h,
                layer,
                layer_idx,
                per_rank_slots,
                is_prefetch,
                mc2_mask_h,
                do_substitution,
                router_logits_h,
                scoring_func,
                correction_bias_h,
                topk_weights_h,
            ) = args[:12]
        decode_start = time.perf_counter() if self._debug else None
        from vllm.distributed.parallel_state import get_ep_group

        from vllm_ascend.expert_offload.multi_card_planner import plan_placement

        cpu_group = get_ep_group().cpu_group if self.ep_size > 1 else None

        # Substitute against the previous FULL global placement before global
        # counting. Each rank changes only its active local rows; the following
        # all-reduce makes the substituted route counts globally consistent.
        if do_substitution:
            self._apply_multi_card_substitution(
                layer_idx,
                topk_ids_h,
                router_logits_h,
                log2phy_h,
                mc2_mask_h,
                scoring_func,
                correction_bias_h,
                cpu_group,
            )

        # Drop pad-token rows (mc2_mask==0) BEFORE any counting / placing / LRU.
        # Under single-batch TP the ranks past the real-token count hold PAD
        # tokens (zero hidden) whose topk is garbage; counting them inflates
        # global_counts (-> wrong placement + wasted H2D), corrupts the LRU
        # freq, and distorts hit/miss stats. An all-pad rank contributes an
        # empty [0, topk] view -> zero local counts; the all_reduce still
        # carries the real ranks' counts, and the global placement still
        # assigns that rank the real experts MC2 dispatches to it. mc2_mask_h
        # None -> all-active (backward compatible).
        if mc2_mask_h is not None:
            active_mask = mc2_mask_h.bool()
            topk_for_count = topk_ids_h[active_mask]
            weights_for_count = topk_weights_h[active_mask] if topk_weights_h is not None else None
        else:
            topk_for_count = topk_ids_h
            weights_for_count = topk_weights_h

        if self._debug:
            self._log_mc_router_observation(layer_idx, topk_for_count)

        counts_start = time.perf_counter() if self._debug else None
        global_counts, cache_on, hotness, prev_log2phy = self._gather_global_counts_and_hotness(
            layer_idx, topk_for_count, cpu_group, weights_for_count, debug_context
        )
        counts_ms = (time.perf_counter() - counts_start) * 1000.0 if counts_start is not None else 0.0

        # MemFabric SHARED exposes peer shard pointers, so published layers may
        # use global load-balanced placement. Unpublished late layers (MTP)
        # retain owner-shard placement until their pointers are available.
        force_shard = (
            getattr(self, "_shard_size", None)
            if (self.offload_config.shard_per_rank and not self._shared_h2d_layer_ready(layer_idx))
            else None
        )
        placement_start = time.perf_counter() if self._debug else None
        placement = plan_placement(
            global_counts, self.ep_size, per_rank_slots, prev_log2phy, hotness, force_shard=force_shard
        )
        placement_ms = (time.perf_counter() - placement_start) * 1000.0 if placement_start is not None else 0.0
        if cache_on:
            self._mc_prev_log2phy[layer_idx] = placement.log2phy.clone()
        if self._debug:
            self._log_mc_decode_plan(layer_idx, global_counts, placement, per_rank_slots, counts_ms, placement_ms)

        # Communication selection should conservatively keep an overflowing
        # batch out of MC2.  Reaching this point means the admission invariant
        # was violated (or configuration changed after selection).  It is too
        # late to switch collectives safely: every rank has already entered the
        # MC2 execution path.  Fail explicitly instead of mapping experts to
        # unrelated weights via a spread log2phy and silently corrupting output.
        if placement.unassigned:
            layer_capacity = per_rank_slots * self.ep_size
            cpu_mode = "sharded" if self.offload_config.shard_per_rank else "replicated"
            sample = [int(eid) for eid in placement.unassigned[: self._DEBUG_EXPERT_SAMPLE_LIMIT]]
            raise RuntimeError(
                "multi-card expert-offload MC2 placement overflow: "
                f"rank={self.ep_rank} layer={layer_idx} cpu_mode={cpu_mode} "
                f"global_active={int((global_counts > 0).sum())} "
                f"global_capacity={layer_capacity} "
                f"per_rank_slots={per_rank_slots} "
                f"unassigned_count={len(placement.unassigned)} "
                f"unassigned_sample={sample}. The batch should have been "
                "routed to ALLTOALL by conservative MC2 admission."
            )

        my_experts = placement.per_rank_experts[self.ep_rank]
        # active_set = this step's token topk (the NEEDED experts). Only these
        # count in the hit/miss metric — retained-but-unneeded experts stay
        # cached but aren't counted as hits — matching single-card's
        # needed-based rate so multi vs single hit rates are comparable now
        # that placement retains a persistent hot set across steps.
        active_set = set(global_counts.nonzero(as_tuple=True)[0].tolist()) if global_counts is not None else None
        resident_map, hits, misses = self._compute_resident_hits(layer_idx, my_experts, cache_on, active_set)
        h2d_start = time.perf_counter() if self._debug and misses else None
        if misses:
            self._h2d_load_mc_misses(layer, layer_idx, misses, resident_map, debug_context)
        h2d_ms = (time.perf_counter() - h2d_start) * 1000.0 if h2d_start is not None else 0.0
        # Write the FULL global placement into the pinned log2phy_h; the wrapper
        # H2D-copies it back to the NPU log2phy. Must be the FULL placement (not
        # just this rank) so MC2 routes tokens cross-rank correctly — writing only
        # my_experts would leave remote experts at -1 -> clamp 0 -> zero cross-
        # rank traffic -> MC2 uniform-mode dispatch deadlocks.
        log2phy_h.copy_(placement.log2phy)
        if self._debug:
            total_ms = (time.perf_counter() - decode_start) * 1000.0
            self._log_mc_decode_cache(
                layer_idx,
                my_experts,
                hits,
                misses,
                resident_map,
                placement.log2phy,
                per_rank_slots,
                is_prefetch,
                h2d_ms,
                total_ms,
            )

    def _log_mc_router_observation(self, layer_idx, topk_ids_h):
        if not self._debug or not logger.isEnabledFor(logging.DEBUG):
            return
        num_tokens = topk_ids_h.size(0)
        topk = topk_ids_h.size(1) if topk_ids_h.dim() > 1 else 1
        counts = Counter(int(e) for e in topk_ids_h.reshape(-1).tolist())
        hottest = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:8]
        logger.debug(
            "[MC_OBS] rank=%s L=%s router: tokens=%s topk=%s uniq_experts=%d/%d top8(expert:count)=%s",
            self.ep_rank,
            layer_idx,
            num_tokens,
            topk,
            len(counts),
            self.num_total_experts,
            hottest,
        )

    def _log_mc_decode_plan(self, layer_idx, global_counts, placement, per_rank_slots, counts_ms, placement_ms):
        """Log one compact copy of the deterministic global placement plan."""
        if not self._debug or self.ep_rank != 0:
            return
        active_ids = global_counts.nonzero(as_tuple=True)[0].tolist()
        active_per_rank = [0 for _ in range(self.ep_size)]
        for eid in active_ids:
            physical_id = int(placement.log2phy[int(eid)])
            if physical_id >= 0:
                rank = physical_id // per_rank_slots
                if 0 <= rank < self.ep_size:
                    active_per_rank[rank] += 1
        assigned_per_rank = [sum(int(eid) >= 0 for eid in experts) for experts in placement.per_rank_experts]
        capacity_ok = not placement.unassigned and all(count <= per_rank_slots for count in assigned_per_rank)
        cpu_mode = "sharded" if self.offload_config.shard_per_rank else "replicated"
        unassigned = [int(eid) for eid in placement.unassigned]
        logger.info(
            "[MC_OBS] rank=%s L=%s DECODE plan: cpu_mode=%s "
            "global_routes=%d global_active=%d global_capacity=%d "
            "active_per_rank=%s assigned_per_rank=%s capacity_ok=%s "
            "global_counts_checksum=%d log2phy_checksum=%d "
            "unassigned_count=%d unassigned_sample=%s per_rank_load=%s "
            "timing_ms{counts_lrc=%.3f,placement=%.3f}",
            self.ep_rank,
            layer_idx,
            cpu_mode,
            int(global_counts.sum()),
            len(active_ids),
            per_rank_slots * self.ep_size,
            active_per_rank,
            assigned_per_rank,
            capacity_ok,
            _stable_int_checksum(global_counts),
            _stable_int_checksum(placement.log2phy),
            len(unassigned),
            unassigned[: self._DEBUG_EXPERT_SAMPLE_LIMIT],
            placement.per_rank_load,
            counts_ms,
            placement_ms,
        )

    def _log_mc_lrc_state(self, layer_idx, global_counts, global_router_score, hotness):
        """Log identical-on-every-rank LRC inputs/state for verification."""
        if not self._debug or self._mc_lrc is None:
            return
        state = self._mc_lrc.layer_states[layer_idx]
        active_ids = global_counts.nonzero(as_tuple=True)[0].tolist()
        sample_limit = self._DEBUG_EXPERT_SAMPLE_LIMIT
        hottest = sorted(
            active_ids,
            key=lambda eid: (-float(hotness[eid]), int(eid)),
        )[:sample_limit]
        hot_sample = [
            {
                "expert": int(eid),
                "count": int(global_counts[eid]),
                "freq": int(state.freq[eid]),
                "ema": round(float(state.ema[eid]), 6),
                "router": round(float(state.router_score[eid]), 6),
                "hotness": round(float(hotness[eid]), 6),
            }
            for eid in hottest
        ]
        router_input_checksum = _stable_float_checksum(global_router_score) if global_router_score is not None else None
        logger.info(
            "[MC_LRC] rank=%s/%s L=%s step=%s global_routes=%s "
            "global_active=%s counts_checksum=%s freq_sum=%s "
            "freq_checksum=%s ema_checksum=%s router_enabled=%s "
            "router_input_checksum=%s router_state_checksum=%s "
            "hotness_checksum=%s top_hot=%s",
            self.ep_rank,
            self.ep_size,
            layer_idx,
            state.step,
            int(global_counts.sum()),
            len(active_ids),
            _stable_int_checksum(global_counts),
            sum(state.freq),
            _stable_int_checksum(state.freq),
            _stable_float_checksum(state.ema),
            global_router_score is not None,
            router_input_checksum,
            _stable_float_checksum(state.router_score),
            _stable_float_checksum(hotness),
            hot_sample,
        )

    def _gather_global_counts_and_hotness(
        self, layer_idx, topk_ids_h, cpu_group, topk_weights_h=None, debug_context=None
    ):
        """CPU bincount + gloo all_reduce -> global expert counts, then update
        the LRC hotness policy (the same one single-card uses: recent freq +
        EMA + age + optional router score) from the real GLOBAL route counts
        and return its per-expert hotness. global_counts and router score sums
        are all-reduced EVERY step (identical across ranks after the mc2_mask
        filter), so the LRC state + hotness are too -> placement/eviction stay
        deterministic. Gloo runs on cpu_group rather than the captured NPU
        stream, but all callbacks must still enter its collectives in the same
        order on every rank."""
        from vllm_ascend.expert_offload.multi_card_planner import local_expert_counts_cpu

        local_counts = local_expert_counts_cpu(topk_ids_h, self.num_total_experts)
        global_counts = self._gather_cpu_with_mc_debug(local_counts, cpu_group, "count", debug_context)
        cache_on = self.offload_config.cache_policy_enabled
        if not cache_on:
            return global_counts, cache_on, None, None
        # Reuse the configured single-card policy so every cache tuning knob
        # has identical meaning in multi-card mode.  The lazy fallback only
        # protects unusual unit-test/partial-initialization paths.
        if self._mc_lrc is None:
            self._mc_lrc = self.cache_policy
        if self._mc_lrc is None:
            return (global_counts, False, None, self._mc_prev_log2phy.get(layer_idx))
        while len(self._mc_lrc.layer_states) <= layer_idx:
            self._mc_lrc.add_layer()

        global_router_score = None
        if topk_weights_h is not None:
            ids = topk_ids_h.reshape(-1).to(torch.int64)
            scores = topk_weights_h.reshape(-1).to(torch.float32)
            local_score_sum = torch.zeros(self.num_total_experts, dtype=torch.float32)
            local_score_sum.scatter_add_(0, ids, scores)
            global_score_sum = self._gather_cpu_with_mc_debug(local_score_sum, cpu_group, "router_score", debug_context)
            global_router_score = torch.zeros_like(global_score_sum)
            active = global_counts > 0
            global_router_score[active] = global_score_sum[active] / global_counts[active].to(global_score_sum.dtype)
        self._mc_lrc.observe_global_counts(layer_idx, global_counts, global_router_score)
        hotness = self._mc_lrc.hotness_array(layer_idx)
        self._log_mc_lrc_state(layer_idx, global_counts, global_router_score, hotness)
        return (global_counts, cache_on, hotness, self._mc_prev_log2phy.get(layer_idx))

    def _compute_resident_hits(self, layer_idx, my_experts, cache_on, active_set=None):
        """Split this rank's ACTIVE placed experts into cache hits (expert
        already resident in its assigned slot) vs misses (need H2D). Returns
        (resident_map, hits, misses).

        Only ACTIVE experts (in ``active_set`` = this step's token topk) are
        counted: retained-but-not-needed experts stay cached but don't count
        as hits, mirroring single-card's (needed ∩ on_device)/needed so the
        hit rate is comparable across configs. ``active_set=None`` counts all
        (backward-compatible fallback)."""
        if not cache_on:
            # No cache: every (active) expert is a miss (full H2D every step).
            misses = [
                (s, int(e)) for s, e in enumerate(my_experts) if e >= 0 and (active_set is None or int(e) in active_set)
            ]
            return {}, [], misses
        resident_map = self._mc_resident.setdefault(layer_idx, {})
        hits, misses = [], []
        for slot, eid in enumerate(my_experts):
            if eid < 0:
                continue
            eid = int(eid)
            if active_set is not None and eid not in active_set:
                continue  # retained but not needed this step: cached, not counted
            (hits if resident_map.get(slot) == eid else misses).append((slot, eid))
        return resident_map, hits, misses

    def _get_h2d_transport(self):
        """Return the transport, lazily initializing collective SHARED."""
        if not hasattr(self, "h2d_transport"):
            self.h2d_transport = TorchCopyH2DTransport()
        elif self.h2d_transport is None:
            self.h2d_transport = self._create_h2d_transport()
        if self.native_mxfp4_enabled and not isinstance(self.h2d_transport, NativeMXFP4H2DTransport):
            self.h2d_transport = NativeMXFP4H2DTransport(self.h2d_transport)
        return self.h2d_transport

    def _allocate_expert_host_tensor(self, shape, dtype) -> torch.Tensor:
        """Allocate weight/quant storage owned by the selected H2D backend."""
        return self._get_h2d_transport().allocate_host_tensor(shape, dtype)

    def _synchronize_h2d(self, stream=None) -> None:
        """Full drain for legacy transfers, lifecycle changes and error cleanup.

        Exclusive decode joins required fences instead; draining both directions
        here is intentional before any allocation can be released or repurposed.
        """
        selected = self.load_stream if stream is None else stream
        retired = getattr(self, "_retired_expert_h2d_views", None)
        snapshot = tuple(retired) if retired else ()
        transport = self._get_h2d_transport()
        pool = getattr(self, "_exclusive_pool", None)
        streams = [selected]
        if pool is not None and any(pool.npu_buffer_limits.values()) and selected is self.load_stream:
            for direction in (CopyDirection.D2H, CopyDirection.H2D):
                transfer_stream = self._exclusive_transfer_stream(direction)
                if all(transfer_stream != queued for queued in streams):
                    streams.append(transfer_stream)
        try:
            for transfer_stream in streams:
                transport.synchronize(transfer_stream)
        except BaseException:
            if pool is not None and (pool.npu_pending_slots or pool.npu_pending_downloads):
                with pool.lock:
                    pool.failed = True
            raise
        if pool is not None and selected is self.load_stream:
            pool.complete_npu_dma()
            queue = getattr(self, "_exclusive_transfers", None)
            if queue is not None:
                queue.complete()
        if snapshot:
            # Reconfiguration is cold: retire old allocations only after all
            # weight-DMA streams that may still reference them drain.  The
            # handshake stream may wait for this callback's done event, so
            # synchronizing it here would wait for this callback itself.
            seen = {id(selected)}
            for name in ("load_stream", "_cpu_prefetch_dma_stream"):
                other = getattr(self, name, None)
                if other is not None and id(other) not in seen:
                    transport.synchronize(other)
                    seen.add(id(other))
            retired_ids = {id(entry) for entry in snapshot}
            retired[:] = [entry for entry in retired if id(entry) not in retired_ids]

    def close(self) -> None:
        """Release H2D backend resources; safe to call more than once."""
        host_worker = getattr(self, "_exclusive_host_worker", None)
        if host_worker is not None:
            self._drain_exclusive_host_work(close_mailbox=True)
            host_worker.close()
            atexit.unregister(self.close)
            self._exclusive_host_worker = None
        worker = getattr(self, "_cpu_prefetch_dispatcher", None)
        if worker is not None:
            # close first drains registered prefetch streams while its worker
            # remains alive, then stops/joins and retires DMA/signal streams.
            worker.close()
            self._cpu_prefetch_dispatcher = None
            self._cpu_prefetch_dma_stream = None
        candidates = getattr(self, "_device_prefetch_candidates", {})
        if candidates:
            self._prefetch_stream.synchronize()
            for candidate in candidates.values():
                candidate.transport.copier.close()
            candidates.clear()
            self._device_prefetch_graph_refs.clear()
        transport = getattr(self, "h2d_transport", None)
        pool = getattr(self, "_exclusive_pool", None)
        if transport is not None:
            if pool is not None and any(pool.npu_buffer_limits.values()):
                self._synchronize_h2d()
            else:
                transport.synchronize(self.load_stream)
            transport.close()
        if pool is not None and pool.shadow_capacity_bytes:
            logger.info("[EXCLUSIVE-HOST-CACHE] final capacity_bytes=%d counters=%s",
                        pool.shadow_capacity_bytes, pool.shadow_stats)
        if pool is not None and any(pool.npu_buffer_limits.values()):
            pool.complete_npu_dma()
            queue = getattr(self, "_exclusive_transfers", None)
            if queue is not None:
                queue.complete()
            logger.info("[EXCLUSIVE-NPU-BUFFER] final limits=%s counters=%s",
                        pool.npu_buffer_limits, pool.npu_buffer_stats)
        # Cached views retain backing tensors until all worker DMA is retired.
        getattr(self, "_expert_h2d_views", {}).clear()
        getattr(self, "_retired_expert_h2d_views", []).clear()
        getattr(self, "_expert_h2d_tasks", {}).clear()
        descriptors = getattr(self, "_exclusive_copy_descriptors", None)
        if descriptors is not None:
            descriptors.clear()

    def _cached_expert_h2d_view(self, key, owner, kind, argument=None):
        """Reuse metadata views, never expert contents or routing values.

        Source keys contain (layer, expert, field); destination keys contain
        (layer, slot, field). There is no expert-by-slot cache. Entries own
        strong references to their backing tensors. Tensor views validate the
        full logical layout. Byte-storage views have no shape/format metadata;
        their validity depends on the physical allocation and byte range.
        """
        if getattr(self, "_exclusive_pool", None) is not None:
            # Logical expert IDs rotate through physical Host allocations.
            # Never retain stale sources (or old weight ownership) in caches.
            if kind == "storage":
                storage = owner.untyped_storage()
                return storage if argument is None else storage[argument[0]:argument[0] + argument[1]]
            return owner.data[argument] if kind == "index" else owner.reshape(argument)
        if kind == "reshape" and not owner.is_contiguous():
            # reshape can allocate a copy for a strided source. Reusing that
            # result would hide later in-place updates to the host weights.
            return owner.reshape(argument)
        if kind == "storage":
            signature = (owner.data_ptr(), owner.numel(), owner.element_size(), owner.device)
        else:
            signature = (
                owner.data_ptr(), tuple(owner.shape), owner.stride(), owner.storage_offset(),
                owner.dtype, owner.device,
                torch_npu.get_npu_format(owner) if owner.device.type == "npu" else None,
            )
        cache = getattr(self, "_expert_h2d_views", None)
        if cache is None:
            cache = self._expert_h2d_views = {}
        previous = cache.get(key)
        if (previous is not None and previous[0] is owner and previous[1] == signature
                and previous[2] == kind and previous[3] == argument):
            return previous[4]
        if kind == "storage":
            view = owner.untyped_storage()
            if argument is not None:
                offset, size = argument
                view = view[offset:offset + size]
        elif kind == "index":
            view = owner.data[argument]
        else:
            view = owner.reshape(argument)
        if previous is not None:
            # Reconfiguration can overlap an older nonblocking DMA. Retain its
            # owners until the next explicit synchronization drains all related
            # streams; normal copies need no stream/lifetime bookkeeping.
            retired = getattr(self, "_retired_expert_h2d_views", None)
            if retired is None:
                retired = self._retired_expert_h2d_views = []
            retired.append(previous)
        cache[key] = (owner, signature, kind, argument, view)
        return view

    def _cached_expert_h2d_task(self, key, source, destination, nbytes, name):
        if getattr(self, "_exclusive_pool", None) is not None:
            return H2DCopyTask(source, destination, nbytes, name=name)
        cache = getattr(self, "_expert_h2d_tasks", None)
        if cache is None:
            cache = self._expert_h2d_tasks = {}
        task = cache.get(key)
        if (task is None or task.source is not source or task.destination is not destination
                or task.nbytes != nbytes or task.name != name):
            task = H2DCopyTask(source, destination, nbytes, name=name)
            cache[key] = task
        return task

    def _cached_exclusive_d2h_tasks(self, copies):
        reverse = getattr(copies, "reverse_copy_tasks", None)
        if reverse is not None:
            return reverse()
        return [
            H2DCopyTask(task.destination, task.source, task.nbytes,
                        name="exclusive-d2h-" + task.name, direction=CopyDirection.D2H)
            for task in copies
        ]

    def _build_expert_h2d_tasks(self, layer, layer_idx, eid, slot, host_bundle=None) -> list[H2DCopyTask]:
        """Build format-preserving weight and quant H2D tasks for one expert."""
        if host_bundle is None and getattr(self, "_exclusive_pool", None) is not None:
            host_bundle = self._exclusive_pool.source(layer_idx, eid)
        if self.native_mxfp4_enabled:
            return [self._native_upload_task(
                layer_idx, eid, _expert_weight(layer, "w13_weight"), _expert_weight(layer, "w2_weight"),
                layer.w13_weight_scale, layer.w2_weight_scale, slot,
                f"native-decode[L{layer_idx},E{eid}->S{slot}]",
            )]
        if host_bundle is not None and getattr(self.offload_config, "exclusive_host_fast_path_enabled", False):
            cache = getattr(self, "_exclusive_copy_descriptors", None)
            if cache is None:
                cache = self._exclusive_copy_descriptors = ExclusiveCopyDescriptorCache(
                    _expert_weight, torch_npu.get_npu_format,
                )
            return cache.build(self, layer, layer_idx, slot, host_bundle)
        w13_start = slot * self.w13_expert_size_bytes
        w2_start = slot * self.w2_expert_size_bytes
        w13_dst = self._cached_expert_h2d_view(
            ("destination", layer_idx, slot, "w13"), _expert_weight(layer, "w13_weight"),
            "storage", (w13_start, self.w13_expert_size_bytes),
        )
        w2_dst = self._cached_expert_h2d_view(
            ("destination", layer_idx, slot, "w2"), _expert_weight(layer, "w2_weight"),
            "storage", (w2_start, self.w2_expert_size_bytes),
        )
        tasks = [
            self._cached_expert_h2d_task(
                (layer_idx, slot, "w13"),
                source=(host_bundle["w13"].untyped_storage() if host_bundle is not None
                        else self._expert_src_storage(layer_idx, eid, "w13")),
                destination=w13_dst,
                nbytes=self.w13_expert_size_bytes,
                name=f"w13[L{layer_idx},E{eid}->S{slot}]",
            ),
            self._cached_expert_h2d_task(
                (layer_idx, slot, "w2"),
                source=(host_bundle["w2"].untyped_storage() if host_bundle is not None
                        else self._expert_src_storage(layer_idx, eid, "w2")),
                destination=w2_dst,
                nbytes=self.w2_expert_size_bytes,
                name=f"w2[L{layer_idx},E{eid}->S{slot}]",
            ),
        ]
        tasks.extend(self._build_quant_attr_h2d_tasks(layer, layer_idx, eid, slot, host_bundle=host_bundle))
        return tasks

    @staticmethod
    def _refresh_expert_fp32_scale(layer, slot):
        if hasattr(layer, "w13_weight_scale_fp32"):
            # copy_ converts to the destination dtype; avoid a temporary NPU
            # float32 tensor and the extra device-to-device copy.
            layer.w13_weight_scale_fp32[slot].copy_(layer.w13_weight_scale.data[slot])

    def _load_expert_weights_into_slots(self, layer, layer_idx, loads):
        """Batch H2D-copy ``(slot, eid)`` loads, then refresh derived data."""
        if getattr(self, "_exclusive_pool", None) is not None:
            self._exclusive_swap_batch(layer, layer_idx, loads)
            return
        trace = self._prefetch_trace
        trace.mark(CpuPrefetchPhase.DESCRIPTOR_BEGIN)
        loads = list(loads)
        tasks = []
        for slot, eid in loads:
            tasks.extend(self._build_expert_h2d_tasks(layer, layer_idx, eid, slot))
        trace.mark(CpuPrefetchPhase.DESCRIPTOR_END, len(tasks), len(loads))
        trace.mark(CpuPrefetchPhase.COPY_BATCH_BEGIN, len(tasks), len(loads))
        self._get_h2d_transport().copy_batch(tasks)
        trace.mark(CpuPrefetchPhase.COPY_BATCH_END)
        trace.mark(CpuPrefetchPhase.SCALE_REFRESH_BEGIN)
        for slot, _ in loads:
            self._refresh_expert_fp32_scale(layer, slot)
        trace.mark(CpuPrefetchPhase.SCALE_REFRESH_END)


    def _load_expert_weights_into_slot(self, layer, layer_idx, eid, slot):
        """Compatibility wrapper for loading one expert into one device slot."""
        self._load_expert_weights_into_slots(layer, layer_idx, [(slot, eid)])

    def _h2d_load_mc_misses(self, layer, layer_idx, misses, resident_map, debug_context=None):
        """H2D-load missed experts (w13/w2 + quant attrs) into their slots on
        load_stream, then synchronize to gate the compute stream."""
        if self._debug and self._shared_h2d_layer_ready(layer_idx) and misses:
            remote_count = sum(self._shard_local(eid) is None for _, eid in misses)
            logger.info(
                "[MEMFABRIC-SHARED-H2D] layer=%d rank=%d loads=%d remote=%d local=%d",
                layer_idx,
                self.ep_rank,
                len(misses),
                remote_count,
                len(misses) - remote_count,
            )
        if not self._debug:
            with torch_npu.npu.stream(self.load_stream):
                self._load_expert_weights_into_slots(layer, layer_idx, misses)
                for slot, eid in misses:
                    resident_map[slot] = eid
                self._synchronize_h2d()
            return
        start_ns = time.perf_counter_ns()
        self._log_mc_debug_event("H2D_ENTER", debug_context, misses=len(misses))
        try:
            with torch_npu.npu.stream(self.load_stream):
                self._load_expert_weights_into_slots(layer, layer_idx, misses)
                for slot, eid in misses:
                    resident_map[slot] = eid
                self._log_mc_debug_event("H2D_SYNC_ENTER", debug_context, misses=len(misses))
                self._synchronize_h2d()
                self._log_mc_debug_event("H2D_SYNC_EXIT", debug_context, misses=len(misses))
        except BaseException as exc:
            self._log_mc_debug_event(
                "H2D_ERROR",
                debug_context,
                misses=len(misses),
                error_type=type(exc).__name__,
            )
            raise
        elapsed_us = (time.perf_counter_ns() - start_ns) // 1000
        self._log_mc_debug_event(
            "H2D_EXIT",
            debug_context,
            misses=len(misses),
            elapsed_us=elapsed_us,
        )

    def _log_mc_decode_cache(
        self,
        layer_idx,
        my_experts,
        hits,
        misses,
        resident_map,
        log2phy,
        per_rank_slots,
        is_prefetch=False,
        h2d_ms=0.0,
        total_ms=0.0,
    ):
        if not self._debug:
            return
        expected = {slot: int(eid) for slot, eid in enumerate(my_experts) if int(eid) >= 0}
        resident_mismatches = {
            slot: {"expected": eid, "resident": resident_map.get(slot)}
            for slot, eid in expected.items()
            if resident_map.get(slot) != eid
        }
        mapping_mismatches = {
            eid: {
                "expected_physical": self.ep_rank * per_rank_slots + slot,
                "actual_physical": int(log2phy[eid]),
            }
            for slot, eid in expected.items()
            if int(log2phy[eid]) != self.ep_rank * per_rank_slots + slot
        }
        requests = len(hits) + len(misses)
        hit_rate = len(hits) / requests if requests else 1.0
        cpu_mode = "sharded" if self.offload_config.shard_per_rank else "replicated"
        if not misses and not resident_mismatches and not mapping_mismatches:
            return
        sample_limit = self._DEBUG_EXPERT_SAMPLE_LIMIT
        logger.info(
            "[MC_OBS] rank=%s L=%s DECODE cache: cpu_mode=%s placed=%d "
            "hit=%d miss=%d hit_rate=%.4f resident_ok=%s mapping_ok=%s "
            "h2d_load_sample=%s prefetch=%s "
            "timing_ms{h2d=%.3f,total=%.3f}",
            self.ep_rank,
            layer_idx,
            cpu_mode,
            len(expected),
            len(hits),
            len(misses),
            hit_rate,
            not resident_mismatches,
            not mapping_mismatches,
            misses[:sample_limit],
            is_prefetch,
            h2d_ms,
            total_ms,
        )
        if resident_mismatches or mapping_mismatches:
            logger.warning(
                "[MC_OBS] rank=%s L=%s DECODE cache mismatch: resident_sample=%s mapping_sample=%s",
                self.ep_rank,
                layer_idx,
                list(resident_mismatches.items())[:sample_limit],
                list(mapping_mismatches.items())[:sample_limit],
            )

    def _log_expert_substitution(
        self,
        layer_idx: int,
        original_ids: torch.Tensor,
        substituted_ids: torch.Tensor,
    ) -> None:
        """Log CPU-side expert replacements when offload debug is enabled."""
        if not self._debug:
            return

        changed = original_ids != substituted_ids
        changed_positions = changed.nonzero(as_tuple=False)
        replacements = [
            {
                "token": int(token_idx),
                "position": int(position),
                "original": int(original_ids[token_idx, position]),
                "substitute": int(substituted_ids[token_idx, position]),
            }
            for token_idx, position in changed_positions.tolist()
        ]
        if not replacements:
            return
        sample_limit = self._DEBUG_EXPERT_SAMPLE_LIMIT
        logger.info(
            "[SUBST] layer=%d replacement_count=%d threshold=%.4f replacement_sample=%s truncated=%d",
            layer_idx,
            len(replacements),
            self.offload_config.expert_substitution_threshold,
            replacements[:sample_limit],
            max(0, len(replacements) - sample_limit),
        )

    def _note_cb_failure(self, where: str) -> None:
        """Turn a report-thread exception into a log line.

        Under ACL-graph replay these callbacks run on the report thread,
        where an exception reaches neither the forward thread nor the log — the
        run just silently stops paging and stops recording statistics. The
        counter is lazily initialised so this needs no __init__ edit.
        """
        count = getattr(self, "_cb_failures", 0) + 1
        self._cb_failures = count
        if count <= 5:
            logger.exception(
                "[EXPERT-OFFLOAD] %s host callback failed (#%d) — this layer's paging did not complete", where, count
            )
        elif count == 6:
            logger.error("[EXPERT-OFFLOAD] %s host callback keeps failing; further tracebacks suppressed", where)

    def _update_weights_guarded(self, args):
        """_update_weights, with the report-thread exception made visible."""
        try:
            self._update_weights(args)
        except Exception:
            self._note_cb_failure("update_weights")

    def _update_exclusive_weights_callback(self, args):
        """Fail the worker on destructive-swap errors during graph replay.

        Report-thread exceptions do not reach the forward caller. Returning
        would resume the graph with incomplete weights. Eager calls propagate
        normally via _update_weights instead of using this callback.
        """
        try:
            self._update_weights(args)
        except BaseException:
            logger.exception("[EXPERT-EXCLUSIVE] fatal graph callback failure; terminating worker")
            os._exit(1)

    def _update_weights_multi_card_guarded(self, args):
        """_update_weights_multi_card, same guard.

        Note this also catches the deliberate placement-overflow RuntimeError.
        That was already being swallowed under replay; the guard only makes it
        loud. It is a hard configuration error, not a recoverable condition.
        """
        try:
            self._update_weights_multi_card(args)
        except Exception:
            self._note_cb_failure("update_weights_multi_card")

    def _update_weights(self, args):
        demand_epoch_h = args[-1] if len(args) == 10 else None
        if demand_epoch_h is not None:
            args = args[:-1]
        # The reactive form is a 9-tuple. Substitution runs on device in
        # update_weights; topk_ids_gt_h carries the pre-substitution IDs and
        # prune_debug_h carries optional pruning diagnostics. The 6-element
        # prefetch form is unchanged.
        if len(args) == 6:
            (topk_ids_h, log2phy_np, layer, layer_idx, topk_weights_h, is_prefetch) = args
            do_substitution = False
            topk_ids_gt_h = None
            prune_debug_h = None
        else:
            (
                topk_ids_h,
                log2phy_np,
                layer,
                layer_idx,
                topk_weights_h,
                is_prefetch,
                do_substitution,
                topk_ids_gt_h,
                prune_debug_h,
            ) = args

        host_worker = getattr(self, "_exclusive_host_worker", None)
        mailbox = getattr(self, "_exclusive_prefetch_mailbox", None)
        demand_epoch = None
        if mailbox is not None:
            if demand_epoch_h is None or is_prefetch:
                raise RuntimeError("Mailbox routing requires an ordered demand epoch")
            host_worker.raise_if_failed()
            # Reading a CPU scalar is safe: its D2H precedes this callback.
            demand_epoch = int(demand_epoch_h.item())
            with self._exclusive_pool.lock:
                mailbox.demand_started(layer_idx, demand_epoch)
            # No wait_layer(): uncommitted predictions can be late and dropped.
            # An already committed upload is joined only if routing needs it.
        elif host_worker is not None:
            # Join Host state before taking pool.lock. The worker may need the
            # lock to finish this layer; DMA itself is joined by existing fences.
            host_worker.wait_layer(layer_idx)

        if self.offload_config.experts_pruning_enabled and not is_prefetch and prune_debug_h is not None:
            miss_routes = [int(x) for x in prune_debug_h[:, 0, :].reshape(-1).tolist() if int(x) >= 0]
            pruned_routes = [int(x) for x in prune_debug_h[:, 1, :].reshape(-1).tolist() if int(x) >= 0]
            remaining_routes = [int(x) for x in prune_debug_h[:, 2, :].reshape(-1).tolist() if int(x) >= 0]
            miss_ids = sorted(set(miss_routes))
            pruned_ids = sorted(set(pruned_routes))
            saved_h2d_ids = sorted(set(miss_routes) - set(remaining_routes))
            prune_record = {
                "layer": layer_idx,
                "num_tokens": topk_ids_h.shape[0],
                "miss_ids": miss_ids,
                "miss_count": len(miss_ids),
                "miss_routes": len(miss_routes),
                "pruned_ids": pruned_ids,
                "pruned_unique_count": len(pruned_ids),
                "pruned_routes": len(pruned_routes),
                "remaining_miss_ids": sorted(set(remaining_routes)),
                "saved_h2d_ids": saved_h2d_ids,
                "saved_h2d_count": len(saved_h2d_ids),
            }
            logger.info(
                "[EXPERT-PRUNE-LAYER-JSON] %s",
                json.dumps(
                    prune_record,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            )

        # Resolve the collector once per call. ``collecting`` is false during
        # profile runs, warmups, and graph capture, and is re-read on replay.
        stats = self._stats if (self._stats is not None and self._stats.collecting) else None
        gt_ids = None
        subst_count = 0.0
        # Substitution already happened on NPU before this callback. Only the
        # pre- and post-substitution ID buffers remain to be inspected here.
        if do_substitution and topk_ids_gt_h is not None:
            if self._debug:
                self._log_expert_substitution(layer_idx, topk_ids_gt_h, topk_ids_h)
            if stats is not None:
                gt_ids = set(topk_ids_gt_h.reshape(-1).tolist())
                subst_count = float((topk_ids_gt_h != topk_ids_h).sum())
        trace = self._prefetch_trace
        trace.mark(CpuPrefetchPhase.LOAD_STREAM_ENTER_BEGIN)
        chosen_load_stream = self.load_stream
        if is_prefetch and self._cpu_prefetch_dispatcher is not None:
            chosen_load_stream = self._cpu_prefetch_dma_stream
        with torch_npu.npu.stream(chosen_load_stream):
            trace.mark(CpuPrefetchPhase.LOAD_STREAM_ENTER_END)
            trace.mark(CpuPrefetchPhase.IDS_TO_LIST_BEGIN)
            id_rows = None
            # Hotness observation only on the reactive (non-prefetch) H2D path
            # with LRC policy enabled.
            def _valid_eids(ids_t):
                return [e for e in ids_t.reshape(-1).tolist() if 0 <= e < self.num_total_experts]

            if not is_prefetch and self.cache_policy is not None:
                id_rows = topk_ids_h.tolist()
                router_scores = topk_weights_h.tolist() if topk_weights_h is not None else None

                needed = self.cache_policy.observe(
                    layer_idx,
                    id_rows,
                    router_scores=router_scores,
                )
                self._refresh_device_prefetch_priority(layer_idx)
            else:
                if is_prefetch:
                    id_rows = topk_ids_h.tolist()
                    needed = {eid for row in id_rows for eid in row if 0 <= eid < self.num_total_experts}
                else:
                    needed = set(_valid_eids(topk_ids_h))

            trace.mark(CpuPrefetchPhase.IDS_TO_LIST_END)
            trace.mark(CpuPrefetchPhase.MAP_TO_LIST_BEGIN)
            l2p_list = log2phy_np.tolist()
            slot_owner = {s: e for e, s in enumerate(l2p_list) if s >= 0}
            pool = getattr(self, "_exclusive_pool", None)
            npu_buffers = pool is not None and any(pool.npu_buffer_limits.values())
            if npu_buffers:
                slot_owner, _ = pool.reconcile_npu_demand(layer_idx, slot_owner, needed)
                # The predictor never writes device mapping. Rebase the captured
                # D2H snapshot here, then publish through the existing H2D node.
                log2phy_np[:] = -1
                for slot, eid in slot_owner.items():
                    log2phy_np[eid] = slot
            elif pool is not None:
                actual = {slot: eid for (idx, slot), eid in pool.resident.items() if idx == layer_idx}
                if slot_owner != actual:
                    raise RuntimeError("Exclusive Host ownership disagrees with the replayed device mapping")
            on_device = set(slot_owner.values())
            trace.mark(CpuPrefetchPhase.MAP_TO_LIST_END)
            trace.mark(CpuPrefetchPhase.SCORE_BEGIN)

            if is_prefetch:
                # Prefetch: load at most prefetch_topk experts for the layer — a
                # GLOBAL cap across all predicted token rows, not one per token —
                # chosen as the highest-scoring predictions not already resident.
                # An expert predicted by several tokens is one transfer and takes
                # its best score across them.
                rows_ids = id_rows
                rows_w = topk_weights_h.tolist() if topk_weights_h is not None else None
                n_rows = len(rows_ids)
                best_score: dict[int, float] = {}
                for r, row in enumerate(rows_ids):
                    for c, eid in enumerate(row):
                        if eid in on_device:
                            continue  # resident: nothing to transfer
                        if rows_w is not None:
                            score = rows_w[r][c]
                        else:
                            # No scores available: interleave rows by rank so
                            # every row's rank-0 outranks every row's rank-1,
                            # rather than concatenating rows — the bias this
                            # block exists to remove. At one row this is plain
                            # column order.
                            score = -float(c * n_rows + r)
                        if score > best_score.get(eid, float("-inf")):
                            best_score[eid] = score
                need_to_load = set(sorted(best_score, key=best_score.get, reverse=True)[: self.prefetch_topk])
            else:
                need_to_load = needed - on_device

            trace.mark(CpuPrefetchPhase.SCORE_END, len(need_to_load), len(needed))
            already_there = needed & on_device  # for cache_stats / debug

            # both hit-rate numerators must be taken HERE — the load loop
            # below mutates on_device. `needed` is the post-substitution routed
            # set; gt_set is what the router originally selected (identical when
            # substitution is off, which is what makes the two series equal in
            # that case, exactly).
            stat_hit_post = stat_hit_pre = None
            gt_set = None
            if stats is not None and not is_prefetch:
                gt_set = gt_ids if gt_ids is not None else needed
                stat_hit_post = len(already_there) / len(needed) if needed else 0.0
                stat_hit_pre = len(gt_set & on_device) / len(gt_set) if gt_set else 0.0

            # Reactive pass only. On the prefetch pass `needed` is the
            # PREDICTED set, so these legacy counters were mixing predicted with
            # actual routing and their hit rate moved when prefetch was toggled.
            if self.cache_policy is not None and not is_prefetch:
                self._record_cache_stats(layer_idx, already_there, need_to_load, needed, on_device)
            reusable_slots = [s for s, e in slot_owner.items() if e not in needed]  # slots to recycle
            empty_slots = sorted(pool.npu_empty[layer_idx]) if npu_buffers else []

            if self._debug:
                flag = "[PREFETCH-W]" if is_prefetch else "[UPDATE-W]"
                already_there_layer = set(_valid_eids(topk_ids_h[0:1])) & on_device
                logger.info(
                    "%s l=%d expert_hit=%s expert_miss=%s hit_rate=%.2f layer_expert_hit=%s needed=%s topk_ids_h=%s",
                    flag,
                    layer_idx,
                    sorted(already_there),
                    # sorted(need_to_load), len(already_there_layer) / topk_ids_h.shape[1],
                    sorted(need_to_load),
                    len(already_there) / (len(already_there) + len(need_to_load))
                    if len(already_there) + len(need_to_load) > 0
                    else 0,
                    already_there_layer,
                    needed,
                    topk_ids_h,
                )
                if need_to_load and len(need_to_load) > len(reusable_slots) + len(empty_slots):
                    logger.info(
                        "%s l=%d SHORTFALL: need %d load but only %d slots, to_load=%s",
                        flag,
                        layer_idx,
                        len(need_to_load),
                        len(reusable_slots) + len(empty_slots),
                        sorted(need_to_load)[:20],
                    )

            # (merge): rank all resident candidates once with
            # choose_victims(count=len(need_to_load)) instead of calling
            # choose_victim() per miss.
            trace.mark(CpuPrefetchPhase.VICTIM_BEGIN)
            n_copies = 0
            planned_loads = []
            victims = None
            hybrid_scores = getattr(self, "_hybrid_lrc_hotness_h", {}).get(layer_idx)
            if is_prefetch and hybrid_scores is not None:
                scores, last_used = hybrid_scores.tolist()
                eligible = [eid for eid in slot_owner.values() if eid not in needed]
                eligible.sort(key=lambda eid: (scores[eid], last_used[eid], eid))
                victims = iter(eligible[:len(need_to_load)])
            elif self.cache_policy is not None and len(need_to_load) > len(empty_slots):
                victims = iter(
                    self.cache_policy.choose_victims(
                        layer_idx,
                        slot_owner,
                        protected=needed,
                        count=len(need_to_load) - len(empty_slots),
                    )
                )
            if victims is None:
                victims = iter(())
            trace.mark(CpuPrefetchPhase.VICTIM_END)
            for eid in need_to_load:
                if empty_slots:
                    slot = empty_slots.pop()
                    victim = None
                elif self.cache_policy is not None:
                    victim = next(victims, None)
                    slot = int(log2phy_np[victim]) if victim is not None else -1
                elif reusable_slots:
                    slot = reusable_slots.pop()
                    victim = slot_owner[slot]
                else:
                    slot = -1
                    victim = None

                if slot < 0:
                    if getattr(self, "_exclusive_pool", None) is not None:
                        raise RuntimeError("Exclusive expert storage has insufficient unprotected device slots")
                    # count the shortfall
                    if stats is not None and not is_prefetch:
                        stats.note_shortfall()
                    if self._debug:
                        logger.info(
                            "[UPDATE-W] l=%d NO SLOTS: %d experts could not be loaded, missed=%s",
                            layer_idx,
                            len(need_to_load) - n_copies,
                            sorted(list(need_to_load))[n_copies:][:20],
                        )
                    break  # no free slots — should not happen in normal usage

                # (merge): defer the copy. The H2D is submitted as one
                # transport batch after the loop so MemFabric sparse_copy sees a single descriptor list
                planned_loads.append((slot, eid))
                # Update mapping
                if victim is not None:
                    log2phy_np[victim] = -1  # evict old occupant
                    on_device.discard(victim)
                log2phy_np[eid] = slot  # assign slot to new expert
                slot_owner[slot] = eid
                on_device.add(eid)
                if slot in reusable_slots:
                    reusable_slots.remove(slot)
                n_copies += 1

            # (merge): submit the batch first so the CPU-only stats
            # bookkeeping below overlaps the transfer, then synchronize
            trace.mark(CpuPrefetchPhase.PLAN_END, len(planned_loads))
            self._load_expert_weights_into_slots(layer, layer_idx, planned_loads)
            trace.mark(CpuPrefetchPhase.BOOKKEEPING_BEGIN)

            # what was ACTUALLY transferred this pass — identical to the
            # per-expert loop's `loaded_ids`, derived from planned_loads.
            loaded_ids = [eid for _slot, eid in planned_loads]

            # hand the prefetch pass's set arithmetic across to the
            # reactive pass, then record. Placed after the load loop
            if stats is not None:
                if is_prefetch:
                    # P = predicted set, |A| = predicted-and-already-resident,
                    # N = actually transferred. G is not known on this pass.
                    # Last-writer-wins; the reactive pass for this same layer
                    # pops it later in this very forward.
                    with self._prefetch_state_lock:
                        self._prefetch_stats_pending[layer_idx] = (set(needed), len(already_there), set(loaded_ids))
                else:
                    with self._prefetch_state_lock:
                        pending = self._prefetch_stats_pending.pop(layer_idx, None)
                    pred_acc = pred_prec = pf_in_lrc = pf_useful = None
                    psize = pf_loads = pf_hit = pf_waste = None
                    # the compute stream's block at this layer's prefetch
                    # join. Read here because this callback is stream-ordered
                    # after the `end` record and runs on every graph replay.
                    pf_wait = self._read_pf_wait(layer_idx) if self._pf_wait_timing else None
                    if pending is not None:
                        predicted, n_already, transferred = pending
                        psize = float(len(predicted))
                        pf_loads = float(len(transferred))
                        overlap = len(predicted & gt_set) if gt_set else 0
                        # |N&G| computed ONCE and shared with pf_useful
                        transferred_hits = len(transferred & gt_set) if gt_set else 0
                        pf_hit = float(transferred_hits)
                        pf_waste = float(len(transferred) - transferred_hits)
                        if gt_set:
                            pred_acc = overlap / len(gt_set)
                            if predicted:
                                pred_prec = overlap / len(predicted)
                        if predicted:
                            pf_in_lrc = n_already / len(predicted)
                        if transferred:
                            # reuses transferred_hits. Still no sample when nothing was transferred.
                            pf_useful = transferred_hits / len(transferred)
                    stats.record_layer(
                        layer_idx,
                        # |G| is the layer's unique routed-expert count, which
                        # is what shows how much MTP's extra token positions
                        # overlap: 3 positions x topk 6 = 18 routing slots collapse to |G| unique experts.
                        gsize=float(len(gt_set)) if gt_set else 0.0,
                        psize=psize,
                        hit_post=stat_hit_post,
                        hit_pre=stat_hit_pre,
                        loads=float(n_copies),
                        pf_loads=pf_loads,
                        pf_hit=pf_hit,
                        pf_waste=pf_waste,
                        subst=subst_count,
                        pred_acc=pred_acc,
                        pred_prec=pred_prec,
                        pf_in_lrc=pf_in_lrc,
                        pf_useful=pf_useful,
                        pf_wait=pf_wait,
                    )

            # (merge): _synchronize_h2d() replaces load_stream.synchronize(). On the torch backend they are the same
            # call; on MemFabric it also retires the in-flight sparse-copy
            # descriptors. Still load-bearing under replay.
            trace.mark(CpuPrefetchPhase.BOOKKEEPING_END)
            trace.mark(CpuPrefetchPhase.H2D_SYNC_BEGIN)
            # The capture-time dispatcher already gates the prefetch stream
            # on its completion event.  Keep the DMA asynchronous here and
            # hand the event to the worker so it can record channel.done only
            # after the weight copies finish.  A retired-view list means a
            # cold reconfiguration is releasing old allocations; retain the
            # host sync in that exceptional case.
            async_prefetch = bool(
                getattr(getattr(self, "_prefetch_callback_context", None),
                        "allow_async", False)
            )
            from vllm_ascend.expert_offload.h2d_transfer import TorchCopyH2DTransport
            event_safe_transport = isinstance(
                self._get_h2d_transport(), TorchCopyH2DTransport)
            if (is_prefetch and async_prefetch and event_safe_transport
                    and not getattr(self, "_retired_expert_h2d_views", None)):
                dma_done = torch_npu.npu.Event()
                chosen_load_stream.record_event(dma_done)
                trace.mark(CpuPrefetchPhase.H2D_SYNC_END)
                return dma_done
            if npu_buffers and not is_prefetch:
                # A replay callback waits only for its routed payloads. It must
                # not wait_stream(compute): compute is waiting for this callback.
                self._wait_exclusive_needed(layer_idx, needed)
            elif (pool is None
                  or (not planned_loads and not self.offload_config.exclusive_host_prefetch_enabled)):
                self._synchronize_h2d(stream=chosen_load_stream)
            trace.mark(CpuPrefetchPhase.H2D_SYNC_END)
            if npu_buffers and not is_prefetch:
                # Current routing is authoritative. Only unused slots retire,
                # so these D2H reads overlap GMM without a compute-stream wait.
                if mailbox is not None:
                    host_worker.submit_latest(
                        layer_idx, ("maintenance", layer_idx),
                        lambda: self._maintain_exclusive_mailbox_buffers(layer, layer_idx, demand_epoch),
                    )
                elif host_worker is not None:
                    host_worker.submit(
                        layer_idx, lambda: self._maintain_exclusive_npu_buffers_background(layer, layer_idx),
                    )
                else:
                    for slot, eid in self._maintain_exclusive_npu_buffers(layer, layer_idx):
                        log2phy_np[eid] = -1
        trace.mark(CpuPrefetchPhase.LOAD_STREAM_EXIT)

    def _preload_hot_experts(self):
        """Preload each layer's top-N hot experts into device resident slots
        from offline statistics, and seed LRC hotness so they aren't evicted
        before runtime observe() builds up real stats.

        Triggered from _finalize_offload() when hot_expert_preload is on.
        Reads hot_experts_file: {"<layer_idx>": [[expert_id, weight], ...]},
        weight descending. Slot i = the i-th hottest expert. Fully rewrites
        layer.log2phy (non-preloaded experts -> -1). No-op when the switch
        is off, so default behavior is unchanged.
        """
        if not self.offload_config.hot_expert_preload:
            return
        path = self.offload_config.hot_experts_file
        if not path:
            logger.warning("[HOT-PRELOAD] hot_expert_preload=true but hot_experts_file empty, skip")
            return
        # 相对路径相对 expert_offload 模块目录 resolve（热点 JSON 始终放该目录）
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(__file__), path)
        import json

        with open(path) as f:
            hot = json.load(f)  # {"<layer_idx>": [[eid,w],...]}
        if self.enable_multi_card and self.cache_policy is not None:
            # Multi-card decode uses _mc_lrc; share the already configured
            # per-layer policy so offline seeds and runtime observations evolve
            # from the same state.
            self._mc_lrc = self.cache_policy
        with torch_npu.npu.stream(self.load_stream):
            for layer_idx, layer in enumerate(self.moe_layers):
                pairs = hot.get(str(layer_idx))
                if not pairs:
                    logger.warning("[HOT-PRELOAD] l=%d missing in json, skip", layer_idx)
                    continue
                if getattr(self, "_exclusive_pool", None) is not None:
                    capacity = self.num_device_experts_for_layer(layer_idx)
                    selected = pairs[:capacity]
                    desired = {int(eid) for eid, _ in selected}
                    if len(desired) != len(selected) or any(e < 0 or e >= self.num_total_experts for e in desired):
                        raise ValueError("Invalid exclusive hot-expert IDs")
                    self.log2phy_h.copy_(layer.log2phy.cpu())
                    reusable = [s for (idx, s), e in self._exclusive_pool.resident.items()
                                if idx == layer_idx and e not in desired]
                    for eid in sorted(desired):
                        if self.log2phy_np[eid] >= 0:
                            continue
                        slot = reusable.pop()
                        victim = self._exclusive_pool.resident[layer_idx, slot]
                        self._exclusive_swap(layer, layer_idx, slot, eid)
                        self.log2phy_np[victim] = -1
                        self.log2phy_np[eid] = slot
                    weights = {int(eid): float(weight) for eid, weight in selected}
                elif self.enable_multi_card:
                    from vllm_ascend.expert_offload.multi_card_planner import plan_hot_preload

                    per_rank_slots = self.offload_config.num_device_experts_for_rank(layer_idx, self.ep_size)
                    force_shard = (
                        getattr(self, "_shard_size", None)
                        if (self.offload_config.shard_per_rank and not self._shared_h2d_layer_ready(layer_idx))
                        else None
                    )
                    placement = plan_hot_preload(
                        pairs,
                        global_num_experts=self.num_total_experts,
                        ep_size=self.ep_size,
                        num_device_experts=per_rank_slots,
                        force_shard=force_shard,
                    )
                    my_experts = placement.per_rank_experts[self.ep_rank]
                    for slot, eid in enumerate(my_experts):
                        if eid >= 0:
                            self._load_expert_weights_into_slot(layer, layer_idx, eid, slot)
                    self.log2phy_h.copy_(placement.log2phy)
                    self._mc_prev_log2phy[layer_idx] = placement.log2phy.clone()
                    self._mc_resident[layer_idx] = {slot: int(eid) for slot, eid in enumerate(my_experts) if eid >= 0}
                    pair_weights = {int(eid): float(weight) for eid, weight in pairs}
                    weights = {
                        eid: pair_weights[eid]
                        for eid, physical_id in enumerate(placement.log2phy.tolist())
                        if physical_id >= 0
                    }
                else:
                    ndev = self.num_device_experts_for_layer(layer_idx)
                    selected_pairs = pairs[:ndev]
                    self.log2phy_np[:] = -1
                    weights = {}
                    for slot, (eid, weight) in enumerate(selected_pairs):
                        self._load_expert_weights_into_slot(layer, layer_idx, eid, slot)
                        self.log2phy_np[eid] = slot
                        weights[eid] = weight
                layer.log2phy.copy_(self.log2phy_h)  # H2D writeback
                if self.cache_policy is not None:
                    self.cache_policy.seed_layer_hotness(layer_idx, weights)
                if self._debug:
                    logger.info(
                        "[HOT-PRELOAD] l=%d loaded %d hot experts, ids=%s", layer_idx, len(weights), list(weights)[:20]
                    )
            self._synchronize_h2d()

    def _init_exclusive_host_prefetch(self, model, num_moe_layers):
        # Cache-only mode still needs no predictor unless NPU buffers opt in.
        npu_limits = getattr(getattr(self, "_exclusive_pool", None), "npu_buffer_limits", {})
        if not (any(npu_limits.values()) or (
                self.offload_config.exclusive_host_prefetch_enabled
                and self.offload_config.exclusive_host_prefetch_d2h)):
            return
        self.register_gate_weights(model)
        for idx in range(1, num_moe_layers):
            self._exclusive_prediction_buffers[idx] = (
                torch.empty((self.offload_threshold, self.topk), dtype=torch.int32, pin_memory=True),
                torch.empty((self.offload_threshold, self.topk), dtype=torch.float32, pin_memory=True),
            )

    def _trigger_exclusive_host_prefetch(self, layer, hidden_states):
        npu_limits = getattr(getattr(self, "_exclusive_pool", None), "npu_buffer_limits", {})
        if not (self.offload_config.exclusive_host_prefetch_d2h or any(npu_limits.values())):
            return
        if (hidden_states is None or self._skip_prefill or self._exclusive_pool is None
                or hidden_states.shape[0] > self.offload_threshold):
            return
        layer_idx = self.moe_layers.index(layer)
        target_idx = layer_idx + 1
        if target_idx not in self._exclusive_prediction_buffers:
            return
        predicted = self.predict_next_layer_experts_npu(
            layer_idx, hidden_states,
            prediction_tokens=self.offload_config.exclusive_host_prefetch_tokens,
        )
        if predicted is None:
            return
        weights, ids = predicted
        mailbox = getattr(self, "_exclusive_prefetch_mailbox", None)
        if mailbox is not None:
            mailbox.publish(target_idx, ids, weights, capturing=bool(_EXTRA_CTX.capturing))
            return
        rows, width = ids.shape
        ids_buffer, weights_buffer = self._exclusive_prediction_buffers[target_idx]
        ids_h = ids_buffer[:rows, :width]
        weights_h = weights_buffer[:rows, :width]
        ids_h.copy_(ids.to(torch.int32), non_blocking=_EXTRA_CTX.capturing)
        weights_h.copy_(weights.to(torch.float32), non_blocking=_EXTRA_CTX.capturing)
        args = (target_idx, ids_h, weights_h)
        if _EXTRA_CTX.capturing:
            stream = torch_npu.npu.current_stream()
            subscribed = get_subscribed_compute_streams()
            if stream not in subscribed:
                torch_npu.npu._subscribe_report(stream)
                subscribed.add(stream)
            torch_npu.npu._launch_host_func(stream, self._exclusive_host_prefetch_callback, args)
        elif getattr(self, "_exclusive_host_worker", None) is not None:
            self._queue_exclusive_host_prefetch(args)
        else:
            self._exclusive_host_prefetch(args)

    def _select_exclusive_prefetch_victims(self, layer_idx, ids_h, weights_h):
        scores = {}
        for ids, weights in zip(ids_h.tolist(), weights_h.tolist()):
            for eid, weight in zip(ids, weights):
                if 0 <= eid < self.num_total_experts:
                    scores[eid] = max(scores.get(eid, float("-inf")), float(weight))
        owners = {slot: eid for (idx, slot), eid in self._exclusive_pool.resident.items() if idx == layer_idx}
        resident = set(owners.values())
        candidate_limit = min(self.topk, self.offload_config.exclusive_host_prefetch_num)
        predicted_misses = sorted((eid for eid in scores if eid not in resident),
                                  key=lambda eid: (-scores[eid], eid))[:candidate_limit]
        if self.cache_policy is not None:
            return self.cache_policy.choose_victims(layer_idx, owners, protected=set(scores),
                                                   count=len(predicted_misses))
        # Match the reactive path's reverse physical-slot preference while
        # protecting every predicted resident, not just the capped misses.
        return [eid for slot, eid in sorted(owners.items(), reverse=True)
                if eid not in scores][:len(predicted_misses)]

    def _select_exclusive_npu_prefetch(self, layer_idx, ids_h, weights_h, *, scores=None):
        """Only ready empty buffers: speculative waits must not block H2D's FIFO."""
        pool = self._exclusive_pool
        slots = [slot for slot in sorted(pool.npu_empty[layer_idx], reverse=True)
                 if self._exclusive_resources_ready((("slot", layer_idx, slot),))]
        available = min(len(slots), pool.npu_buffer_capacity(layer_idx) - len(pool.npu_buffers[layer_idx]))
        limit = min(self.topk, self.offload_config.exclusive_host_prefetch_num, available)
        if limit <= 0:
            return []
        if scores is None:
            scores = {}
            for ids, weights in zip(ids_h.tolist(), weights_h.tolist()):
                for eid, weight in zip(ids, weights):
                    if 0 <= eid < self.num_total_experts:
                        scores[eid] = max(scores.get(eid, float("-inf")), float(weight))
        resident = {eid for (idx, slot), eid in pool.resident.items() if idx == layer_idx}
        incoming = sorted((eid for eid in scores if eid not in resident
                           and self._exclusive_resources_ready((("host", id(pool.host[layer_idx, eid])),))),
                          key=lambda eid: (-scores[eid], eid))[:limit]
        return list(zip(slots, incoming))

    def _exclusive_host_prefetch(self, args):
        early_d2h = self.offload_config.exclusive_host_prefetch_d2h
        npu_limits = getattr(getattr(self, "_exclusive_pool", None), "npu_buffer_limits", {})
        npu_buffers = any(npu_limits.values())
        if not (early_d2h or npu_buffers):
            return
        layer_idx, ids_h, weights_h = args
        pool = self._exclusive_pool
        layer = self.moe_layers[layer_idx]
        def prepare(plan):
            if npu_buffers:
                return tuple(plan)
            tasks = []
            for slot, eid, buffer in plan:
                reverse = self._build_expert_h2d_tasks(layer, layer_idx, eid, slot, host_bundle=buffer)
                if getattr(self.offload_config, "exclusive_host_fast_path_enabled", False):
                    tasks.extend(self._cached_exclusive_d2h_tasks(reverse))
                else:
                    tasks.extend(H2DCopyTask(t.destination, t.source, t.nbytes,
                                             name="exclusive-backup-" + t.name, direction=CopyDirection.D2H)
                                 for t in reverse)
            return tasks
        def enqueue_backups(prepared):
            if npu_buffers:
                self._enqueue_exclusive_npu_transfer(layer, layer_idx, CopyDirection.D2H, prepared)
            else:
                self._get_h2d_transport().copy_batch(prepared)

        try:
            with pool.lock, torch.inference_mode(), torch_npu.npu.stream(self.load_stream):
                if npu_buffers:
                    self._retire_exclusive_transfers()
                if early_d2h:
                    victims = self._select_exclusive_prefetch_victims(layer_idx, ids_h, weights_h)
                    pool.prefetch_backups(
                        layer_idx, victims, True, prepare, enqueue_backups,
                    )
                if npu_buffers:
                    loads = self._select_exclusive_npu_prefetch(layer_idx, ids_h, weights_h)
                    self._exclusive_swap_batch(layer, layer_idx, loads, prefetch=True)
                interval = max(1, self.offload_config.cache_stats_log_interval)
                if early_d2h and pool.shadow_stats["predictions"] % interval == 0:
                    logger.info("[EXCLUSIVE-HOST-CACHE] capacity_bytes=%d counters=%s",
                                pool.shadow_capacity_bytes, pool.shadow_stats)
                if npu_buffers and pool.npu_buffer_stats["predictions"] % interval == 0:
                    logger.info("[EXCLUSIVE-NPU-BUFFER] limits=%s active=%s empty=%s pending_d2h=%d counters=%s",
                                pool.npu_buffer_limits,
                                {idx: len(entries) for idx, entries in pool.npu_buffers.items()},
                                {idx: len(slots) for idx, slots in pool.npu_empty.items()},
                                len(pool.npu_pending_downloads), pool.npu_buffer_stats)
                # Both DMA streams continue after this callback. Reactive
                # routing joins only the payloads it actually consumes.
        except BaseException:
            self._synchronize_h2d()
            raise

    def _exclusive_host_prefetch_callback(self, args):
        try:
            if getattr(self, "_exclusive_host_worker", None) is not None:
                self._queue_exclusive_host_prefetch(args)
            else:
                self._exclusive_host_prefetch(args)
        except BaseException:
            logger.exception("[EXCLUSIVE-HOST-PREFETCH] callback failed; stopping worker")
            os._exit(1)

    def predict_next_layer_experts_npu(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        *,
        prediction_tokens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Predict which experts layer layer_idx+1 will need, on NPU.

        Runs entirely on the NPU so it can be captured in a CUDA/NPU graph.
        The returned tensors live on NPU.

        Two paths:
        - Hash-routed layers (first num_hash_layers): experts come from the
          tid2eid table indexed by token id (deterministic, 100% accurate).
        - Learned layers (the rest): softmax + topk on the gate logits of the
          first `prediction_tokens` token rows.

        Args:
            layer_idx: Current layer index.
            hidden_states: [num_tokens, hidden_dim] NPU tensor.
            prediction_tokens: Token-row limit. Defaults to the legacy NPU
                prefetch limit; Host prefetch supplies its independent limit.

        Returns:
            (topk_weights, topk_ids), both [n_tok, topk] NPU tensors where
            n_tok is bounded by the token-row limit and available input rows,
            or None if prediction is not possible.
        """
        token_limit = self.prefetch_tokens if prediction_tokens is None else prediction_tokens
        next_idx = layer_idx + 1
        if next_idx >= len(self.moe_layers):
            return None  # last layer — nothing to prefetch

        if next_idx >= len(self._gate_weights_npu):
            return None
        gate_w = self._gate_weights_npu[next_idx]
        if gate_w is None and getattr(getattr(self.moe_layers[next_idx], "gate", None), "tid2eid", None) is None:
            return None

        # Hash-routed layers (the first num_hash_layers in DeepSeek-V4):
        # experts are a deterministic function of the token id via the tid2eid
        # table, NOT of the gate logits. The learned softmax+topk path below
        # would predict the *wrong* experts for these layers, so look the
        # table up directly — perfect prediction, no matmul needed.
        # See md_analysis/2026-0711-1430-ds-v4前三层的topk计算规则.md §7.
        next_layer = self.moe_layers[next_idx]
        tid2eid = getattr(getattr(next_layer, "gate", None), "tid2eid", None)
        if tid2eid is not None:
            input_ids = get_forward_context().input_ids
            if input_ids is None:
                return None
            # n rows, was input_ids[:1]. min() against both the hidden
            # rows and the context's id count: they agree on the decode path
            n_tok = min(token_limit, hidden_states.shape[0], input_ids.shape[0])
            if n_tok < 1:
                return None
            # [n_tok] on the tid2eid device -> index_select -> [n_tok, topk] int32.
            tok_ids = input_ids[:n_tok].to(tid2eid.device).long()
            topk_ids = tid2eid.index_select(0, tok_ids)
            # Selection does not depend on affinity for hash layers, so the
            # router weight is meaningless; uniform placeholders keep the
            # [n_tok, topk] shape the caller expects. NOTE this leaves every hash
            # candidate score-tied, so the single-card ranking in _update_weights
            # falls back to insertion order for these layers — harmless, since
            # tid2eid prediction is exact and any miss is equally worth fetching.
            topk_weights = torch.full(
                (n_tok, self.topk),
                1.0 / self.topk,
                dtype=torch.float32,
                device=topk_ids.device,
            )
            return topk_weights, topk_ids

        # Previous behavior: Predict from the first token only — one representative token's
        # experts is enough for prefetch; others are handled reactively by
        # update_weights(). prefetch_topk (= min(topk, expert_prefetch_num))
        # caps how many experts are prefetched per layer — single-card uses 1
        # (cheap, conservative); raise expert_prefetch_num for more coverage.
        # New behavior TO BE CHECKED: first token may not be enough for MTP
        # Changed to n rows, was hidden_states[:1]. The [:1] was an identity slice
        # when written — without speculative decoding and at MAX_NUM_SEQS=1 the
        # decode path carries exactly one token — and only became a one-in-N
        # sample when MTP raised the forward to 1 + num_speculative_tokens rows.
        # Rows always fit the pinned staging buffers, which are
        # [offload_threshold, topk], because a prefetch is only triggered when
        # num_tokens <= offload_threshold.
        # Shape is fixed per captured graph, so this stays capture-safe.
        # On-device prediction: [n_tok, hidden_dim] x [n_experts, hidden_dim]
        n_tok = min(token_limit, hidden_states.shape[0])
        router_logits = F.linear(hidden_states[:n_tok].float(), gate_w)
        probs = router_logits.softmax(dim=-1)
        topk_weights, topk_ids = probs.topk(self.topk, dim=-1)
        return topk_weights, topk_ids

    def _cpu_device_prefetch_required(self) -> bool:
        cpu = getattr(self.offload_config, "cpu_moe", None)
        return bool(
            getattr(cpu, "enabled", False)
            and getattr(cpu, "transfer_scheduler", "cpu") == "npu"
            and getattr(cpu, "transfer_policy", "") == "load_balance"
            and getattr(cpu, "weight_format", "") == "gguf"
            and self.ep_size == 1
            and not self.native_mxfp4_enabled
        )

    def trigger_next_layer_prefetch(self, layer, hidden_states: torch.Tensor | None = None) -> None:
        """Trigger next-layer expert prefetch after the GMM kernel submits.

        Graph-compatible (mirrors the reactive update_weights path — NO stream
        switch, which would break NPU capture_end): record ready_to_load_event
        on the compute stream, then _launch_host_func registers the prefetch as
        a host callback (re-run every replay). The callback runs the planner+H2D
        inner (load_stream inside gives overlap with subsequent compute) and
        records load_done_event for the next layer's reactive to stream-join.
        Eager mode keeps the prefetch-stream overlap path.

        The fork/callback/write-back/record block lives in _dispatch_prefetch,
        which both this driver and a trained predictor end in. Nothing below
        may reference topk_ids_h / next_layer / mc2_mask_h: those are elements
        of the tuple _stage_predicted_topk returns, and they are unpacked
        inside _dispatch_prefetch.
        """
        npu_buffers = getattr(self.offload_config, "exclusive_npu_buffer_ratio", 0) > 0
        if getattr(self.offload_config, "exclusive_host_prefetch_enabled", False) or npu_buffers:
            if self.offload_config.exclusive_host_prefetch_d2h or npu_buffers:
                self._trigger_exclusive_host_prefetch(layer, hidden_states)
            return
        if not self.offload_config.expert_prefetch_enabled:
            return
        if not getattr(getattr(self.offload_config, "cpu_moe", None), "enabled", False):
            return
        if self._skip_prefill:
            return
        try:
            layer_idx = self.moe_layers.index(layer)
        except ValueError:
            return
        # Arbitrate by TARGET COVERAGE, not by hash membership. This driver
        # keeps every target the trained head does not own: the hash-routed
        # layers (tid2eid is exact and free) and, for a layer-shifted method
        # like mode2_prevhfr, the first covered MoE layer, whose predecessor was
        # zero-filled during training. The two target sets stay disjoint, so
        # _prefetch_layer_npu_event never collides.
        if self.expert_predictor is not None and self.expert_predictor.covers(layer_idx + 1):
            return

        predicted = self.predict_next_layer_experts_npu(layer_idx, hidden_states)
        if predicted is None:
            return
        if self._dispatch_device_prefetch(layer_idx + 1, predicted):
            return
        if self._cpu_device_prefetch_required():
            # In the CPU-enabled NPU-scheduler configuration, do not silently
            # fall back to the Python planner. The real top-k path still
            # performs normal reactive loading if a prediction is unavailable.
            logger.warning_once(
                "[PREFETCH-DEVICE] candidate unavailable; keeping this step "
                "reactive instead of entering the host planner"
            )
            return

        # Initialize the next hybrid transfer before staging its LRC snapshot.
        # Otherwise the first captured graph could read a buffer that only
        # appears later while capturing the next layer.
        from vllm_ascend.expert_offload.hybrid_executor import get_hybrid_expert_executor
        current_executor = get_hybrid_expert_executor(layer)
        if current_executor is not None and getattr(current_executor._weight_transfer, "device_owned", False):
            logger.info_once("[HYBRID-STACK] next-layer prefetch enabled with shared device LRC snapshot")
            next_idx = layer_idx + 1
            if next_idx < len(self.moe_layers):
                next_layer = self.moe_layers[next_idx]
                next_executor = get_hybrid_expert_executor(next_layer)
                if next_executor is not None and next_executor._weight_transfer is None:
                    from vllm_ascend.expert_offload.device_transfer import DeviceExpertTransfer
                    next_executor._weight_transfer = DeviceExpertTransfer(self, next_layer)
        staged = self._stage_predicted_topk(layer_idx, hidden_states, predicted=predicted)
        if staged is None:
            return

        # Share the device-owned LRC ranking with host prefetch before its
        # ready event. Both transfer paths then evict using the same history.
        next_idx = staged[5]
        snapshots = getattr(self, "_hybrid_lrc_hotness_h", {})
        if next_idx in snapshots:
            for transfer in getattr(self, "_device_expert_transfers", ()):
                if transfer.layer_idx == next_idx and getattr(transfer.policy, "lrc", None) is not None:
                    lrc = transfer.policy.lrc
                    snapshots[next_idx].copy_(torch.stack((lrc.hotness(), lrc.last_used)),
                                               non_blocking=_EXTRA_CTX.capturing)
                    break
        ready_to_load_event = torch_npu.npu.Event()
        torch_npu.npu.current_stream().record_event(ready_to_load_event)
        self._dispatch_prefetch(staged, ready_to_load_event)

    def _init_device_prefetch(self) -> None:
        """Build optional device-only plans after weights and hot preload settle."""
        if not self.offload_config.expert_prefetch_enabled:
            return
        # The device-owned prefetch table is only part of the CPU-MoE path.
        # With CPU MoE disabled the original pure-NPU route remains untouched.
        if not getattr(getattr(self.offload_config, "cpu_moe", None), "enabled", False):
            return
        from vllm_ascend.expert_offload.device_prefetch import DevicePrefetchCandidate

        for target_idx, layer in enumerate(self.moe_layers[1:], start=1):
            candidate = DevicePrefetchCandidate.try_create(self, layer)
            if candidate is not None:
                self._device_prefetch_candidates[target_idx] = candidate
        if self._device_prefetch_candidates:
            # This is initialization only, never a replay-time/event callback
            # edge. Complete pointer-table uploads before any graph is captured.
            ready = torch_npu.npu.Event()
            torch_npu.npu.current_stream().record_event(ready)
            ready.synchronize()
            self._device_prefetch_init_ready = ready
            logger.info("[PREFETCH-DEVICE] armed %d target layers; NPU LRC selection feeds native poll/Event copy_ worker",
                        len(self._device_prefetch_candidates))

    def observe_device_prefetch_route(self, layer_idx, topk_ids, topk_weights=None) -> None:
        """Feed real route observations into the device-owned LRC table."""
        candidate = getattr(self, "_device_prefetch_candidates", {}).get(layer_idx)
        if candidate is not None:
            candidate.observe_actual(topk_ids, topk_weights)

    def _refresh_device_prefetch_priority(self, layer_idx) -> None:
        candidate = getattr(self, "_device_prefetch_candidates", {}).get(layer_idx)
        if candidate is None:
            return
        # Device-owned candidates update LRC from the NPU route tensor. Keep
        # this host callback as a compatibility no-op for old host paths.
        if hasattr(candidate, "observe_actual"):
            return
        # update_weights already joined this target's prefetch before staging
        # routing/map D2H and invoking this callback. Its old priority readers
        # are retired. Queue the stable-address refresh on the current load
        # stream; _update_weights' existing tail synchronize gates the compute
        # stream and therefore every subsequent prefetch-ready record.
        # ACL callback threads have neither forward context nor InferenceMode.
        with torch.inference_mode():
            candidate.refresh_priority_from_host()

    def _dispatch_device_prefetch(self, next_idx, predicted) -> bool:
        candidate = getattr(self, "_device_prefetch_candidates", {}).get(next_idx)
        if candidate is None:
            return False
        weights, ids = predicted
        compute_stream = torch_npu.npu.current_stream()
        capturing = bool(_EXTRA_CTX.capturing)
        ready = torch_npu.npu.Event()
        compute_stream.record_event(ready)
        # Prediction outputs were allocated on compute_stream but are consumed
        # asynchronously on the side stream. Protect their allocator lifetime.
        ids.record_stream(self._prefetch_stream)
        if weights is not None:
            weights.record_stream(self._prefetch_stream)
        with torch_npu.npu.stream(self._prefetch_stream):
            self._prefetch_stream.wait_event(ready)
            candidate.enqueue(ids, weights)
            candidate.submit_event_copy(
                self._prefetch_stream,
                capturing=capturing,
                static_id=self._prefetch_trace.next_static_id(),
            )
            done = torch_npu.npu.Event()
            self._prefetch_stream.record_event(done)
        with self._prefetch_state_lock:
            self._prefetch_layer_npu_event[next_idx] = done
        if capturing:
            # Replay reuses captured addresses; Python does not run on replay.
            self._device_prefetch_graph_refs.append((ids, weights, ready, done))
        return True

    def _run_prefetch_callback(self, prefetch_fn, args, mapping_h, trace_layer=-1,
                               static_id=0, allow_async=False) -> None:
        """Run on the report thread without reading forward-context state.

        InferenceMode is thread-local and is not inherited by ACL callbacks.
        The installed torch-npu callback bridge does not release the GIL when
        a Python exception escapes. A failed upload can also have partially
        overwritten a resident slot, so terminate rather than reuse its map.
        """
        trace = None
        previous = None
        trace_started = False
        result = None
        context = getattr(self, "_prefetch_callback_context", None)
        if context is None:
            context = self._prefetch_callback_context = threading.local()
        previous_async = getattr(context, "allow_async", False)
        context.allow_async = bool(allow_async)
        def trace_mark(name):
            try:
                if trace is not None:
                    trace.mark(getattr(CpuPrefetchPhase, name))
            except BaseException:
                pass
        try:
            try:
                trace = getattr(self, "_prefetch_trace", None)
                if trace is not None:
                    previous = trace.begin_callback(trace_layer, static_id)
                    trace_started = True
            except BaseException:
                trace = None
            trace_mark("INFERENCE_ENTER")
            with torch.inference_mode():
                trace_mark("PLANNER_ENTER")
                result = prefetch_fn(args)
                trace_mark("PLANNER_RETURN")
            trace_mark("INFERENCE_EXIT")
        except BaseException:
            trace_mark("CALLBACK_ERROR")
            try:
                self._note_cb_failure("prefetch")
            except BaseException:
                pass
            os._exit(1)
        finally:
            context.allow_async = previous_async
            if trace_started:
                try:
                    trace.end_callback(previous)
                except BaseException:
                    pass
        return result

    def _dispatch_prefetch(self, staged, ready_event) -> None:
        """Fork the prefetch stream, plan+H2D, publish log2phy, record the join.

        The tail of trigger_next_layer_prefetch, extracted so every prefetch
        method ends in one execution path. The heuristic method stages on the
        compute stream and passes an event to fork behind; a trained predictor
        stages on the prefetch stream itself and passes ready_event=None for
        layer_delta=0 (same-stream FIFO already orders the callback), or the
        on-demand-done event for layer_delta=1.

        `staged` is exactly _stage_predicted_topk's return tuple.
        """
        (topk_ids_h, topk_weights_h, log2phy_h, log2phy_np, next_layer, next_idx, mc2_mask_h) = staged
        static_id = self._prefetch_trace.next_static_id()
        capturing = bool(_EXTRA_CTX.capturing)
        self._prefetch_trace.mark_static(CpuPrefetchPhase.STATIC_DISPATCH_BEGIN,
                                         next_idx, static_id, capturing)
        with torch_npu.npu.stream(self._prefetch_stream):
            if ready_event is not None:
                self._prefetch_stream.wait_event(ready_event)
            current_compute_stream = torch_npu.npu.current_stream()
            subscribed_compute_streams = get_subscribed_compute_streams()
            if (not capturing or self._cpu_prefetch_dispatcher is None) and current_compute_stream not in subscribed_compute_streams:
                torch_npu.npu._subscribe_report(current_compute_stream)
                subscribed_compute_streams.add(current_compute_stream)

            prefetch_fn, prefetch_args = self._build_prefetch_call(
                topk_ids_h, topk_weights_h, log2phy_h, log2phy_np, next_layer, next_idx, mc2_mask_h
            )
            nxt = next_idx

            def _prefetch_host_cb(_args, allow_async=False):
                return self._run_prefetch_callback(prefetch_fn, _args, log2phy_h,
                                                   trace_layer=nxt, static_id=static_id,
                                                   allow_async=allow_async)

            self._prefetch_trace.mark_static(CpuPrefetchPhase.STATIC_CALLBACK_ENQUEUE,
                                             nxt, static_id, capturing)
            if capturing:
                if self._cpu_prefetch_dispatcher is not None:
                    self._cpu_prefetch_dispatcher.record_submission(
                        stream=current_compute_stream,
                        callback=lambda: _prefetch_host_cb(prefetch_args, True),
                        layer=nxt,
                        static_id=static_id,
                    )
                else:
                    if self.enable_multi_card:
                        self._log_mc_debug_schedule(next_idx, is_prefetch=True)
                    torch_npu.npu._launch_host_func(current_compute_stream, _prefetch_host_cb, prefetch_args)
            else:
                _prefetch_host_cb(prefetch_args, False)

            self._prefetch_trace.mark_static(CpuPrefetchPhase.STATIC_MAP_PUBLISH_ENQUEUE,
                                             nxt, static_id, capturing)
            next_layer.log2phy.copy_(log2phy_h, non_blocking=capturing)
            # 记录一个传输流完成的事件，用于后续主流和它汇聚
            load_done_event = torch_npu.npu.Event()
            self._prefetch_stream.record_event(load_done_event)
            self._prefetch_trace.mark_static(CpuPrefetchPhase.STATIC_DONE_RECORD_ENQUEUE,
                                             nxt, static_id, capturing)
            with self._prefetch_state_lock:
                self._prefetch_layer_npu_event[nxt] = load_done_event

    def _stage_predicted_topk(self, layer_idx, hidden_states, predicted=None):
        """Resolve the next layer, predict its experts on-device, and D2H-stage
        them into pinned buffers. Returns (topk_ids_h, topk_weights_h, log2phy_h,
        log2phy_np, next_layer, next_idx), or None if prefetch isn't possible
        (last layer / missing gate weights / prediction failed)."""
        next_idx = layer_idx + 1
        # TO BE CHECKED: was `>= len(self.moe_layers) - 1`, which excluded the LAST MoE
        # layer from being prefetched for.
        if next_idx >= len(self.moe_layers):
            return None
        if predicted is None:
            predicted = self.predict_next_layer_experts_npu(layer_idx, hidden_states)
        if predicted is None:
            return None
        stage_static_id = self._prefetch_trace.next_static_id()
        stage_capturing = bool(_EXTRA_CTX.capturing)
        self._prefetch_trace.mark_static(CpuPrefetchPhase.STATIC_STAGING_BEGIN,
                                         next_idx, stage_static_id, stage_capturing)
        topk_weights, topk_ids = predicted
        next_layer = self.moe_layers[next_idx]
        num_tokens = topk_ids.size(0)
        # Prediction shape for this call. Derived per tensor rather than shared,
        # so the two branches cannot drift apart silently.
        # Changed to num_tokens is min(expert_prefetch_tokens, forward rows), no
        # longer always 1. The slice stays contiguous because k_ids == topk ==
        # the buffer's full width, and the rows fit because a prefetch only
        # triggers when num_tokens <= offload_threshold — exactly how these
        # buffers are sized. Multi-card needs nothing further: it bincounts these
        # rows into global_counts, so extra rows simply make the placement better
        # informed, with multiplicity carrying the weight.
        k_ids = topk_ids.size(1)
        topk_ids_h = self.topk_ids_h[:num_tokens, :k_ids]
        topk_ids_h.copy_(topk_ids.to(torch.int32), non_blocking=_EXTRA_CTX.capturing)
        # staged whenever the predictor produced weights, was gated on
        # the LRC policy plus a non-zero cache_router_weight. The single-card
        # load selection below now ranks candidates by router score across token
        # rows, so the scores are needed whatever the eviction policy is. This
        # copy was previously staged and never read on the single-card prefetch
        # path. _build_prefetch_call's multi-card branch builds a 7-tuple that
        # omits topk_weights_h entirely, so multi-card cannot observe this.
        topk_weights_h = None
        if topk_weights is not None:
            k_w = topk_weights.size(1)
            topk_weights_h = self.topk_weights_h[:num_tokens, :k_w]
            topk_weights_h.copy_(topk_weights.to(dtype=torch.float32), non_blocking=_EXTRA_CTX.capturing)
        log2phy_h = self._prefetch_log2phy_h
        log2phy_h.copy_(next_layer.log2phy, non_blocking=_EXTRA_CTX.capturing)
        # (multi-card): mirror the active-token mask for the rows we predicted from
        mc2_mask_h = None
        if self.enable_multi_card:
            mc2_mask = getattr(get_forward_context(), "mc2_mask", None)
            if mc2_mask is not None:
                mc2_mask_h = self.mc2_mask_h[:num_tokens]
                # int32, not bool: Ascend has no async bool D2H, and a sync here
                # would break graph capture. Same path topk_ids_h already uses.
                mc2_mask_h.copy_(mc2_mask[:num_tokens].to(torch.int32), non_blocking=_EXTRA_CTX.capturing)

        self._prefetch_trace.mark_static(CpuPrefetchPhase.STATIC_STAGING_END,
                                         next_idx, stage_static_id, stage_capturing)
        return (topk_ids_h, topk_weights_h, log2phy_h, self._prefetch_log2phy_np, next_layer, next_idx, mc2_mask_h)

    def _build_prefetch_call(
        self, topk_ids_h, topk_weights_h, log2phy_h, log2phy_np, next_layer, next_idx, mc2_mask_h=None
    ):
        """Pick the single-card vs multi-card planner+H2D inner and its args."""
        self._is_prefetch = True
        if self.enable_multi_card:
            per_rank_slots = self.offload_config.num_device_experts_for_rank(next_idx, self.ep_size)
            # (merge): pass the real mc2_mask, not None.
            args = (topk_ids_h, log2phy_h, next_layer, next_idx, per_rank_slots, True, mc2_mask_h)
            if getattr(self, "_debug", False):
                args += (_EXTRA_CTX.capturing,)
            return self._update_weights_multi_card, args
        # SINGLE-CARD. Unchanged
        return self._update_weights, (topk_ids_h, log2phy_np, next_layer, next_idx, topk_weights_h, self._is_prefetch)

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _record_cache_stats(
        self,
        layer_idx: int,
        hit_experts: set[int],
        miss_experts: set[int],
        needed: set[int],
        on_device: set[int],
    ):
        self.cache_calls[layer_idx] += 1
        self.cache_requests[layer_idx] += len(needed)
        self.cache_hits[layer_idx] += len(hit_experts)
        self.cache_misses[layer_idx] += len(miss_experts)

        interval = self.offload_config.cache_stats_log_interval
        if interval == 0 or self.cache_calls[layer_idx] % interval != 0:
            return

        requests = self.cache_requests[layer_idx]
        hit_rate = self.cache_hits[layer_idx] / requests if requests else 0.0
        policy_step = -1
        if self.cache_policy is not None:
            policy_step = self.cache_policy.layer_step(layer_idx)
        # (merge): the two sorted() calls sit here rather than at the top of the function.
        self.last_hit_experts[layer_idx] = sorted(hit_experts)
        self.last_miss_experts[layer_idx] = sorted(miss_experts)
        if self._debug:
            logger.info(
                "[EXPERT-OFFLOAD-CACHE] layer=%d cache_step=%d calls=%d policy_step=%d "
                "hit_rate=%.4f hits=%d misses=%d last_hit=%s last_miss=%s resident=%s",
                layer_idx,
                self.cache_calls[layer_idx],
                self.cache_calls[layer_idx],
                policy_step,
                hit_rate,
                self.cache_hits[layer_idx],
                self.cache_misses[layer_idx],
                self.last_hit_experts[layer_idx],
                self.last_miss_experts[layer_idx],
                sorted(on_device),
            )


_EXPERT_OFFLOAD_MANAGER: ExpertOffloadManager = None


def maybe_init_expert_offload_manager(vllm_config: VllmConfig):
    # if no need to init offload manager:
    #     return
    global _EXPERT_OFFLOAD_MANAGER
    if _EXPERT_OFFLOAD_MANAGER is None:
        _EXPERT_OFFLOAD_MANAGER = ExpertOffloadManager(vllm_config)


def has_expert_offload_manager():
    return _EXPERT_OFFLOAD_MANAGER is not None


def get_expert_offload_manager():
    assert _EXPERT_OFFLOAD_MANAGER is not None, "Expert Offload Manager is not initialized"
    return _EXPERT_OFFLOAD_MANAGER
