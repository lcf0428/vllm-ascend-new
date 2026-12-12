"""Fixed Host allocations with exclusive Host/device expert ownership.

Independent of the accelerator runtime: callers supply ordered transfer
submission and completion operations. Each layout has one rotating spare bundle shared across layers.
Allocation happens before capture; swap never allocates weight storage.
"""

import threading
from collections import OrderedDict
from contextlib import suppress
from typing import NamedTuple


class ExclusiveSwap(NamedTuple):
    slot: int
    incoming: int
    victim: int
    source: dict
    destination: dict
    download: bool = True


class ExclusiveExpertPool:
    def __init__(self):
        self.host = {}
        self.resident = {}
        self.spares = {}
        self.layouts = {}
        self.failed = False
        self.lock = threading.RLock()
        # Redundant resident copies, valid in the caller's ordered DMA stream.
        # An early D2H can still be pending: never read payloads on the CPU.
        self._layer_shadows = {}
        self.shadow_experts_per_layer = 0
        self.shadow_free = {}
        self.shadow_targets = set()
        self.shadow_capacity_bytes = 0
        # Empty / speculative roles inside fixed device allocations. Physical
        # reuse is gated by the manager transfer queue, independently of roles.
        self.npu_buffer_limits = {}
        self.npu_slot_counts = {}
        self.npu_last_needed = {}
        self.npu_buffers = {}
        self.npu_pending_slots = set()
        self.npu_pending_downloads = set()
        self.npu_upload_fences = {}
        self.npu_download_fences = {}
        self.npu_empty = {}
        self.npu_host_free = {}
        self.npu_host_capacity_bytes = 0
        self.npu_mapping_before = {}
        self.npu_buffer_stats = dict(
            predictions=0,
            prefetched=0,
            hits=0,
            reclaimed=0,
            zero_capacity=0,
            prefetch_d2h=0,
            h2d_bytes=0,
            d2h_bytes=0,
            refill_batches=0,
            refill_d2h=0,
            refill_cached=0,
        )
        self.shadow_stats = dict(
            predictions=0,
            candidates=0,
            backup_d2h=0,
            cache_hits=0,
            reactive_d2h=0,
            retained=0,
            evicted=0,
            backup_bytes=0,
            saved_bytes=0,
            reactive_bytes=0,
        )

    @property
    def shadows(self):
        """Snapshot of resident backups for diagnostics; hot paths stay per-layer."""
        with self.lock:
            return {(idx, eid): bundle for idx, entries in self._layer_shadows.items()
                    for eid, bundle in entries.items()}

    def configure_shadow_cache(self, experts_per_layer, allocate):
        """Reserve exactly N complete pinned expert bundles for every layer."""
        if type(experts_per_layer) is not int or experts_per_layer <= 0:
            raise ValueError("Host cache experts per layer must be a positive integer")
        with self.lock:
            if self.shadow_experts_per_layer:
                raise RuntimeError("Host shadow cache is already configured")
            templates = {}
            for (idx, _), bundle in self.host.items():
                templates.setdefault(idx, bundle)
            if not templates or set(templates) != set(self.layouts):
                raise ValueError("Add all layers before configuring the Host shadow cache")
            if any(sum(t.untyped_storage().nbytes() for t in template.values()) <= 0
                   for template in templates.values()):
                raise ValueError("Host shadow cache requires nonempty expert bundles")
            free = {idx: [allocate(template) for _ in range(experts_per_layer)]
                    for idx, template in templates.items()}
            capacity_bytes = sum(t.untyped_storage().nbytes()
                                 for bundles in free.values() for bundle in bundles for t in bundle.values())
            self.shadow_free = free
            self._layer_shadows = {idx: OrderedDict() for idx in templates}
            self.shadow_experts_per_layer = experts_per_layer
            self.shadow_capacity_bytes = capacity_bytes

    def configure_npu_buffers(self, ratio, allocate=None):
        """Bound empty buffers per layer and reserve fixed pinned Host spill."""
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError("NPU buffer ratio must be a number in [0, 1)")
        if not 0 <= ratio < 1:
            raise ValueError("NPU buffer ratio must be finite and in [0, 1)")
        with self.lock:
            if self.npu_buffer_limits:
                raise RuntimeError("NPU buffers are already configured")
            self.npu_slot_counts = {idx: sum(layer == idx for layer, _ in self.resident) for idx in self.layouts}
            self.npu_buffer_limits = {idx: int(slots * ratio) for idx, slots in self.npu_slot_counts.items()}
            if any(self.npu_buffer_limits.values()) and allocate is None:
                self.npu_buffer_limits = {}
                raise ValueError("NPU buffers require fixed Host spill allocations")
            templates = {idx: next(b for (layer, _), b in self.host.items() if layer == idx) for idx in self.layouts}
            self.npu_host_free = {
                idx: [allocate(templates[idx]) for _ in range(limit)] for idx, limit in self.npu_buffer_limits.items()
            }
            self.npu_host_capacity_bytes = sum(
                t.untyped_storage().nbytes()
                for bundles in self.npu_host_free.values()
                for bundle in bundles
                for t in bundle.values()
            )
            self.npu_empty = {idx: set() for idx in self.layouts}
            self.npu_last_needed = {idx: set() for idx in self.layouts}
            self.npu_buffers = {idx: {} for idx in self.layouts}

    def npu_buffer_capacity(self, layer_idx):
        """Demand always has all K slots; speculation only borrows its slack."""
        with self.lock:
            slots = self.npu_slot_counts.get(layer_idx, 0)
            return min(self.npu_buffer_limits.get(layer_idx, 0),
                       max(0, slots - len(self.npu_last_needed.get(layer_idx, ()))))

    def prefetch_npu_batch(self, layer_idx, loads, prepare, enqueue, synchronize):
        """Upload ONLY into empty buffers; retain Host sources until real demand.

        Empty slots can have pending refill D2H reads. The transfer queue must
        order their next H2D after those reads and after the Host source writer.
        No resident is evicted and no D2H is submitted by this operation.
        """
        with self.lock:
            if self.failed:
                raise RuntimeError("Exclusive expert pool is poisoned after a transfer failure")
            loads = list(loads)
            entries = self.npu_buffers.get(layer_idx, {})
            if len(entries) + len(loads) > self.npu_buffer_capacity(layer_idx):
                raise ValueError("NPU prefetch exceeds this layer's available buffer slots")
            if len({slot for slot, _ in loads}) != len(loads) or len({eid for _, eid in loads}) != len(loads):
                raise ValueError("Duplicate NPU buffer slot or expert")
            owners = {slot: eid for (idx, slot), eid in self.resident.items() if idx == layer_idx}
            if any(
                slot not in self.npu_empty[layer_idx] or eid in owners.values() or (layer_idx, eid) not in self.host
                for slot, eid in loads
            ):
                raise ValueError("NPU prefetch requires empty buffers and Host-owned experts")
            plan = tuple(ExclusiveSwap(slot, eid, -1, self.host[layer_idx, eid], {}, False) for slot, eid in loads)
            prepared = prepare(plan)
            try:
                if plan:
                    enqueue(prepared)
            except BaseException:
                self.failed = True
                with suppress(BaseException):
                    synchronize()
                raise
            self.npu_buffer_stats["predictions"] += 1
            if loads:
                self.npu_mapping_before.setdefault(layer_idx, owners)
                for slot, eid in loads:
                    self.npu_empty[layer_idx].remove(slot)
                    self.resident[layer_idx, slot] = eid
                    entries[slot] = eid
                    self.npu_pending_slots.add((layer_idx, slot))
                self.npu_buffer_stats["prefetched"] += len(loads)
                self.npu_buffer_stats["h2d_bytes"] += sum(
                    t.untyped_storage().nbytes() for step in plan for t in step.source.values()
                )
            return []

    def reconcile_npu_demand(self, layer_idx, replayed_owners, needed):
        """Promote hits in place; discard wrong predictions using retained Host copies."""
        with self.lock:
            if self.failed:
                raise RuntimeError("Exclusive expert pool is poisoned after a transfer failure")
            actual = {slot: eid for (idx, slot), eid in self.resident.items() if idx == layer_idx}
            before = self.npu_mapping_before.get(layer_idx)
            if replayed_owners != actual and replayed_owners != before:
                raise RuntimeError("Exclusive Host ownership disagrees with the replayed device mapping")
            needed = set(needed)
            must_wait = any(idx == layer_idx and actual.get(slot) in needed for idx, slot in self.npu_pending_slots)
            entries = self.npu_buffers[layer_idx]
            for slot, eid in entries.items():
                if eid in needed:
                    self.npu_host_free[layer_idx].append(self.host.pop((layer_idx, eid)))
                    self.npu_buffer_stats["hits"] += 1
                else:
                    del self.resident[layer_idx, slot]
                    del actual[slot]
                    self.npu_empty[layer_idx].add(slot)
                    self.npu_buffer_stats["reclaimed"] += 1
            entries.clear()
            self.npu_last_needed[layer_idx] = needed
            if self.npu_buffer_limits[layer_idx] and not self.npu_buffer_capacity(layer_idx):
                self.npu_buffer_stats["zero_capacity"] += 1
            self.npu_mapping_before.pop(layer_idx, None)
            return actual, must_wait

    def maintain_npu_buffers(self, layer_idx, victims, prepare, enqueue, synchronize, *, host_ready=None):
        """Refill empty slots AFTER real demand is known, asynchronously.

        Victims must be absent from current routing, so their D2H reads can
        overlap this layer's GMM. Separate transfer leases protect Host spill
        reuse and slot reuse; logical retirement does not imply DMA completion.
        """
        with self.lock:
            if self.failed:
                raise RuntimeError("Exclusive expert pool is poisoned after a transfer failure")
            available = (
                self.npu_buffer_capacity(layer_idx) - len(self.npu_empty[layer_idx]) - len(self.npu_buffers[layer_idx])
            )
            victims = list(dict.fromkeys(victims))
            if len(victims) > max(0, available):
                raise ValueError("NPU refill exceeds available buffer capacity")
            owners = {slot: eid for (idx, slot), eid in self.resident.items() if idx == layer_idx}
            slots = {eid: slot for slot, eid in owners.items()}
            protected = self.npu_last_needed[layer_idx] | set(self.npu_buffers[layer_idx].values())
            if any(eid not in slots or eid in protected for eid in victims):
                raise ValueError("NPU refill must protect current actual demand")
            free = list(self.npu_host_free[layer_idx])
            shadows = self._layer_shadows.get(layer_idx, OrderedDict()).copy()
            shadow_free = list(self.shadow_free.get(layer_idx, ()))
            plan, retired = [], []
            for eid in victims:
                if not free:
                    break
                ready = [i for i, buffer in enumerate(free) if host_ready is None or host_ready(buffer)]
                if not ready:
                    break
                buffer = free.pop(ready[-1])
                backup = shadows.pop(eid, None)
                if backup is not None:
                    shadow_free.append(buffer)
                    buffer = backup
                else:
                    plan.append((slots[eid], eid, buffer))
                retired.append((slots[eid], eid, buffer))
            prepared = prepare(tuple(plan))
            try:
                if plan:
                    enqueue(prepared)
            except BaseException:
                self.failed = True
                with suppress(BaseException):
                    synchronize()
                raise
            for slot, eid, buffer in retired:
                del self.resident[layer_idx, slot]
                self.host[layer_idx, eid] = buffer
                self.npu_empty[layer_idx].add(slot)
            self.npu_pending_downloads.update((layer_idx, slot) for slot, _, _ in plan)
            self.npu_host_free[layer_idx] = free
            if self.shadow_experts_per_layer:
                self._layer_shadows[layer_idx] = shadows
                self.shadow_free[layer_idx] = shadow_free
            self.shadow_targets.difference_update((layer_idx, eid) for _, eid, _ in retired)
            self.npu_buffer_stats["refill_batches"] += bool(retired)
            self.npu_buffer_stats["refill_d2h"] += len(plan)
            self.npu_buffer_stats["refill_cached"] += len(retired) - len(plan)
            self.npu_buffer_stats["d2h_bytes"] += sum(
                t.untyped_storage().nbytes() for _, _, bundle in plan for t in bundle.values()
            )
            return [(slot, eid) for slot, eid, _ in retired]

    def track_npu_dma(self, layer_idx, slot, fence, *, upload):
        """Fence identity is the generation of this slot's latest transfer."""
        with self.lock:
            pending = self.npu_pending_slots if upload else self.npu_pending_downloads
            fences = self.npu_upload_fences if upload else self.npu_download_fences
            key = (layer_idx, slot)
            pending.add(key)
            fences[key] = fence

    def retire_npu_dma(self):
        """Retire only completed generations; never clear unrelated transfers."""
        with self.lock:
            for pending, fences in ((self.npu_pending_slots, self.npu_upload_fences),
                                    (self.npu_pending_downloads, self.npu_download_fences)):
                for key, fence in tuple(fences.items()):
                    if fence.query() and fences.get(key) is fence:
                        del fences[key]
                        pending.discard(key)

    def complete_npu_dma(self):
        """Called only after ALL streams serving this pool successfully drain."""
        with self.lock:
            self.npu_pending_slots.clear()
            self.npu_pending_downloads.clear()
            self.npu_upload_fences.clear()
            self.npu_download_fences.clear()

    @staticmethod
    def _take_shadow_buffer(shadows, free, protected):
        if free:
            return free.pop()
        candidate = next((eid for eid in shadows if eid not in protected), None)
        return None if candidate is None else shadows.pop(candidate)

    def prefetch_backups(self, layer_idx, victims, early_d2h, prepare, enqueue):
        """Reserve victim backups without changing residency or waiting for DMA.

        All payload operations, including later reactive swaps, MUST use the
        same ordered stream. Pending backup ranges can therefore be reused
        only by subsequently queued operations, never by CPU writes.
        """
        with self.lock:
            if self.failed:
                raise RuntimeError("Exclusive expert pool is poisoned after a transfer failure")
            buffered = set(self.npu_buffers.get(layer_idx, {}).values())
            slots = {
                eid: slot for (idx, slot), eid in self.resident.items() if idx == layer_idx and eid not in buffered
            }
            victims = list(dict.fromkeys(eid for eid in victims if eid in slots))
            targets = set(victims)
            previous = self._layer_shadows.get(layer_idx, OrderedDict())
            shadows = previous.copy()
            free = list(self.shadow_free.get(layer_idx, ()))
            plan = []
            for eid in victims:
                key = eid
                if key in shadows:
                    shadows.move_to_end(key)
                elif early_d2h:
                    buffer = self._take_shadow_buffer(shadows, free, targets)
                    if buffer is not None:
                        shadows[key] = buffer
                        plan.append((slots[eid], eid, buffer))
            prepared = prepare(plan)
            try:
                if plan:
                    enqueue(prepared)
            except BaseException:
                self.failed = True
                raise
            self.shadow_stats["predictions"] += 1
            self.shadow_stats["candidates"] += len(victims)
            self.shadow_stats["backup_d2h"] += len(plan)
            self.shadow_stats["backup_bytes"] += sum(
                t.untyped_storage().nbytes() for _, _, b in plan for t in b.values()
            )
            self.shadow_stats["evicted"] += len(set(previous) - set(shadows))
            if self.shadow_experts_per_layer:
                self._layer_shadows[layer_idx] = shadows
                self.shadow_free[layer_idx] = free
            self.shadow_targets = {(layer_idx, eid) for eid in targets}

    @staticmethod
    def layout(bundle):
        # Strides distinguish equal-shaped logical views with different
        # physical quant layouts, so their rotating spares cannot be shared.
        return tuple((name, tuple(t.shape), t.dtype, t.untyped_storage().nbytes(),
                      tuple(t.stride()) if hasattr(t, "stride") else None)
                     for name, t in sorted(bundle.items()))

    def add_layer(self, layer_idx, bundles, mapping, allocate_spare=None):
        """Adopt Host-only bundles; resident entries may be None.

        allocate_spare creates one empty bundle per layout, never a resident
        weight backup. Dense bundles remain accepted for existing callers.
        """
        with self.lock:
            if self.shadow_experts_per_layer or self.npu_buffer_limits:
                raise RuntimeError("Cannot add layers after buffer configuration")
            if layer_idx in self.layouts:
                raise RuntimeError("Exclusive layer was already initialized")
            template = next(bundle for bundle in bundles if bundle is not None)
            layout = self.layout(template)
            if any(self.layout(bundle) != layout for bundle in bundles if bundle is not None):
                raise ValueError("Exclusive experts must have a uniform layout within a layer")
            slots = [slot for slot in mapping if slot >= 0]
            if len(mapping) != len(bundles) or sorted(slots) != list(range(len(slots))) or not slots:
                raise ValueError("Exclusive pool requires a complete, unique resident slot mapping")
            self.layouts[layer_idx] = layout
            if layout not in self.spares and allocate_spare is not None:
                self.spares[layout] = allocate_spare(template)
            for eid, (bundle, slot) in enumerate(zip(bundles, mapping)):
                if slot < 0:
                    if bundle is None:
                        raise ValueError("Nonresident expert is missing its Host bundle")
                    self.host[layer_idx, eid] = bundle
                else:
                    self.resident[layer_idx, slot] = eid
                    if layout not in self.spares:
                        if bundle is None:
                            raise ValueError("Sparse initialization requires an exchange-slot allocator")
                        self.spares[layout] = bundle

    def source(self, layer_idx, eid):
        with self.lock:
            if self.failed:
                raise RuntimeError("Exclusive expert pool is poisoned after a transfer failure")
            return self.host[layer_idx, eid]

    def swap_batch(
        self, layer_idx, loads, prepare, enqueue, synchronize, *, prefetch=False, drain=None, host_ready=None
    ):
        """Plan, enqueue in stream order, wait once, then publish ownership.

        Without a cached victim: D2H(slot_i -> spare_i), H2D(source_i -> slot_i).
        With a cached victim, only H2D is required; its Host copy is promoted.
        Without retention spare_(i+1) = source_i; retaining source_i instead
        consumes a free/redundant cache allocation as the next spare. A
        transfer queue orders each source's last read before its next overwrite.
        Ready spill allocations allow independent D2H destinations without new
        memory. Unique slots and initially Host-only IDs prevent intra-batch cycles.

        prepare(plan) must not enqueue device work. enqueue(prepared) must
        preserve this order for ALL fields and retain their backing storage.
        synchronize() must finish this batch's H2D and its D2H predecessors.
        drain(), if supplied, handles partial submission failures on ALL streams.
        The lock covers planning through completion, including other layers
        sharing the spare. Readers must not use Host sources concurrently.
        Empty slots consume only H2D and release their Host source as spill.
        Prefetch uses a separate H2D-only API and retains its Host sources.
        """
        with self.lock:
            if self.failed:
                raise RuntimeError("Exclusive expert pool is poisoned after a transfer failure")
            if prefetch:
                raise ValueError("Use prefetch_npu_batch for H2D-only empty buffers")
            loads = list(loads)
            if not loads:
                self.shadow_targets = {key for key in self.shadow_targets if key[0] != layer_idx}
                return []
            if len({slot for slot, _ in loads}) != len(loads):
                raise ValueError("Exclusive batch contains duplicate device slots")
            if len({eid for _, eid in loads}) != len(loads):
                raise ValueError("Exclusive batch contains duplicate incoming experts")
            resident_ids = {eid for (idx, _), eid in self.resident.items() if idx == layer_idx}
            if any(eid in resident_ids for _, eid in loads):
                raise ValueError("Exclusive exchanges require nonresident incoming experts")
            layout = self.layouts[layer_idx]
            spare = self.spares[layout]
            spill = list(self.npu_host_free.get(layer_idx, ()))
            available_spill = [b for b in spill if host_ready is None or host_ready(b)]
            used_spill, returned_spill = set(), []
            previous = self._layer_shadows.get(layer_idx, OrderedDict())
            shadows = previous.copy()
            free = list(self.shadow_free.get(layer_idx, ()))
            protected = {eid for idx, eid in self.shadow_targets if idx == layer_idx}
            protected.update(self.resident[layer_idx, slot] for slot, _ in loads if (layer_idx, slot) in self.resident)
            plan = []
            for slot, eid in loads:
                # Resolve every source against committed ownership BEFORE
                # submitting anything. Resident-to-resident moves are invalid.
                source = self.host[layer_idx, eid]
                victim = self.resident.get((layer_idx, slot), -1)
                if victim < 0:
                    if slot not in self.npu_empty.get(layer_idx, ()):
                        raise ValueError("Unknown exclusive device slot")
                    plan.append(ExclusiveSwap(slot, eid, -1, source, {}, False))
                    continue
                backup = shadows.pop(victim, None)
                if backup is not None:
                    # A pending backup D2H fences the slot's next H2D.
                    # Promote the victim copy; retain the source
                    # as the incoming resident's shadow, exchanging ownership.
                    plan.append(ExclusiveSwap(slot, eid, victim, source, backup, False))
                    shadows[eid] = source
                else:
                    destination = available_spill.pop() if available_spill else spare
                    independent = destination is not spare
                    if independent:
                        used_spill.add(id(destination))
                    plan.append(ExclusiveSwap(slot, eid, victim, source, destination))
                    replacement = self._take_shadow_buffer(shadows, free, protected)
                    if replacement is not None:
                        shadows[eid] = source
                    next_buffer = replacement if replacement is not None else source
                    if independent:
                        # Do not recycle a current H2D source within this plan.
                        returned_spill.append(next_buffer)
                    else:
                        spare = next_buffer
            prepared = prepare(tuple(plan))
            try:
                enqueue(prepared)
                synchronize()
                self.retire_npu_dma()
            except BaseException:
                self.failed = True
                # Submission can fail after earlier DMA was queued. Retire it
                # before unwinding descriptors; never publish a partial batch.
                with suppress(BaseException):
                    (drain or synchronize)()
                raise
            if layer_idx in self.npu_host_free:
                self.npu_host_free[layer_idx] = [b for b in spill if id(b) not in used_spill] + returned_spill
            for step in plan:
                if step.victim >= 0:
                    self.host[layer_idx, step.victim] = step.destination
                else:
                    self.npu_empty[layer_idx].remove(step.slot)
                    self.npu_host_free[layer_idx].append(step.source)
                del self.host[layer_idx, step.incoming]
                self.resident[layer_idx, step.slot] = step.incoming
                self.npu_buffers.get(layer_idx, {}).pop(step.slot, None)
            self.spares[layout] = spare
            hits = [step for step in plan if step.victim >= 0 and not step.download]
            self.shadow_stats["cache_hits"] += len(hits)
            self.shadow_stats["reactive_d2h"] += sum(step.download for step in plan)
            self.shadow_stats["reactive_bytes"] += sum(
                t.untyped_storage().nbytes() for step in plan if step.download for t in step.destination.values()
            )
            self.shadow_stats["retained"] += sum(step.incoming in shadows for step in plan)
            self.shadow_stats["saved_bytes"] += sum(
                t.untyped_storage().nbytes() for step in hits for t in step.destination.values()
            )
            consumed = {step.victim for step in plan}
            self.shadow_stats["evicted"] += len(set(previous) - set(shadows) - consumed)
            if self.shadow_experts_per_layer:
                self._layer_shadows[layer_idx] = shadows
                self.shadow_free[layer_idx] = free
            self.shadow_targets = {key for key in self.shadow_targets if key[0] != layer_idx}
            return [step.victim for step in plan]

    def swap(self, layer_idx, slot, incoming, download, upload):
        """Save victim, upload incoming, then atomically publish ownership.

        download(bundle) must finish D2H before returning; upload(bundle) must
        finish H2D before returning. A failure poisons the pool: callers must
        stop execution rather than publish a mapping for incomplete weights.
        """
        with self.lock:
            if self.shadow_capacity_bytes:
                raise RuntimeError("Use swap_batch when the Host shadow cache is configured")
            source = self.source(layer_idx, incoming)
            victim = self.resident[layer_idx, slot]
            layout = self.layouts[layer_idx]
            spare = self.spares[layout]
            try:
                download(spare)
                upload(source)
            except BaseException:
                self.failed = True
                raise
            self.host[layer_idx, victim] = spare
            del self.host[layer_idx, incoming]
            self.resident[layer_idx, slot] = incoming
            self.spares[layout] = source
            return victim
