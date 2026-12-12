"""Immutable expert-copy descriptors keyed by physical Host and slot layouts."""

from collections import OrderedDict

from vllm_ascend.expert_offload.h2d_transfer import CopyDirection, H2DCopyTask
from vllm_ascend.expert_offload.quant_layout import quant_copy_views

EXCLUSIVE_COPY_TASK_VARIANTS = 4


class ExclusiveCopyTasks(tuple):
    """One immutable H2D batch with a lazily constructed D2H counterpart."""

    def __new__(cls, tasks):
        batch = super().__new__(cls, tasks)
        batch._reverse = None
        return batch

    def reverse_copy_tasks(self):
        if self._reverse is None:
            self._reverse = tuple(
                H2DCopyTask(
                    task.destination, task.source, task.nbytes,
                    name="exclusive-d2h-" + task.name, direction=CopyDirection.D2H,
                )
                for task in self
            )
        return self._reverse


class ExclusiveCopyDescriptorCache:
    """Cache layouts separately; bound batch pairs independently per slot.

    Entries own views, not payload snapshots. Outstanding transfer fences retain
    their original batch even after cache eviction or storage replacement.
    """

    def __init__(self, expert_weight, get_format):
        self.expert_weight = expert_weight
        self.get_format = get_format
        self.host_views = {}
        self.slot_views = {}
        self.tasks = {}

    def _signature(self, tensor, storage):
        if storage:
            return (id(tensor), tensor.data_ptr(), tensor.numel(), tensor.element_size(), tensor.device)
        return (
            id(tensor), tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.storage_offset(),
            tensor.dtype, tensor.device,
            self.get_format(tensor) if tensor.device.type == "npu" else None,
        )

    def build(self, manager, layer, layer_idx, slot, bundle):
        fields = ("w13", "w2") + tuple(
            name for name in bundle if name not in ("w13", "w2") and getattr(layer, name, None) is not None
        )
        owners = (
            self.expert_weight(layer, "w13_weight"), self.expert_weight(layer, "w2_weight"),
            *(getattr(layer, name) for name in fields[2:]),
        )
        sizes = (manager.w13_expert_size_bytes, manager.w2_expert_size_bytes)
        slot_key = (layer_idx, slot)
        signature = (fields, sizes, tuple(self._signature(t, i < 2) for i, t in enumerate(owners)))
        previous = self.slot_views.get(slot_key)
        if previous is None or previous[0] != signature:
            destinations = tuple(
                tensor.untyped_storage()[slot * sizes[i]:(slot + 1) * sizes[i]]
                if i < 2 else tensor.data[slot]
                for i, tensor in enumerate(owners)
            )
            labels = tuple(f"{name}[L{layer_idx},S{slot}]" for name in fields)
            previous = (signature, owners, destinations, labels)
            self.slot_views[slot_key] = previous
        _, _, destinations, labels = previous

        shapes = tuple(tensor.shape for tensor in destinations[2:])
        prepack = getattr(manager.offload_config, "exclusive_quant_layout_prepack_enabled", False)
        host_key = (id(bundle), fields, shapes, prepack)
        host_owners = tuple(bundle[name] for name in fields)
        host_signature = tuple(self._signature(t, i < 2) for i, t in enumerate(host_owners))
        # A reshape of a strided source can create a snapshot. Never reuse it.
        cacheable = all(
            tensor.is_contiguous() or (prepack and tensor.shape == shape)
            for tensor, shape in zip(host_owners[2:], shapes)
        )
        host = self.host_views.get(host_key)
        if host is None or host[0] != host_signature or not cacheable:
            sources = tuple(
                tensor.untyped_storage() if i < 2 else tensor.reshape(shapes[i - 2])
                for i, tensor in enumerate(host_owners)
            )
            lengths = sizes + tuple(t.numel() * t.element_size() for t in host_owners[2:])
            host = (host_signature, bundle, sources, lengths)
            self.host_views[host_key] = host
        _, _, sources, lengths = host

        variants = self.tasks.get(slot_key)
        if variants is None:
            variants = self.tasks[slot_key] = OrderedDict()
        pair = (id(sources), id(destinations))
        batch = variants.get(pair)
        if batch is None:
            tasks = []
            for index, (source, destination, nbytes, label) in enumerate(zip(sources, destinations, lengths, labels)):
                if prepack and index >= 2:
                    source, destination = quant_copy_views(source, destination)
                tasks.append(H2DCopyTask(source, destination, nbytes, name=label))
            batch = ExclusiveCopyTasks(tasks)
            # Identity keys must keep the tuple objects alive as well as their
            # individual views; replacement must never recycle a cached ID.
            batch.source_views = sources
            batch.destination_views = destinations
            variants[pair] = batch
            if len(variants) > EXCLUSIVE_COPY_TASK_VARIANTS:
                variants.popitem(last=False)
        else:
            variants.move_to_end(pair)
        return batch

    def clear(self):
        self.tasks.clear()
        self.host_views.clear()
        self.slot_views.clear()
