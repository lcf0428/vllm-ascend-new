"""Byte-copy views for matching dense quantization layouts."""

import torch
import torch_npu

BASE_NPU_FORMATS = (0, 2)


def dense_quant_storage(tensor):
    """Return exactly this dense view's bytes, or None for gaps/overlaps.

    A transposed dense view is eligible. Storage offsets are in elements and
    must be converted to bytes, including for nonzero expert slots.
    """
    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
            or tensor.numel() == 0):
        return None
    if tensor.device.type == "npu" and torch_npu.get_npu_format(tensor) not in BASE_NPU_FORMATS:
        return None
    extent = 1
    for stride, length in sorted(zip(tensor.stride(), tensor.shape)):
        if length == 1:
            continue
        if stride != extent:
            return None
        extent *= length
    start = tensor.storage_offset() * tensor.element_size()
    size = extent * tensor.element_size()
    storage = tensor.untyped_storage()
    if start < 0 or start + size > storage.nbytes():
        return None
    return storage[start:start + size]


def quant_copy_views(source, destination):
    """Copy raw bytes only when logical and dense physical layouts match.

    Mismatched dtypes, shapes or strides retain the existing typed copy. This
    also leaves unsupported sparse/overlapping layouts on the original path.
    """
    if not isinstance(source, torch.Tensor) or not isinstance(destination, torch.Tensor):
        return source, destination
    if (source.layout != torch.strided or destination.layout != torch.strided
            or source.dtype != destination.dtype or source.shape != destination.shape
            or source.stride() != destination.stride()):
        return source, destination
    source_bytes = dense_quant_storage(source)
    destination_bytes = dense_quant_storage(destination)
    if source_bytes is None or destination_bytes is None:
        return source, destination
    return source_bytes, destination_bytes
