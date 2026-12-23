"""Deterministic replacement for collision-free expert accumulation on MPS."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class ExpertAccumulation(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        options = kwargs or {}
        if func != torch.ops.aten.index_add_.default:
            return func(*args, **options)
        target, dim, index, values = args[:4]
        if target.device.type != 'mps' or dim != 0 or options.get('alpha', 1) != 1:
            return func(*args, **options)
        if index.unique().numel() != index.numel():
            raise RuntimeError('The frozen expert route produced duplicate indices in one accumulation')
        result = target.index_select(0,index) + values
        return target.index_copy_(0,index,result)
