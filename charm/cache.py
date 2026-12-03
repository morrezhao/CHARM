"""Two representations of the same recursive KV cache."""

from dataclasses import dataclass, field
from typing import NamedTuple

import torch


class KV(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor


@dataclass
class ReferenceCache:
    """One list of per-layer KV pairs for each entry in the prefix or stack."""

    prefix: list[list[KV]]
    stack: list[list[KV]] = field(default_factory=list)

    def image_context(self):
        return self.prefix + self.stack

    def summary_context(self):
        return self.prefix + self.stack[-4:]

    def push(self, entry):
        self.stack.append(entry)

    def merge(self, entry):
        self.stack[-4:] = [entry]


@dataclass
class PackedCache:
    """Preallocated [batch, heads, slots, head_dim] buffers, one per layer."""

    layers: list[KV]

    @classmethod
    def from_prefix(cls, prefix: list[list[KV]], capacity: int):
        layers = []
        for (key, value), (class_key, class_value) in zip(*prefix):
            shape = (*key.shape[:2], capacity, key.shape[-1])
            layer = KV(key.new_empty(shape), value.new_empty(shape))
            layer.key[:, :, 0:1].copy_(key)
            layer.value[:, :, 0:1].copy_(value)
            layer.key[:, :, 1:2].copy_(class_key)
            layer.value[:, :, 1:2].copy_(class_value)
            layers.append(layer)
        return cls(layers)
