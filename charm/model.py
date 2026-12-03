"""Class-conditional CHARM generation with recursive Hilbert compression.

Copyright (2024) Bytedance Ltd. and/or its affiliates (RAR-derived portions).
Licensed under the Apache License, Version 2.0; see licenses/.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from . import stack_cache_attention_triton as kernels
from ._transformer import Block, FinalLayer
from .cache import KV, PackedCache, ReferenceCache
from .hilbert import DecodeStep, Summary, decode_schedule, hilbert_order


@dataclass(frozen=True)
class ModelConfig:
    token_count: int
    width: int = 1408
    layers: int = 40
    heads: int = 16
    mlp_width: int = 6144
    backend: str = "sdpa"


@dataclass
class DecodeState:
    cache: ReferenceCache | PackedCache
    class_embedding: torch.Tensor  # [batch, 1, width]
    predictor: torch.Tensor
    predictor_condition: torch.Tensor
    summary_inputs: tuple[torch.Tensor, ...] = ()
    step: int = 0


class CHARM(nn.Module):
    """One checkpoint layout and two implementations of the same cache policy."""

    codebook_size = 1024
    num_classes = 1000

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.token_count < 4:
            raise ValueError("The Hilbert grid must contain at least four image tokens.")
        if config.heads < 1 or config.width % config.heads:
            raise ValueError("The Transformer width must be divisible by the number of heads.")
        if config.backend not in {"sdpa", "triton"}:
            raise ValueError(f"Unsupported backend: {config.backend}")
        self.config = config
        self.backend = config.backend
        self.image_order = hilbert_order(config.token_count)
        self.summary_levels = (config.token_count.bit_length() - 1) // 2 - 1
        self.schedule = decode_schedule(config.token_count, self.summary_levels)
        self.block_orders = tuple(
            hilbert_order(config.token_count // 4**level)
            for level in range(1, self.summary_levels + 1)
        )
        self.cache_capacity = 3 + max(step.stack_before for step in self.schedule)
        self.event_count = self.schedule[-1].event_position + self.schedule[-1].event_count
        inverse_order = sorted(range(config.token_count), key=self.image_order.__getitem__)
        self.register_buffer("raster_to_hilbert", torch.tensor(inverse_order, device="cpu"), persistent=False)

        # Keep the original parameter names and shapes for strict checkpoint loading.
        width = config.width
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.ModuleList(Block(width, config.heads, config.mlp_width) for _ in range(config.layers))
        self.embeddings = nn.Embedding(self.codebook_size + self.num_classes + 2, width)
        self.pos_embed = nn.Parameter(torch.zeros(1, config.token_count + 1024, width))
        self.target_aware_pos_embed = nn.Parameter(torch.zeros_like(self.pos_embed))
        self.timesteps_embeddings = nn.Parameter(torch.zeros(1, self.event_count + 100, width))
        self.compressed_summary_query = nn.Parameter(torch.zeros(1, 1, width))
        self.compressed_summary_block_pos_embed = nn.ParameterList(
            nn.Parameter(torch.zeros(1, len(order), width)) for order in self.block_orders
        )
        self.compressed_role_embed = nn.Embedding(2, width)
        self.compressed_level_embed = nn.Embedding(self.summary_levels + 1, width)
        self.adaln_before_head = FinalLayer(width)
        self.lm_head = nn.Linear(width, self.codebook_size)

    def begin_decode(self, class_ids: torch.Tensor, *, guidance: bool = False) -> DecodeState:
        """Process CLS and class, the two entries retained throughout generation."""
        labels = class_ids.reshape(-1) + self.codebook_size + 1
        if guidance:
            null_label = self.codebook_size + self.num_classes + 1
            labels = torch.cat((labels, torch.full_like(labels, null_label)))
        class_embedding = self.embeddings(labels).unsqueeze(1)
        cls = self.cls_token.expand(len(labels), -1, -1) + self.pos_embed[:, :1]

        cls_condition = self._condition(class_embedding, 0)
        _, cls_kv = self._decode_one(cls, cls_condition, [])
        class_condition = self._condition(class_embedding, 1)
        predictor, class_kv = self._decode_one(class_embedding + self.pos_embed[:, 1:2], class_condition, [cls_kv])
        prefix = [cls_kv, class_kv]
        if self.backend == "triton":
            return DecodeState(
                PackedCache.from_prefix(prefix, self.cache_capacity),
                class_embedding, predictor, class_condition, self._summary_inputs(),
            )
        return DecodeState(ReferenceCache(prefix), class_embedding, predictor, class_condition)

    def next_logits(self, state: DecodeState) -> torch.Tensor:
        """Predict the next image token from the most recently processed event."""
        cell = self.image_order[state.step]
        condition = state.predictor_condition + self.target_aware_pos_embed[:, 2 + cell:3 + cell]
        return self.lm_head(self.adaln_before_head(state.predictor, condition)[:, 0])

    def append_image_token(self, state: DecodeState, ids: torch.Tensor) -> None:
        """Add the sampled image token and replace each group of four completed entries."""
        step = self.schedule[state.step]
        cell = self.image_order[state.step]
        image_input = self.embeddings(ids.reshape(-1, 1)) + self.pos_embed[:, 2 + cell:3 + cell]
        image_input = image_input + self.compressed_role_embed.weight[0]
        image_input = image_input + self.compressed_level_embed.weight[0]

        if isinstance(state.cache, PackedCache):
            self._decode_segment(state, state.cache, step, image_input)
        else:
            self._update_reference_cache(state, state.cache, step, image_input)
        state.step += 1

    @torch.inference_mode()
    def generate(self, class_ids, guidance_scale, randomize_temperature, guidance_scale_pow):
        """Sample every image token and return the completed grid in raster order."""
        # The original inference path drew a zero-dropout mask for these labels.
        # Keep that RNG draw so the same seed starts sampling at the same point.
        torch.rand_like(class_ids, dtype=torch.float32)
        guided = guidance_scale != 0
        state = self.begin_decode(class_ids, guidance=guided)
        count = self.config.token_count
        tokens = class_ids.new_empty((class_ids.numel(), count))
        for step in range(count):
            logits = self.next_logits(state)
            if guided:
                conditional, unconditional = logits.chunk(2, dim=0)
                progress = 0.5 * (1 - math.cos(math.pi * (step / count) ** guidance_scale_pow))
                scale = 1 + (guidance_scale - 1) * progress
                logits = conditional.sub(unconditional).mul_(scale).add_(unconditional)
            if randomize_temperature != 1.0:
                logits.div_(randomize_temperature)
            ids = torch.multinomial(logits.softmax(dim=-1), 1)
            tokens[:, step:step + 1].copy_(ids)
            self.append_image_token(state, ids.repeat(2, 1) if guided else ids)
        return tokens.index_select(1, self.raster_to_hilbert)

    def _condition(self, class_embedding, position, count=1):
        return class_embedding + self.timesteps_embeddings[:, position:position + count]

    def _summary_input(self, summary: Summary, batch_size: int) -> torch.Tensor:
        level = summary.level
        cell = self.block_orders[level - 1][summary.block_index]
        position = self.compressed_summary_block_pos_embed[level - 1][:, cell:cell + 1]
        token = self.compressed_summary_query + position
        token = token + self.compressed_role_embed.weight[1]
        return (token + self.compressed_level_embed.weight[level]).expand(batch_size, -1, -1)

    def _summary_inputs(self) -> tuple[torch.Tensor, ...]:
        # Precompute the packed backend's embeddings in Hilbert order.
        inputs = []
        for i, order in enumerate(self.block_orders):
            positions = self.compressed_summary_block_pos_embed[i][:, list(order)]
            bias = positions + self.compressed_role_embed.weight[1]
            bias = bias + self.compressed_level_embed.weight[i + 1]
            inputs.append(self.compressed_summary_query + bias)
        return tuple(inputs)

    def _update_reference_cache(self, state: DecodeState, cache: ReferenceCache, step: DecodeStep, image_input):
        condition = self._condition(state.class_embedding, step.event_position)
        hidden, image_kv = self._decode_one(image_input, condition, cache.image_context())
        cache.push(image_kv)

        for offset, summary in enumerate(step.summaries, start=1):
            token = self._summary_input(summary, image_input.shape[0])
            condition = self._condition(state.class_embedding, step.event_position + offset)
            hidden, summary_kv = self._decode_one(token, condition, cache.summary_context())
            cache.merge(summary_kv)

        state.predictor = hidden
        state.predictor_condition = condition

    def _decode_one(self, x, condition, visible: list[list[KV]]):
        entries = []
        for i, block in enumerate(self.blocks):
            x, current = block(x, condition, partial(self._attend_one, visible, i))
            entries.append(current)
        return x, entries

    def _attend_one(self, visible, layer_index, q, current: KV):
        if not visible and self.backend == "sdpa":
            return F.scaled_dot_product_attention(q, current.key, current.value)
        keys = [entry[layer_index].key for entry in visible]
        values = [entry[layer_index].value for entry in visible]
        if self.backend == "triton":
            return kernels.stack_cache_attention(
                q, torch.cat(keys, dim=2) if keys else None,
                torch.cat(values, dim=2) if values else None, current.key, current.value,
            )
        keys.append(current.key)
        values.append(current.value)
        return F.scaled_dot_product_attention(q, torch.cat(keys, dim=2), torch.cat(values, dim=2))

    def _decode_segment(self, state: DecodeState, cache: PackedCache, step: DecodeStep, image_input):
        # A segment is one image token followed by all summaries it triggers.
        # Each row's attention uses only the old cache and this layer's segment KVs.
        events = [image_input]
        batch_size = image_input.shape[0]
        for summary in step.summaries:
            summary_input = state.summary_inputs[summary.level - 1][:, summary.block_index:summary.block_index + 1]
            events.append(summary_input.expand(batch_size, -1, -1))
        x = torch.cat(events, dim=1) if step.summaries else image_input
        condition = self._condition(state.class_embedding, step.event_position, step.event_count)
        for block, layer_cache in zip(self.blocks, cache.layers):
            x, current = block(x, condition, partial(_attend_segment, step, layer_cache))
            if step.summaries:
                # A merge overwrites an old slot. Write after every row has read it.
                slot = 2 + step.stack_after - 1
                layer_cache.key[:, :, slot:slot + 1].copy_(current.key[:, :, -1:])
                layer_cache.value[:, :, slot:slot + 1].copy_(current.value[:, :, -1:])
        state.predictor = x[:, -1:]
        state.predictor_condition = condition[:, -1:]


def _attend_segment(step: DecodeStep, cache: KV, q, current: KV):
    return kernels.stack_cache_segment_attention_compact(
        q, cache.key, cache.value, current.key, current.value, step.stack_before,
        write_back=not step.summaries,
    )
