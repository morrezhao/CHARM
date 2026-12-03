"""Triton attention for the conditioning prefix and recursive cache updates."""

from __future__ import annotations

import math
import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _stack_cache_attention_fwd_kernel(
        q_ptr,
        mem_k_ptr,
        mem_v_ptr,
        cur_k_ptr,
        cur_v_ptr,
        out_ptr,
        MEM_CAP: tl.constexpr,
        MEM_LEN,
        CHILD_START,
        WRITE_SLOT,
        MEM_K_STRIDE_B: tl.constexpr,
        MEM_K_STRIDE_H: tl.constexpr,
        MEM_K_STRIDE_M: tl.constexpr,
        MEM_K_STRIDE_D: tl.constexpr,
        MEM_V_STRIDE_B: tl.constexpr,
        MEM_V_STRIDE_H: tl.constexpr,
        MEM_V_STRIDE_M: tl.constexpr,
        MEM_V_STRIDE_D: tl.constexpr,
        D: tl.constexpr,
        K_BLOCK: tl.constexpr,
        D_BLOCK: tl.constexpr,
        SCALE: tl.constexpr,
        STORE_KV: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        bh = b * tl.num_programs(1) + h
        offs_k = tl.arange(0, K_BLOCK)
        offs_d = tl.arange(0, D_BLOCK)
        d_mask = offs_d < D

        q = tl.load(q_ptr + bh * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        cur_k = tl.load(cur_k_ptr + bh * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        cur_v = tl.load(cur_v_ptr + bh * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)

        mem_ok = offs_k < MEM_LEN
        cur_ok = offs_k == MEM_LEN
        valid = mem_ok | cur_ok
        use_child_segment = CHILD_START >= 0
        mem_slots = tl.where(use_child_segment & (offs_k >= 2), CHILD_START + offs_k - 2, offs_k)
        mem_slot_ok = mem_slots < MEM_CAP

        mem_k = tl.load(
            mem_k_ptr
            + b * MEM_K_STRIDE_B
            + h * MEM_K_STRIDE_H
            + mem_slots[:, None] * MEM_K_STRIDE_M
            + offs_d[None, :] * MEM_K_STRIDE_D,
            mask=mem_slot_ok[:, None] & mem_ok[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        mem_scores = tl.sum(mem_k * q[None, :], axis=1) * SCALE
        cur_score = tl.sum(cur_k * q, axis=0) * SCALE
        scores = tl.where(mem_ok, mem_scores, tl.where(cur_ok, cur_score, -float("inf")))

        row_max = tl.max(scores, axis=0)
        probs = tl.exp(scores - row_max)
        probs = tl.where(valid, probs, 0.0)
        probs = probs / tl.sum(probs, axis=0)

        mem_v = tl.load(
            mem_v_ptr
            + b * MEM_V_STRIDE_B
            + h * MEM_V_STRIDE_H
            + mem_slots[:, None] * MEM_V_STRIDE_M
            + offs_d[None, :] * MEM_V_STRIDE_D,
            mask=mem_slot_ok[:, None] & mem_ok[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        values = tl.where(mem_ok[:, None], mem_v, cur_v[None, :])
        out = tl.sum(probs[:, None] * values, axis=0)
        tl.store(out_ptr + bh * D + offs_d, out, mask=d_mask)

        if STORE_KV:
            write_ok = (WRITE_SLOT >= 0) & (WRITE_SLOT < MEM_CAP)
            tl.store(
                mem_k_ptr
                + b * MEM_K_STRIDE_B
                + h * MEM_K_STRIDE_H
                + WRITE_SLOT * MEM_K_STRIDE_M
                + offs_d * MEM_K_STRIDE_D,
                cur_k,
                mask=write_ok & d_mask,
            )
            tl.store(
                mem_v_ptr
                + b * MEM_V_STRIDE_B
                + h * MEM_V_STRIDE_H
                + WRITE_SLOT * MEM_V_STRIDE_M
                + offs_d * MEM_V_STRIDE_D,
                cur_v,
                mask=write_ok & d_mask,
            )

    @triton.jit
    def _stack_cache_segment_attention_compact_fwd_kernel(
        q_ptr,
        mem_k_ptr,
        mem_v_ptr,
        cur_k_ptr,
        cur_v_ptr,
        stack_len_before,
        out_ptr,
        MEM_CAP: tl.constexpr,
        SEG_LEN: tl.constexpr,
        MEM_K_STRIDE_B: tl.constexpr,
        MEM_K_STRIDE_H: tl.constexpr,
        MEM_K_STRIDE_M: tl.constexpr,
        MEM_K_STRIDE_D: tl.constexpr,
        MEM_V_STRIDE_B: tl.constexpr,
        MEM_V_STRIDE_H: tl.constexpr,
        MEM_V_STRIDE_M: tl.constexpr,
        MEM_V_STRIDE_D: tl.constexpr,
        D: tl.constexpr,
        K_BLOCK: tl.constexpr,
        D_BLOCK: tl.constexpr,
        SCALE: tl.constexpr,
        STORE_KV: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        row = tl.program_id(2)
        heads = tl.num_programs(1)
        bh = b * heads + h

        slot = tl.arange(0, K_BLOCK)
        offs_d = tl.arange(0, D_BLOCK)
        d_mask = offs_d < D

        q = tl.load(
            q_ptr + (bh * SEG_LEN + row) * D + offs_d,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        # Compact RecQ visibility:
        #   raw row     : [prefix, current stack cover, raw self]
        #   summary row : [prefix, three old siblings, previous child, self]
        raw_mem_len = 2 + stack_len_before
        raw_mem_ok = slot < raw_mem_len
        raw_cur_ok = slot == raw_mem_len

        summary_stack_idx = stack_len_before - 3 * row
        child_start = 2 + summary_stack_idx
        summary_prefix_ok = slot < 2
        summary_child_ok = (slot >= 2) & (slot < 5)
        summary_cur_prev_ok = slot == 5
        summary_cur_self_ok = slot == 6
        summary_mem_ok = summary_prefix_ok | summary_child_ok
        summary_cur_ok = summary_cur_prev_ok | summary_cur_self_ok

        is_raw = row == 0
        mem_ok = tl.where(is_raw, raw_mem_ok, summary_mem_ok)
        cur_ok = tl.where(is_raw, raw_cur_ok, summary_cur_ok)
        mem_slot = tl.where(
            is_raw,
            slot,
            tl.where(summary_prefix_ok, slot, child_start + slot - 2),
        )
        cur_idx = tl.where(
            is_raw,
            0,
            tl.where(summary_cur_prev_ok, row - 1, row),
        )
        cur_idx_safe = tl.maximum(tl.minimum(cur_idx, SEG_LEN - 1), 0)
        valid = mem_ok | cur_ok

        mem_k = tl.load(
            mem_k_ptr
            + b * MEM_K_STRIDE_B
            + h * MEM_K_STRIDE_H
            + mem_slot[:, None] * MEM_K_STRIDE_M
            + offs_d[None, :] * MEM_K_STRIDE_D,
            mask=mem_ok[:, None] & (mem_slot[:, None] < MEM_CAP) & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        cur_k = tl.load(
            cur_k_ptr + (bh * SEG_LEN + cur_idx_safe[:, None]) * D + offs_d[None, :],
            mask=cur_ok[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        key = tl.where(mem_ok[:, None], mem_k, cur_k)
        scores = tl.sum(key * q[None, :], axis=1) * SCALE
        scores = tl.where(valid, scores, -float("inf"))

        row_max = tl.max(scores, axis=0)
        probs = tl.exp(scores - row_max)
        probs = tl.where(valid, probs, 0.0)
        probs = probs / tl.sum(probs, axis=0)

        mem_v = tl.load(
            mem_v_ptr
            + b * MEM_V_STRIDE_B
            + h * MEM_V_STRIDE_H
            + mem_slot[:, None] * MEM_V_STRIDE_M
            + offs_d[None, :] * MEM_V_STRIDE_D,
            mask=mem_ok[:, None] & (mem_slot[:, None] < MEM_CAP) & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        cur_v = tl.load(
            cur_v_ptr + (bh * SEG_LEN + cur_idx_safe[:, None]) * D + offs_d[None, :],
            mask=cur_ok[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        value = tl.where(mem_ok[:, None], mem_v, cur_v)
        out = tl.sum(probs[:, None] * value, axis=0)
        tl.store(out_ptr + (bh * SEG_LEN + row) * D + offs_d, out, mask=d_mask)

        if STORE_KV:
            # Fused write-back is only allowed when there is no merge.
            write_slot = raw_mem_len
            write_ok = (write_slot >= 0) & (write_slot < MEM_CAP)
            row_k = tl.load(
                cur_k_ptr + (bh * SEG_LEN + row) * D + offs_d,
                mask=d_mask,
                other=0.0,
            )
            row_v = tl.load(
                cur_v_ptr + (bh * SEG_LEN + row) * D + offs_d,
                mask=d_mask,
                other=0.0,
            )
            tl.store(
                mem_k_ptr
                + b * MEM_K_STRIDE_B
                + h * MEM_K_STRIDE_H
                + write_slot * MEM_K_STRIDE_M
                + offs_d * MEM_K_STRIDE_D,
                row_k,
                mask=write_ok & d_mask,
            )
            tl.store(
                mem_v_ptr
                + b * MEM_V_STRIDE_B
                + h * MEM_V_STRIDE_H
                + write_slot * MEM_V_STRIDE_M
                + offs_d * MEM_V_STRIDE_D,
                row_v,
                mask=write_ok & d_mask,
            )

def _empty_memory_like(cur: torch.Tensor) -> torch.Tensor:
    bsz, heads, _, dim = cur.shape
    return cur.new_empty((bsz, heads, 0, dim))


def stack_cache_attention(
    q: torch.Tensor,
    mem_k: Optional[torch.Tensor],
    mem_v: Optional[torch.Tensor],
    cur_k: torch.Tensor,
    cur_v: torch.Tensor,
    mem_len: Optional[int] = None,
    child_start: Optional[int] = None,
    write_back: bool = False,
    write_slot: Optional[int] = None,
) -> torch.Tensor:
    """Single-query stack-cache attention for compressed autoregressive sampling.

    Shapes:
      q/cur_k/cur_v: [B, H, 1, D]
      mem_k/mem_v:   [B, H, M, D] or None

    The query attends to all memory entries and its current self key. This is the
    exact primitive needed by the stack sampler after the caller has selected the
    visible compressed-stack cover. It intentionally has no backward pass because
    it is only used during generation.
    """

    if triton is None:
        raise RuntimeError("Triton is not available for stack-cache attention.")
    if q.ndim != 4 or cur_k.ndim != 4 or cur_v.ndim != 4:
        raise ValueError("q, cur_k, and cur_v must have shape [B, H, 1, D].")
    if q.shape[2] != 1 or cur_k.shape[2] != 1 or cur_v.shape[2] != 1:
        raise ValueError("stack_cache_attention supports exactly one query token.")
    if q.shape != cur_k.shape or q.shape != cur_v.shape:
        raise ValueError(f"q/cur_k/cur_v shape mismatch: {q.shape}, {cur_k.shape}, {cur_v.shape}.")

    if mem_k is None:
        mem_k = _empty_memory_like(cur_k)
    if mem_v is None:
        mem_v = _empty_memory_like(cur_v)
    if mem_k.shape != mem_v.shape:
        raise ValueError(f"mem_k/mem_v shape mismatch: {mem_k.shape}, {mem_v.shape}.")
    if mem_k.shape[:2] != q.shape[:2] or mem_k.shape[3] != q.shape[3]:
        raise ValueError(f"memory shape {mem_k.shape} is incompatible with query shape {q.shape}.")

    q = q.contiguous()
    cur_k = cur_k.contiguous()
    cur_v = cur_v.contiguous()

    bsz, heads, _, dim = q.shape
    mem_cap = int(mem_k.shape[2])
    mem_len = mem_cap if mem_len is None else int(mem_len)
    if mem_len < 0 or mem_len > mem_cap:
        raise ValueError(f"mem_len={mem_len} is outside memory capacity {mem_cap}.")
    child_start = -1 if child_start is None else int(child_start)
    write_slot = -1 if write_slot is None else int(write_slot)
    if child_start >= 0:
        if mem_len < 6:
            raise ValueError("segmented child cache expects at least cls/cond plus four child entries.")
        if child_start < 2 or child_start + 4 > mem_cap:
            raise ValueError(f"child_start={child_start} is outside memory capacity {mem_cap}.")
    total_len = mem_len + 1
    # Recursive FAR generation has a tiny fixed-capacity active stack.  Keeping
    # the Triton block size tied to that capacity avoids many graph/compiler
    # variants while adding negligible work for these small memories.
    fixed_block_max_cap = int(os.environ.get("FAR_STACK_CACHE_FIXED_BLOCK_MAX_CAP", "64"))
    if mem_cap <= fixed_block_max_cap and os.environ.get("FAR_STACK_CACHE_DYNAMIC_BLOCK", "0") != "1":
        k_block = triton.next_power_of_2(mem_cap + 1)
    else:
        k_block = triton.next_power_of_2(total_len)
    d_block = triton.next_power_of_2(dim)
    out = torch.empty_like(q)
    grid = (bsz, heads)
    _stack_cache_attention_fwd_kernel[grid](
        q,
        mem_k,
        mem_v,
        cur_k,
        cur_v,
        out,
        mem_cap,
        mem_len,
        child_start,
        write_slot,
        mem_k.stride(0),
        mem_k.stride(1),
        mem_k.stride(2),
        mem_k.stride(3),
        mem_v.stride(0),
        mem_v.stride(1),
        mem_v.stride(2),
        mem_v.stride(3),
        dim,
        k_block,
        d_block,
        1.0 / math.sqrt(dim),
        bool(write_back),
        num_warps=1,
    )
    return out


def stack_cache_segment_attention_compact(
    q: torch.Tensor,
    mem_k: torch.Tensor,
    mem_v: torch.Tensor,
    cur_k: torch.Tensor,
    cur_v: torch.Tensor,
    stack_len_before: int,
    write_back: bool = False,
) -> torch.Tensor:
    """Attend for an image token followed by zero or more summary tokens.

    Q, K and V have shape [batch, heads, 1 + merges, head_dim]. Cache slots
    0 and 1 hold CLS and class; the following slots hold the previous stack.
    Only an image-only segment can write back inside this kernel: a summary
    would overwrite a slot other query rows may still be reading.
    """

    if triton is None:
        raise RuntimeError("Triton is not available for stack-cache segment attention.")
    if q.ndim != 4 or cur_k.ndim != 4 or cur_v.ndim != 4:
        raise ValueError("q, cur_k, and cur_v must have shape [B, H, S, D].")
    if q.shape != cur_k.shape or q.shape != cur_v.shape:
        raise ValueError(f"q/cur_k/cur_v shape mismatch: {q.shape}, {cur_k.shape}, {cur_v.shape}.")
    if mem_k.shape != mem_v.shape:
        raise ValueError(f"mem_k/mem_v shape mismatch: {mem_k.shape}, {mem_v.shape}.")
    if mem_k.shape[:2] != q.shape[:2] or mem_k.shape[3] != q.shape[3]:
        raise ValueError(f"memory shape {mem_k.shape} is incompatible with query shape {q.shape}.")

    q = q.contiguous()
    cur_k = cur_k.contiguous()
    cur_v = cur_v.contiguous()

    bsz, heads, seg_len, dim = q.shape
    mem_cap = int(mem_k.shape[2])
    stack_len_before = int(stack_len_before)
    if stack_len_before < 0 or stack_len_before > mem_cap - 2:
        raise ValueError(f"stack_len_before={stack_len_before} is outside memory capacity {mem_cap}.")
    if seg_len < 1:
        raise ValueError(f"compact segment attention expects a non-empty segment, got {seg_len}.")
    if stack_len_before < 3 * (seg_len - 1):
        raise ValueError("The cache does not contain enough entries for this merge cascade.")
    if write_back and (seg_len != 1 or 2 + stack_len_before >= mem_cap):
        raise ValueError("Fused write-back needs an image-only segment and one free cache slot.")
    if os.environ.get("FAR_RECQ_COMPACT_FIXED_K_BLOCK", "0").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }:
        k_count = max(mem_cap + 1, 7 if seg_len > 1 else 1)
    else:
        k_count = max(2 + stack_len_before + 1, 7 if seg_len > 1 else 1)
    k_block = triton.next_power_of_2(k_count)
    d_block = triton.next_power_of_2(dim)
    out = torch.empty_like(q)
    grid = (bsz, heads, seg_len)
    num_warps_value = os.environ.get("FAR_L1_COMPACT_NUM_WARPS", "1").strip().lower()
    if num_warps_value == "auto":
        # Small compact covers are launch/bandwidth bound and prefer two
        # warps. Once the actual key block reaches 128, four warps are needed
        # to cover the head-dim/key reduction without serializing the raw row.
        num_warps = 2 if bsz >= 64 or k_block < 128 else 4
    else:
        num_warps = int(num_warps_value)
    if num_warps not in {1, 2, 4, 8}:
        raise ValueError(
            "FAR_L1_COMPACT_NUM_WARPS must be auto or one of 1, 2, 4, or 8, "
            f"got {num_warps_value}."
        )
    _stack_cache_segment_attention_compact_fwd_kernel[grid](
        q,
        mem_k,
        mem_v,
        cur_k,
        cur_v,
        stack_len_before,
        out,
        mem_cap,
        seg_len,
        mem_k.stride(0),
        mem_k.stride(1),
        mem_k.stride(2),
        mem_k.stride(3),
        mem_v.stride(0),
        mem_v.stride(1),
        mem_v.stride(2),
        mem_v.stride(3),
        dim,
        k_block,
        d_block,
        1.0 / math.sqrt(dim),
        bool(write_back),
        num_warps=num_warps,
    )
    return out


