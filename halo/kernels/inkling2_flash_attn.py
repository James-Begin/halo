"""Fused Triton FlashAttention-2 for Inkling 2's relative position bias and folded softmax sinks, processing all batch
rows in one launch without contiguous input copies or atomic bias-gradient scatter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.triton_launch import cached_launch

_LOG2E = tl.constexpr(1.4426950408889634)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

# One tile shape per kernel, the fastest on H100 at Inkling-2-Mini's heads (24 query, 8 key-value, head_dim 128) over
# 1k-4k rows: the tiles fix the order each sum runs in, so the autotuner, which picks only warps and stages, never
# changes a launch's numbers. 64x32 tiles also fit head_dim 256.
_FWD_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
]

_BWD_DQ_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
]

_BWD_DKDV_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
]


def _empty_like_attn(tensor: torch.Tensor) -> torch.Tensor:
    """Allocate an uninitialized buffer matching ``tensor``'s shape, preserving ``[B, Q, H, D].transpose(1, 2)`` layout
    when present so backward transposes stay zero-copy."""
    b, h, q, d = tensor.shape
    if tensor.stride(3) == 1 and tensor.stride(1) == d and tensor.stride(2) == h * d:
        return torch.empty((b, q, h, d), device=tensor.device, dtype=tensor.dtype).transpose(1, 2)
    return torch.empty((b, h, q, d), device=tensor.device, dtype=tensor.dtype)


@triton.autotune(configs=_FWD_CONFIGS, key=["HEAD_DIM", "IS_SLIDING"])
@triton.jit
def _fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    pb_ptr,
    sink_ptr,
    out_ptr,
    lse_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_pbb,
    stride_pbh,
    stride_pbm,
    stride_sb,
    stride_sh,
    stride_sm,
    stride_ob,
    stride_om,
    stride_oh,
    stride_lb,
    stride_lh,
    sm_scale_log2,
    Q,
    rel_extent,
    sliding_window,
    NUM_HEADS: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Online softmax initialized at ``(m_i = sink * log2(e), l_i = 1, acc = 0)``, which folds Inkling 2's zero-value
    sink column exactly into the normalizer and avoids any post-attention rescaling kernel."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // NUM_HEADS).to(tl.int64)
    h = (pid_bh % NUM_HEADS).to(tl.int64)
    kv_h = h // GQA_GROUPS

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < Q
    d_mask = offs_d < HEAD_DIM

    q_base = q_ptr + b * stride_qb + h * stride_qh
    k_base = k_ptr + b * stride_kb + kv_h * stride_kh
    v_base = v_ptr + b * stride_vb + kv_h * stride_vh
    pb_base = pb_ptr + b * stride_pbb + h * stride_pbh

    q = tl.load(
        q_base + offs_m64[:, None] * stride_qm + offs_d[None, :], mask=m_mask[:, None] & d_mask[None, :], other=0.0
    )
    sink = tl.load(sink_ptr + b * stride_sb + h * stride_sh + offs_m64 * stride_sm, mask=m_mask, other=0.0).to(
        tl.float32
    )

    m_i = sink * _LOG2E
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    k_hi = tl.minimum(Q, q_start + BLOCK_M)
    if not IS_SLIDING:
        # Unmasked, bias-free far keys: every (q, k) here satisfies k < q and q - k >= rel_extent.
        far_limit = tl.maximum(0, q_start - rel_extent + 1)
        fast_hi = (far_limit // BLOCK_N) * BLOCK_N
        for k_curr in range(0, fast_hi, BLOCK_N):
            offs_n64 = (k_curr + tl.arange(0, BLOCK_N)).to(tl.int64)
            k = tl.load(k_base + offs_n64[:, None] * stride_kn + offs_d[None, :], mask=d_mask[None, :], other=0.0)
            v = tl.load(v_base + offs_n64[:, None] * stride_vn + offs_d[None, :], mask=d_mask[None, :], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tail_start = fast_hi
    else:
        tail_start = tl.maximum(0, q_start - sliding_window + 1)

    for k_curr in range(tail_start, k_hi, BLOCK_N):
        offs_n = k_curr + tl.arange(0, BLOCK_N)
        offs_n64 = offs_n.to(tl.int64)
        n_mask = offs_n < Q
        k = tl.load(
            k_base + offs_n64[:, None] * stride_kn + offs_d[None, :], mask=n_mask[:, None] & d_mask[None, :], other=0.0
        )
        v = tl.load(
            v_base + offs_n64[:, None] * stride_vn + offs_d[None, :], mask=n_mask[:, None] & d_mask[None, :], other=0.0
        )
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2

        dist = offs_m[:, None] - offs_n[None, :]
        valid = n_mask[None, :] & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < sliding_window)
        pb_valid = valid & m_mask[:, None] & (dist < rel_extent)
        safe_dist = tl.where(pb_valid, dist, 0)
        pb = tl.load(pb_base + offs_m64[:, None] * stride_pbm + safe_dist, mask=pb_valid, other=0.0).to(tl.float32)
        qk = tl.where(valid, qk + pb * _LOG2E, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    out = (acc / l_i[:, None]).to(out_ptr.dtype.element_ty)
    lse_log2 = m_i + tl.math.log2(l_i)

    out_ptrs = out_ptr + b * stride_ob + offs_m64[:, None] * stride_om + h * stride_oh + offs_d[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None] & d_mask[None, :])
    tl.store(lse_ptr + b * stride_lb + h * stride_lh + offs_m64, lse_log2, mask=m_mask)


@cached_launch
@triton.jit
def _bwd_preprocess_kernel(
    o_ptr,
    do_ptr,
    lse_ptr,
    sink_ptr,
    delta_ptr,
    dsink_ptr,
    stride_ob,
    stride_om,
    stride_oh,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_lb,
    stride_lh,
    stride_sb,
    stride_sh,
    stride_sm,
    stride_dsb,
    stride_dsh,
    stride_dsm,
    Q,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    WRITE_DSINK: tl.constexpr,
):
    """Compute ``D_q = <dO_q, O_q>`` and, in the same pass, ``d_sink_q = -exp(sink_q - L_total(q)) * D_q``."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // NUM_HEADS).to(tl.int64)
    h = (pid_bh % NUM_HEADS).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < Q
    mask_2d = m_mask[:, None] & (offs_d[None, :] < HEAD_DIM)

    o = tl.load(
        o_ptr + b * stride_ob + offs_m64[:, None] * stride_om + h * stride_oh + offs_d[None, :],
        mask=mask_2d,
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        do_ptr + b * stride_dob + offs_m64[:, None] * stride_dom + h * stride_doh + offs_d[None, :],
        mask=mask_2d,
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(delta_ptr + b * stride_lb + h * stride_lh + offs_m64, delta, mask=m_mask)

    if WRITE_DSINK:
        lse_log2 = tl.load(lse_ptr + b * stride_lb + h * stride_lh + offs_m64, mask=m_mask, other=0.0)
        sink = tl.load(sink_ptr + b * stride_sb + h * stride_sh + offs_m64 * stride_sm, mask=m_mask, other=0.0).to(
            tl.float32
        )
        dsink = -tl.math.exp2(sink * _LOG2E - lse_log2) * delta
        tl.store(
            dsink_ptr + b * stride_dsb + h * stride_dsh + offs_m64 * stride_dsm,
            dsink.to(dsink_ptr.dtype.element_ty),
            mask=m_mask,
        )


@triton.autotune(configs=_BWD_DQ_CONFIGS, key=["HEAD_DIM", "IS_SLIDING", "WRITE_DPB"])
@triton.jit
def _bwd_dq_dpb_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    pb_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dq_ptr,
    dpb_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_pbb,
    stride_pbh,
    stride_pbm,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_lb,
    stride_lh,
    stride_dqb,
    stride_dqh,
    stride_dqm,
    stride_dpbb,
    stride_dpbh,
    stride_dpbm,
    sm_scale,
    sm_scale_log2,
    Q,
    rel_extent,
    sliding_window,
    NUM_HEADS: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    WRITE_DQ: tl.constexpr,
    WRITE_DPB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-atomic backward for ``dQ`` and ``d_position_bias``: each ``(b, h, q, k)`` maps uniquely to ``(b, h, q, q-k)``."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // NUM_HEADS).to(tl.int64)
    h = (pid_bh % NUM_HEADS).to(tl.int64)
    kv_h = h // GQA_GROUPS

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < Q
    d_mask = offs_d < HEAD_DIM
    qm_mask = m_mask[:, None] & d_mask[None, :]

    q_base = q_ptr + b * stride_qb + h * stride_qh
    k_base = k_ptr + b * stride_kb + kv_h * stride_kh
    v_base = v_ptr + b * stride_vb + kv_h * stride_vh
    pb_base = pb_ptr + b * stride_pbb + h * stride_pbh
    dpb_base = dpb_ptr + b * stride_dpbb + h * stride_dpbh
    do_base = do_ptr + b * stride_dob + h * stride_doh
    lse_base = lse_ptr + b * stride_lb + h * stride_lh
    delta_base = delta_ptr + b * stride_lb + h * stride_lh

    q = tl.load(q_base + offs_m64[:, None] * stride_qm + offs_d[None, :], mask=qm_mask, other=0.0)
    do = tl.load(do_base + offs_m64[:, None] * stride_dom + offs_d[None, :], mask=qm_mask, other=0.0)
    lse_log2 = tl.load(lse_base + offs_m64, mask=m_mask, other=0.0)
    delta = tl.load(delta_base + offs_m64, mask=m_mask, other=0.0)
    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    k_hi = tl.minimum(Q, q_start + BLOCK_M)
    if not IS_SLIDING:
        far_limit = tl.maximum(0, q_start - rel_extent + 1)
        fast_hi = (far_limit // BLOCK_N) * BLOCK_N
        if WRITE_DQ:
            for k_curr in range(0, fast_hi, BLOCK_N):
                offs_n64 = (k_curr + tl.arange(0, BLOCK_N)).to(tl.int64)
                k = tl.load(k_base + offs_n64[:, None] * stride_kn + offs_d[None, :], mask=d_mask[None, :], other=0.0)
                v = tl.load(v_base + offs_n64[:, None] * stride_vn + offs_d[None, :], mask=d_mask[None, :], other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
                p = tl.math.exp2(qk - lse_log2[:, None])
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
        tail_start = fast_hi
    else:
        tail_start = tl.maximum(0, q_start - sliding_window + 1)

    for k_curr in range(tail_start, k_hi, BLOCK_N):
        offs_n = k_curr + tl.arange(0, BLOCK_N)
        offs_n64 = offs_n.to(tl.int64)
        n_mask = offs_n < Q
        k = tl.load(
            k_base + offs_n64[:, None] * stride_kn + offs_d[None, :], mask=n_mask[:, None] & d_mask[None, :], other=0.0
        )
        v = tl.load(
            v_base + offs_n64[:, None] * stride_vn + offs_d[None, :], mask=n_mask[:, None] & d_mask[None, :], other=0.0
        )
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2

        dist = offs_m[:, None] - offs_n[None, :]
        valid = n_mask[None, :] & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < sliding_window)
        pb_valid = valid & m_mask[:, None] & (dist < rel_extent)
        safe_dist = tl.where(pb_valid, dist, 0)
        pb = tl.load(pb_base + offs_m64[:, None] * stride_pbm + safe_dist, mask=pb_valid, other=0.0).to(tl.float32)
        qk = tl.where(valid, qk + pb * _LOG2E, float("-inf"))

        p = tl.math.exp2(qk - lse_log2[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        if WRITE_DPB:
            tl.store(
                dpb_base + offs_m64[:, None] * stride_dpbm + safe_dist,
                ds.to(dpb_ptr.dtype.element_ty),
                mask=pb_valid,
            )
        if WRITE_DQ:
            dq += tl.dot(ds.to(k.dtype), k)

    if WRITE_DQ:
        dq = (dq * sm_scale).to(dq_ptr.dtype.element_ty)
        tl.store(
            dq_ptr + b * stride_dqb + h * stride_dqh + offs_m64[:, None] * stride_dqm + offs_d[None, :],
            dq,
            mask=qm_mask,
        )


@triton.autotune(configs=_BWD_DKDV_CONFIGS, key=["HEAD_DIM", "IS_SLIDING"])
@triton.jit
def _bwd_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    pb_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_pbb,
    stride_pbh,
    stride_pbm,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_lb,
    stride_lh,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    sm_scale,
    sm_scale_log2,
    Q,
    rel_extent,
    sliding_window,
    NUM_KV_HEADS: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    WRITE_DK: tl.constexpr,
    WRITE_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-atomic GQA backward for ``dK`` and ``dV``: holds one ``K/V`` tile in registers across its query heads."""
    pid_n = tl.program_id(0)
    pid_bkv = tl.program_id(1)
    b = (pid_bkv // NUM_KV_HEADS).to(tl.int64)
    kv_h = (pid_bkv % NUM_KV_HEADS).to(tl.int64)

    k_start = pid_n * BLOCK_N
    offs_n = k_start + tl.arange(0, BLOCK_N)
    offs_n64 = offs_n.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < Q
    d_mask = offs_d < HEAD_DIM
    kn_mask = n_mask[:, None] & d_mask[None, :]

    k = tl.load(
        k_ptr + b * stride_kb + kv_h * stride_kh + offs_n64[:, None] * stride_kn + offs_d[None, :],
        mask=kn_mask,
        other=0.0,
    )
    v = tl.load(
        v_ptr + b * stride_vb + kv_h * stride_vh + offs_n64[:, None] * stride_vn + offs_d[None, :],
        mask=kn_mask,
        other=0.0,
    )
    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    q_lo = k_start
    if IS_SLIDING:
        q_hi = tl.minimum(Q, k_start + BLOCK_N - 1 + sliding_window)
        near_hi = q_hi
    else:
        q_hi = Q
        pb_end = tl.minimum(q_hi, k_start + BLOCK_N + rel_extent - 1)
        near_hi = tl.minimum(q_hi, q_lo + tl.cdiv(pb_end - q_lo, BLOCK_M) * BLOCK_M)

    for g in range(0, GQA_GROUPS):
        h = kv_h * GQA_GROUPS + g
        q_base = q_ptr + b * stride_qb + h * stride_qh
        pb_base = pb_ptr + b * stride_pbb + h * stride_pbh
        do_base = do_ptr + b * stride_dob + h * stride_doh
        lse_base = lse_ptr + b * stride_lb + h * stride_lh
        delta_base = delta_ptr + b * stride_lb + h * stride_lh

        # Near queries: causal diagonal, sliding window, and relative position bias.
        for q_curr in range(q_lo, near_hi, BLOCK_M):
            offs_m = q_curr + tl.arange(0, BLOCK_M)
            offs_m64 = offs_m.to(tl.int64)
            m_mask = offs_m < Q
            qm_mask = m_mask[:, None] & d_mask[None, :]
            q = tl.load(q_base + offs_m64[:, None] * stride_qm + offs_d[None, :], mask=qm_mask, other=0.0)
            do = tl.load(do_base + offs_m64[:, None] * stride_dom + offs_d[None, :], mask=qm_mask, other=0.0)
            lse_log2 = tl.load(lse_base + offs_m64, mask=m_mask, other=0.0)
            delta = tl.load(delta_base + offs_m64, mask=m_mask, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
            dist = offs_m[:, None] - offs_n[None, :]
            valid = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < sliding_window)
            pb_valid = valid & (dist < rel_extent)
            safe_dist = tl.where(pb_valid, dist, 0)
            pb = tl.load(pb_base + offs_m64[:, None] * stride_pbm + safe_dist, mask=pb_valid, other=0.0).to(tl.float32)
            qk = tl.where(valid, qk + pb * _LOG2E, float("-inf"))

            p = tl.math.exp2(qk - lse_log2[:, None])
            if WRITE_DV:
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            if WRITE_DK:
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

        # Far queries on full-attention layers: strictly causal, no bias, zero masking overhead.
        if not IS_SLIDING:
            for q_curr in range(near_hi, q_hi, BLOCK_M):
                offs_m = q_curr + tl.arange(0, BLOCK_M)
                offs_m64 = offs_m.to(tl.int64)
                m_mask = offs_m < Q
                qm_mask = m_mask[:, None] & d_mask[None, :]
                q = tl.load(q_base + offs_m64[:, None] * stride_qm + offs_d[None, :], mask=qm_mask, other=0.0)
                do = tl.load(do_base + offs_m64[:, None] * stride_dom + offs_d[None, :], mask=qm_mask, other=0.0)
                lse_log2 = tl.load(lse_base + offs_m64, mask=m_mask, other=1.0e20)
                delta = tl.load(delta_base + offs_m64, mask=m_mask, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
                p = tl.math.exp2(qk - lse_log2[:, None])
                if WRITE_DV:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                if WRITE_DK:
                    dp = tl.dot(do, tl.trans(v))
                    ds = p * (dp - delta[:, None])
                    dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

    if WRITE_DK:
        dk = (dk * sm_scale).to(dk_ptr.dtype.element_ty)
        tl.store(
            dk_ptr + b * stride_dkb + kv_h * stride_dkh + offs_n64[:, None] * stride_dkn + offs_d[None, :],
            dk,
            mask=kn_mask,
        )
    if WRITE_DV:
        dv = dv.to(dv_ptr.dtype.element_ty)
        tl.store(
            dv_ptr + b * stride_dvb + kv_h * stride_dvh + offs_n64[:, None] * stride_dvn + offs_d[None, :],
            dv,
            mask=kn_mask,
        )


class _Inkling2FlashAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_bias: torch.Tensor,
        sinks: torch.Tensor,
        scaling: float,
        sliding_window: int | None,
    ) -> torch.Tensor:
        if query.stride(-1) != 1:
            query = query.contiguous()
        if key.stride(-1) != 1:
            key = key.contiguous()
        if value.stride(-1) != 1:
            value = value.contiguous()
        if position_bias.stride(-1) != 1:
            position_bias = position_bias.contiguous()

        batch, num_heads, q_len, head_dim = query.shape
        num_kv_heads = key.shape[1]
        gqa_groups = num_heads // num_kv_heads
        rel_extent = position_bias.shape[-1]
        block_d = triton.next_power_of_2(head_dim)
        is_sliding = sliding_window is not None and sliding_window < q_len
        window = int(sliding_window) if is_sliding else q_len
        sm_scale_log2 = float(scaling) * 1.4426950408889634

        # Output written directly in [B, Q, H, D] layout, matching the attention interface contract.
        out = torch.empty((batch, q_len, num_heads, head_dim), device=query.device, dtype=query.dtype)
        lse = torch.empty((batch, num_heads, q_len), device=query.device, dtype=torch.float32)

        def fwd_grid(meta):
            return (triton.cdiv(q_len, meta["BLOCK_M"]), batch * num_heads)

        _fwd_kernel[fwd_grid](
            query,
            key,
            value,
            position_bias,
            sinks,
            out,
            lse,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            position_bias.stride(0),
            position_bias.stride(1),
            position_bias.stride(2),
            sinks.stride(0),
            sinks.stride(1),
            sinks.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            sm_scale_log2,
            q_len,
            rel_extent,
            window,
            NUM_HEADS=num_heads,
            GQA_GROUPS=gqa_groups,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            IS_SLIDING=is_sliding,
        )

        ctx.save_for_backward(query, key, value, position_bias, sinks, out, lse)
        ctx.scaling = float(scaling)
        ctx.sliding_window = window if is_sliding else None
        ctx.block_d = block_d
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, position_bias, sinks, out, lse = ctx.saved_tensors
        need_dq, need_dk, need_dv, need_dpb, need_dsink = ctx.needs_input_grad[:5]
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        batch, num_heads, q_len, head_dim = query.shape
        num_kv_heads = key.shape[1]
        gqa_groups = num_heads // num_kv_heads
        rel_extent = position_bias.shape[-1]
        is_sliding = ctx.sliding_window is not None
        window = ctx.sliding_window if is_sliding else q_len
        block_d = ctx.block_d
        sm_scale = ctx.scaling
        sm_scale_log2 = sm_scale * 1.4426950408889634

        delta = torch.empty_like(lse)
        dsinks = torch.empty_like(sinks) if need_dsink else sinks
        pre_block_m = 64
        _bwd_preprocess_kernel[(triton.cdiv(q_len, pre_block_m), batch * num_heads)](
            out,
            grad_out,
            lse,
            sinks,
            delta,
            dsinks,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            lse.stride(0),
            lse.stride(1),
            sinks.stride(0),
            sinks.stride(1),
            sinks.stride(2),
            dsinks.stride(0),
            dsinks.stride(1),
            dsinks.stride(2),
            q_len,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            BLOCK_M=pre_block_m,
            WRITE_DSINK=need_dsink,
            num_warps=4,
        )

        dq = _empty_like_attn(query) if need_dq else query
        dpb = _empty_like_attn(position_bias) if need_dpb else position_bias
        if need_dpb:
            # Queries < rel_extent have out-of-range lags (k < 0) never visited; zero that prefix alone.
            dpb[:, :, : min(q_len, rel_extent), :].zero_()
            if is_sliding and window < rel_extent:
                dpb[:, :, :, window:].zero_()

        if need_dq or need_dpb:

            def dq_grid(meta):
                return (triton.cdiv(q_len, meta["BLOCK_M"]), batch * num_heads)

            _bwd_dq_dpb_kernel[dq_grid](
                query,
                key,
                value,
                position_bias,
                grad_out,
                lse,
                delta,
                dq,
                dpb,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                position_bias.stride(0),
                position_bias.stride(1),
                position_bias.stride(2),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                lse.stride(0),
                lse.stride(1),
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dpb.stride(0),
                dpb.stride(1),
                dpb.stride(2),
                sm_scale,
                sm_scale_log2,
                q_len,
                rel_extent,
                window,
                NUM_HEADS=num_heads,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
                IS_SLIDING=is_sliding,
                WRITE_DQ=need_dq,
                WRITE_DPB=need_dpb,
            )

        dk = _empty_like_attn(key) if need_dk else key
        dv = _empty_like_attn(value) if need_dv else value
        if need_dk or need_dv:

            def dkdv_grid(meta):
                return (triton.cdiv(q_len, meta["BLOCK_N"]), batch * num_kv_heads)

            _bwd_dkdv_kernel[dkdv_grid](
                query,
                key,
                value,
                position_bias,
                grad_out,
                lse,
                delta,
                dk,
                dv,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                position_bias.stride(0),
                position_bias.stride(1),
                position_bias.stride(2),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                lse.stride(0),
                lse.stride(1),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                dv.stride(0),
                dv.stride(1),
                dv.stride(2),
                sm_scale,
                sm_scale_log2,
                q_len,
                rel_extent,
                window,
                NUM_KV_HEADS=num_kv_heads,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
                IS_SLIDING=is_sliding,
                WRITE_DK=need_dk,
                WRITE_DV=need_dv,
            )

        return (
            dq if need_dq else None,
            dk if need_dk else None,
            dv if need_dv else None,
            dpb if need_dpb else None,
            dsinks if need_dsink else None,
            None,
            None,
        )


def supports_inkling2_triton_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
) -> bool:
    """Whether ``inkling2_triton_attention`` covers this call's device, dtype, head layout, and dimensions."""
    if not query.is_cuda or query.dtype not in _SUPPORTED_DTYPES:
        return False
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    head_dim = query.shape[-1]
    if head_dim < 16 or head_dim > 128:
        return False
    if query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]:
        return False
    if query.shape[1] % key.shape[1] != 0 or position_bias.shape[-1] < 1:
        return False
    return sinks.shape == (query.shape[0], query.shape[1], query.shape[2], 1)


def inkling2_triton_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Fused FlashAttention-2 with Inkling 2's relative position bias and folded softmax sinks; returns ``[B, Q, H, D]``."""
    return _Inkling2FlashAttentionFn.apply(query, key, value, position_bias, sinks, scaling, sliding_window)
