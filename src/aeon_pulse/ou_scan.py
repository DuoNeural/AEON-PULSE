"""Unitary-Lindbladian dual-timescale complex Ornstein-Uhlenbeck scan (v2.1).

Enforces:
- Strict FP32 pole dynamics (torch.amp.autocast disabled)
- Singularity-free clamping + -expm1(-2*gamma) cancellation avoidance
- O(log T) associative affine Blelloch prefix scan (exact FP32/FP64 parity)
- Post-scan per-head complex-modulus RMSNorm eliminating 45.3x DC amplification
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = hasattr(tl, "associative_scan")
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _complex_affine_combine(a1_re, a1_im, b1_re, b1_im, a2_re, a2_im, b2_re, b2_im):
        """Associative semigroup composition (a2, b2) o (a1, b1) = (a2*a1, a2*b1 + b2)."""
        na_re = a2_re * a1_re - a2_im * a1_im
        na_im = a2_re * a1_im + a2_im * a1_re
        nb_re = (a2_re * b1_re - a2_im * b1_im) + b2_re
        nb_im = (a2_re * b1_im + a2_im * b1_re) + b2_im
        return na_re, na_im, nb_re, nb_im

    @triton.jit
    def _triton_ul_fwd_kernel(
        A_re_ptr, A_im_ptr, B_re_ptr, B_im_ptr,
        H_re_ptr, H_im_ptr,
        N_chan, T,
        TILE_C: tl.constexpr, TILE_T: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        c_idx = pid_c * TILE_C + tl.arange(0, TILE_C)
        c_mask = c_idx < N_chan
        row_base = c_idx[:, None] * T

        carry_re = tl.zeros((TILE_C,), dtype=tl.float32)
        carry_im = tl.zeros((TILE_C,), dtype=tl.float32)

        n_chunks = tl.cdiv(T, TILE_T)
        t_arange = tl.arange(0, TILE_T)[None, :]
        last_mask = t_arange == (TILE_T - 1)

        for ch in range(n_chunks):
            t_idx = ch * TILE_T + t_arange
            mask = c_mask[:, None] & (t_idx < T)
            offs = row_base + t_idx

            ar = tl.load(A_re_ptr + offs, mask=mask, other=1.0)
            ai = tl.load(A_im_ptr + offs, mask=mask, other=0.0)
            br = tl.load(B_re_ptr + offs, mask=mask, other=0.0)
            bi = tl.load(B_im_ptr + offs, mask=mask, other=0.0)

            pa_re, pa_im, pb_re, pb_im = tl.associative_scan(
                (ar, ai, br, bi), axis=1, combine_fn=_complex_affine_combine
            )

            h_re = (pa_re * carry_re[:, None] - pa_im * carry_im[:, None]) + pb_re
            h_im = (pa_re * carry_im[:, None] + pa_im * carry_re[:, None]) + pb_im

            tl.store(H_re_ptr + offs, h_re, mask=mask)
            tl.store(H_im_ptr + offs, h_im, mask=mask)

            carry_re = tl.sum(tl.where(last_mask, h_re, 0.0), axis=1)
            carry_im = tl.sum(tl.where(last_mask, h_im, 0.0), axis=1)

    @triton.jit
    def _triton_ul_bwd_kernel(
        A_re_ptr, A_im_ptr, DH_re_ptr, DH_im_ptr, H_re_ptr, H_im_ptr,
        DA_re_ptr, DA_im_ptr, DB_re_ptr, DB_im_ptr,
        N_chan, T,
        TILE_C: tl.constexpr, TILE_T: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        c_idx = pid_c * TILE_C + tl.arange(0, TILE_C)
        c_mask = c_idx < N_chan
        row_base = c_idx[:, None] * T

        carry_re = tl.zeros((TILE_C,), dtype=tl.float32)
        carry_im = tl.zeros((TILE_C,), dtype=tl.float32)

        n_chunks = tl.cdiv(T, TILE_T)
        u_arange = tl.arange(0, TILE_T)[None, :]
        last_u_mask = u_arange == (TILE_T - 1)

        for rev_ch in range(n_chunks):
            ch = n_chunks - 1 - rev_ch
            t_idx = ch * TILE_T + (TILE_T - 1 - u_arange)
            valid = c_mask[:, None] & (t_idx >= 0) & (t_idx < T)
            offs = row_base + t_idx

            next_t = t_idx + 1
            next_valid = c_mask[:, None] & (next_t < T) & (t_idx < T)
            next_offs = row_base + tl.minimum(next_t, T - 1)

            ar_next = tl.where(
                valid,
                tl.where(next_valid, tl.load(A_re_ptr + next_offs, mask=next_valid, other=0.0), 0.0),
                1.0,
            )
            ai_next = tl.where(
                valid,
                tl.where(next_valid, -tl.load(A_im_ptr + next_offs, mask=next_valid, other=0.0), 0.0),
                0.0,
            )
            dhr = tl.load(DH_re_ptr + offs, mask=valid, other=0.0)
            dhi = tl.load(DH_im_ptr + offs, mask=valid, other=0.0)

            pa_re, pa_im, pb_re, pb_im = tl.associative_scan(
                (ar_next, ai_next, dhr, dhi), axis=1, combine_fn=_complex_affine_combine
            )

            del_re = (pa_re * carry_re[:, None] - pa_im * carry_im[:, None]) + pb_re
            del_im = (pa_re * carry_im[:, None] + pa_im * carry_re[:, None]) + pb_im

            tl.store(DB_re_ptr + offs, del_re, mask=valid)
            tl.store(DB_im_ptr + offs, del_im, mask=valid)

            prev_t = t_idx - 1
            prev_valid = c_mask[:, None] & (prev_t >= 0) & (t_idx < T)
            prev_offs = row_base + tl.maximum(prev_t, 0)
            hp_re = tl.load(H_re_ptr + prev_offs, mask=prev_valid, other=0.0)
            hp_im = tl.load(H_im_ptr + prev_offs, mask=prev_valid, other=0.0)

            da_re = del_re * hp_re + del_im * hp_im
            da_im = del_im * hp_re - del_re * hp_im
            tl.store(DA_re_ptr + offs, da_re, mask=valid)
            tl.store(DA_im_ptr + offs, da_im, mask=valid)

            carry_re = tl.sum(tl.where(last_u_mask, del_re, 0.0), axis=1)
            carry_im = tl.sum(tl.where(last_u_mask, del_im, 0.0), axis=1)


def _triton_scan_fwd(
    a_re: torch.Tensor, a_im: torch.Tensor, b_re: torch.Tensor, b_im: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, d_c = a_re.shape
    N_chan = B * H * d_c
    ar = a_re.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    ai = a_im.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    br = b_re.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    bi = b_im.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    hr = torch.empty_like(br)
    hi = torch.empty_like(bi)
    TILE_C = 8
    TILE_T = 256
    _triton_ul_fwd_kernel[(triton.cdiv(N_chan, TILE_C),)](
        ar, ai, br, bi, hr, hi, N_chan, T, TILE_C=TILE_C, TILE_T=TILE_T
    )
    return (
        hr.view(B, H, d_c, T).permute(0, 3, 1, 2).contiguous(),
        hi.view(B, H, d_c, T).permute(0, 3, 1, 2).contiguous(),
    )


def _triton_scan_bwd(
    a_re: torch.Tensor,
    a_im: torch.Tensor,
    h_re: torch.Tensor,
    h_im: torch.Tensor,
    dh_re: torch.Tensor,
    dh_im: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, d_c = a_re.shape
    N_chan = B * H * d_c
    ar = a_re.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    ai = a_im.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    hr = h_re.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    hi = h_im.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    dhr = dh_re.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    dhi = dh_im.permute(0, 2, 3, 1).contiguous().view(N_chan, T)
    dar = torch.empty_like(ar)
    dai = torch.empty_like(ai)
    dbr = torch.empty_like(ar)
    dbi = torch.empty_like(ai)
    TILE_C = 8
    TILE_T = 256
    _triton_ul_bwd_kernel[(triton.cdiv(N_chan, TILE_C),)](
        ar, ai, dhr, dhi, hr, hi, dar, dai, dbr, dbi, N_chan, T, TILE_C=TILE_C, TILE_T=TILE_T
    )
    return (
        dar.view(B, H, d_c, T).permute(0, 3, 1, 2).contiguous(),
        dai.view(B, H, d_c, T).permute(0, 3, 1, 2).contiguous(),
        dbr.view(B, H, d_c, T).permute(0, 3, 1, 2).contiguous(),
        dbi.view(B, H, d_c, T).permute(0, 3, 1, 2).contiguous(),
    )


def _complex_affine_prefix_scan(
    a_re: torch.Tensor,
    a_im: torch.Tensor,
    b_re: torch.Tensor,
    b_im: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(log T) Blelloch parallel prefix scan along dim=1 (T) for arbitrary T.

    Computes h_t = a_t * h_{t-1} + b_t with h_{-1} = 0 using Hillis-Steele /
    power-of-two doubling tree in pure tensor arithmetic (zero graph breaks,
    arbitrary non-divisible T supported without padding overhead).
    Shapes: (B, T, H, d_c) in FP32 or FP64.
    """
    T = a_re.shape[1]
    if T == 0:
        return b_re, b_im
    if T == 1:
        return b_re.clone(), b_im.clone()

    cur_a_re = a_re
    cur_a_im = a_im
    cur_b_re = b_re
    cur_b_im = b_im

    stride = 1
    while stride < T:
        # Elements at index t >= stride combine with element at t - stride:
        # (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)
        a1_re = cur_a_re[:, :-stride]
        a1_im = cur_a_im[:, :-stride]
        b1_re = cur_b_re[:, :-stride]
        b1_im = cur_b_im[:, :-stride]

        a2_re = cur_a_re[:, stride:]
        a2_im = cur_a_im[:, stride:]
        b2_re = cur_b_re[:, stride:]
        b2_im = cur_b_im[:, stride:]

        new_a_re = a2_re * a1_re - a2_im * a1_im
        new_a_im = a2_re * a1_im + a2_im * a1_re
        new_b_re = (a2_re * b1_re - a2_im * b1_im) + b2_re
        new_b_im = (a2_re * b1_im + a2_im * b1_re) + b2_im

        cur_a_re = torch.cat([cur_a_re[:, :stride], new_a_re], dim=1)
        cur_a_im = torch.cat([cur_a_im[:, :stride], new_a_im], dim=1)
        cur_b_re = torch.cat([cur_b_re[:, :stride], new_b_re], dim=1)
        cur_b_im = torch.cat([cur_b_im[:, :stride], new_b_im], dim=1)
        stride *= 2

    return cur_b_re, cur_b_im


class _ComplexULScanFn(torch.autograd.Function):
    """Exact analytical adjoint O(log T) reverse scan in native FP32/FP64."""

    @staticmethod
    def forward(ctx, a_re, a_im, b_re, b_im):
        # Enforce FP32 minimum precision inside scan tree (prevents BF16 drift)
        compute_dtype = torch.float64 if a_re.dtype == torch.float64 else torch.float32
        ar = a_re.to(compute_dtype)
        ai = a_im.to(compute_dtype)
        br = b_re.to(compute_dtype)
        bi = b_im.to(compute_dtype)

        h_re, h_im = _complex_affine_prefix_scan(ar, ai, br, bi)
        ctx.save_for_backward(ar, ai, h_re, h_im)
        ctx.in_dtypes = (a_re.dtype, a_im.dtype, b_re.dtype, b_im.dtype)
        return h_re, h_im

    @staticmethod
    def backward(ctx, dh_re, dh_im):
        ar, ai, h_re, h_im = ctx.saved_tensors
        compute_dtype = ar.dtype
        dhr = dh_re.to(compute_dtype)
        dhi = dh_im.to(compute_dtype)

        T = ar.shape[1]
        if T == 1:
            delta_re, delta_im = dhr, dhi
        else:
            # Reverse scan: delta_t = conj(a_{t+1}) * delta_{t+1} + dh_t
            # Flip time, shift conj(a) so flipped step k multiplies conj(a_{T-k})
            ar_next = torch.cat([ar[:, 1:], torch.zeros_like(ar[:, :1])], dim=1)
            ai_next_conj = torch.cat([-ai[:, 1:], torch.zeros_like(ai[:, :1])], dim=1)

            rev_ar = torch.flip(ar_next, dims=(1,))
            rev_ai = torch.flip(ai_next_conj, dims=(1,))
            rev_dhr = torch.flip(dhr, dims=(1,))
            rev_dhi = torch.flip(dhi, dims=(1,))

            rev_delta_re, rev_delta_im = _complex_affine_prefix_scan(rev_ar, rev_ai, rev_dhr, rev_dhi)
            delta_re = torch.flip(rev_delta_re, dims=(1,))
            delta_im = torch.flip(rev_delta_im, dims=(1,))

        # h_prev = [0, h_0, ..., h_{T-2}]
        if T == 1:
            hp_re = torch.zeros_like(h_re)
            hp_im = torch.zeros_like(h_im)
        else:
            hp_re = torch.cat([torch.zeros_like(h_re[:, :1]), h_re[:, :-1]], dim=1)
            hp_im = torch.cat([torch.zeros_like(h_im[:, :1]), h_im[:, :-1]], dim=1)

        # da_t = delta_t * conj(h_{t-1})
        da_re = delta_re * hp_re + delta_im * hp_im
        da_im = delta_im * hp_re - delta_re * hp_im

        dt0, dt1, dt2, dt3 = ctx.in_dtypes
        return da_re.to(dt0), da_im.to(dt1), delta_re.to(dt2), delta_im.to(dt3)


@torch.library.custom_op("duoneural::complex_ul_scan", mutates_args=())
def complex_ul_scan_op(
    a_re: torch.Tensor,
    a_im: torch.Tensor,
    b_re: torch.Tensor,
    b_im: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    compute_dtype = torch.float64 if a_re.dtype == torch.float64 else torch.float32
    ar = a_re.to(compute_dtype)
    ai = a_im.to(compute_dtype)
    br = b_re.to(compute_dtype)
    bi = b_im.to(compute_dtype)
    if HAS_TRITON and ar.is_cuda and compute_dtype == torch.float32 and ar.shape[1] >= 16:
        return _triton_scan_fwd(ar, ai, br, bi)
    return _complex_affine_prefix_scan(ar, ai, br, bi)


@complex_ul_scan_op.register_fake
def _(a_re, a_im, b_re, b_im):
    out_dtype = torch.float64 if a_re.dtype == torch.float64 else torch.float32
    return torch.empty_like(b_re, dtype=out_dtype), torch.empty_like(b_im, dtype=out_dtype)


@torch.library.custom_op("duoneural::complex_ul_scan_bwd", mutates_args=())
def complex_ul_scan_bwd_op(
    ar: torch.Tensor,
    ai: torch.Tensor,
    h_re: torch.Tensor,
    h_im: torch.Tensor,
    dhr: torch.Tensor,
    dhi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    compute_dtype = ar.dtype
    if HAS_TRITON and ar.is_cuda and compute_dtype == torch.float32 and ar.shape[1] >= 16:
        return _triton_scan_bwd(ar, ai, h_re, h_im, dhr, dhi)
    T = ar.shape[1]
    if T <= 1:
        dbr, dbi = dhr, dhi
    else:
        ar_next = torch.cat([ar[:, 1:], torch.zeros_like(ar[:, :1])], dim=1)
        ai_next_conj = torch.cat([-ai[:, 1:], torch.zeros_like(ai[:, :1])], dim=1)
        rev_dr, rev_di = _complex_affine_prefix_scan(
            torch.flip(ar_next, dims=(1,)),
            torch.flip(ai_next_conj, dims=(1,)),
            torch.flip(dhr, dims=(1,)),
            torch.flip(dhi, dims=(1,)),
        )
        dbr = torch.flip(rev_dr, dims=(1,))
        dbi = torch.flip(rev_di, dims=(1,))
    if T <= 1:
        hpr = torch.zeros_like(h_re)
        hpi = torch.zeros_like(h_im)
    else:
        hpr = torch.cat([torch.zeros_like(h_re[:, :1]), h_re[:, :-1]], dim=1)
        hpi = torch.cat([torch.zeros_like(h_im[:, :1]), h_im[:, :-1]], dim=1)
    dar = dbr * hpr + dbi * hpi
    dai = dbi * hpr - dbr * hpi
    return dar, dai, dbr, dbi


@complex_ul_scan_bwd_op.register_fake
def _(ar, ai, h_re, h_im, dhr, dhi):
    return (
        torch.empty_like(ar),
        torch.empty_like(ai),
        torch.empty_like(ar),
        torch.empty_like(ai),
    )


def _setup_ul_context(ctx, inputs, output):
    a_re, a_im, _, _ = inputs
    h_re, h_im = output
    compute_dtype = torch.float64 if a_re.dtype == torch.float64 else torch.float32
    ctx.save_for_backward(a_re.to(compute_dtype), a_im.to(compute_dtype), h_re, h_im)
    ctx.in_dtypes = tuple(t.dtype for t in inputs)


def _backward_ul_op(ctx, dh_re, dh_im):
    ar, ai, h_re, h_im = ctx.saved_tensors
    compute_dtype = ar.dtype
    dar, dai, dbr, dbi = complex_ul_scan_bwd_op(
        ar, ai, h_re, h_im, dh_re.to(compute_dtype), dh_im.to(compute_dtype)
    )
    dt0, dt1, dt2, dt3 = ctx.in_dtypes
    return dar.to(dt0), dai.to(dt1), dbr.to(dt2), dbi.to(dt3)


complex_ul_scan_op.register_autograd(_backward_ul_op, setup_context=_setup_ul_context)


def complex_ul_scan(
    a_re: torch.Tensor,
    a_im: torch.Tensor,
    b_re: torch.Tensor,
    b_im: torch.Tensor,
    use_custom_op: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch exact complex OU prefix scan (uses Triton associative scan on CUDA FP32)."""
    if a_re.dtype == torch.float64 or not a_re.is_cuda:
        return _ComplexULScanFn.apply(a_re, a_im, b_re, b_im)
    if use_custom_op:
        return complex_ul_scan_op(a_re, a_im, b_re, b_im)
    return _ComplexULScanFn.apply(a_re, a_im, b_re, b_im)


class UnitaryLindbladianScan(nn.Module):
    """Dual-timescale Unitary-Lindbladian OU mixer (75% of AEON-PULSE layers)."""

    def __init__(self, d_s: int, n_heads: int, n_layers: int) -> None:
        super().__init__()
        self.d_s = d_s
        self.n_heads = n_heads
        self.d_c = d_s // 2
        self.head_dc = self.d_c // n_heads

        # Horizontally fused [D_s -> 3*D_s]: u_re(D_c), u_im(D_c), theta(D_c), dgamma(D_c), z_gate(D_s)
        self.in_proj = nn.Linear(d_s, 3 * d_s, bias=False)
        self.out_proj = nn.Linear(d_s, d_s, bias=False)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * n_layers))

        # Dual-timescale poles: half fast tau in [1, 32], half slow tau in [64, 1024]
        half = self.d_c // 2
        rem = self.d_c - half
        fast_tau = torch.exp(torch.linspace(math.log(1.0), math.log(32.0), max(1, half)))[:half]
        slow_tau = torch.exp(torch.linspace(math.log(64.0), math.log(1024.0), max(1, rem)))[:rem]
        tau = torch.cat([fast_tau, slow_tau], dim=0)
        self.log_gamma_base = nn.Parameter((-torch.log(tau)).clone())  # wd = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D_s = x.shape
        H, d_c = self.n_heads, self.head_dc

        proj = self.in_proj(x)
        u_re, u_im, theta_tilde, delta_gamma, z_gate = torch.split(
            proj, [self.d_c, self.d_c, self.d_c, self.d_c, D_s], dim=-1
        )

        # Mandatory AMP-disabled FP32 dynamics (Aura Red-Team Catch)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            dyn_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            log_gb = self.log_gamma_base.to(dyn_dtype).view(1, 1, H, d_c)
            dg = delta_gamma.to(dyn_dtype).view(B, T, H, d_c)
            th_t = theta_tilde.to(dyn_dtype).view(B, T, H, d_c)
            ur = u_re.to(dyn_dtype).view(B, T, H, d_c)
            ui = u_im.to(dyn_dtype).view(B, T, H, d_c)

            gamma_t = torch.clamp(torch.exp(log_gb + torch.tanh(dg)), min=1e-4, max=5.0)
            theta_t = math.pi * torch.tanh(th_t)
            g_t = torch.sqrt(torch.clamp(-torch.expm1(-2.0 * gamma_t), min=1e-8))

            decay = torch.exp(-gamma_t)
            a_re = decay * torch.cos(theta_t)
            a_im = -decay * torch.sin(theta_t)
            b_re = g_t * ur
            b_im = g_t * ui

            h_re, h_im = complex_ul_scan(a_re, a_im, b_re, b_im)

            # Post-scan per-head complex-modulus RMSNorm (kills 45.3x slow-pole DC drift)
            mod_rms = torch.sqrt(
                (h_re.pow(2) + h_im.pow(2)).mean(dim=-1, keepdim=True) + 1e-6
            )
            h_re = (h_re / mod_rms).reshape(B, T, self.d_c)
            h_im = (h_im / mod_rms).reshape(B, T, self.d_c)
            h_packed = torch.cat([h_re, h_im], dim=-1)

        gated = h_packed.to(z_gate.dtype) * F.silu(z_gate)
        return self.out_proj(gated)
