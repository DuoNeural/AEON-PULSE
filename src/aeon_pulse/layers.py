"""AEON-PULSE v2.1 reversible layers, KAM-RoPE attention, and G_l holographic throat."""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AEONPulseConfig
from .ou_scan import UnitaryLindbladianScan
from .philox import philox_dropout

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    try:
        from torch.nn.attention.flex_attention import AuxRequest
    except ImportError:
        AuxRequest = None
    HAS_FLEX_ATTN = True
except Exception:
    HAS_FLEX_ATTN = False
    flex_attention = None
    create_block_mask = None
    AuxRequest = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (compile-safe, dtype-safe)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        rms = torch.rsqrt(x.to(acc_dtype).pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.to(acc_dtype) * rms).to(x.dtype) * self.weight.to(x.dtype)


class KAMSlidingWindowAttention(nn.Module):
    """Golden-Ratio KAM-RoPE causal SWA + QK-RMSNorm + learnable return_lse sink (25% of layers)."""

    def __init__(self, cfg: AEONPulseConfig, layer_idx: int) -> None:
        super().__init__()
        self.d_s = cfg.d_s
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.window_size = cfg.window_size
        self.layer_idx = layer_idx

        self.qkv = nn.Linear(cfg.d_s, 3 * cfg.d_s, bias=False)
        self.out_proj = nn.Linear(cfg.d_s, cfg.d_s, bias=False)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * cfg.n_layers))

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.z_sink = nn.Parameter(torch.zeros(cfg.n_heads))  # wd = 0.0

        # Golden-Ratio KAM-RoPE inv_freq buffer: shape (H, d_h // 2)
        half_d = self.head_dim // 2
        phi_inv = (math.sqrt(5.0) - 1.0) / 2.0
        m = torch.arange(half_d, dtype=torch.float32)
        h = torch.arange(cfg.n_heads, dtype=torch.float32).unsqueeze(-1)
        base_freq = cfg.rope_base ** (-2.0 * m / self.head_dim)
        kam_mod = 1.0 + cfg.kam_detune * torch.cos(2.0 * math.pi * (m.unsqueeze(0) + h * phi_inv) * phi_inv)
        self.register_buffer("inv_freq", base_freq.unsqueeze(0) * kam_mod, persistent=False)
        self._block_mask_cache: Dict[Tuple[int, str], object] = {}

    def _apply_kam_rope(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, d_h)
        T = x.shape[2]
        acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        pos = torch.arange(T, device=x.device, dtype=acc_dtype).unsqueeze(0).unsqueeze(0)
        angles = pos.unsqueeze(-1) * self.inv_freq.to(device=x.device, dtype=acc_dtype).unsqueeze(0).unsqueeze(2)
        cos_a = torch.cos(angles).to(x.dtype)
        sin_a = torch.sin(angles).to(x.dtype)
        x1, x2 = x[..., : self.head_dim // 2], x[..., self.head_dim // 2 :]
        return torch.cat([x1 * cos_a - x2 * sin_a, x1 * sin_a + x2 * cos_a], dim=-1)

    def _can_use_flex(self, x: torch.Tensor) -> bool:
        return (
            HAS_FLEX_ATTN
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.head_dim >= 16
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D_s = x.shape
        H, d_h = self.n_heads, self.head_dim
        qkv = self.qkv(x).view(B, T, 3, H, d_h)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, d_h)

        q = self.q_norm(q).transpose(1, 2)  # (B, H, T, d_h)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = self._apply_kam_rope(q)
        k = self._apply_kam_rope(k)

        if self._can_use_flex(q):
            key = (T, str(x.device))
            block_mask = self._block_mask_cache.get(key)
            if block_mask is None:
                W = self.window_size
                block_mask = create_block_mask(
                    lambda b, h, q_idx, kv_idx: (q_idx >= kv_idx) & ((q_idx - kv_idx) < W),
                    B=None,
                    H=None,
                    Q_LEN=T,
                    KV_LEN=T,
                    device=x.device,
                )
                self._block_mask_cache[key] = block_mask
            if AuxRequest is not None:
                out_real, aux = flex_attention(q, k, v, block_mask=block_mask, return_aux=AuxRequest(lse=True))
                lse = aux.lse
            else:
                out_real, lse = flex_attention(q, k, v, block_mask=block_mask, return_lse=True)
            # Exact algebraic virtual zero-value sink identity: O_new = O_real * sigmoid(lse - z_sink_h)
            sink_scale = torch.sigmoid(lse.float() - self.z_sink.float().view(1, H, 1)).unsqueeze(-1)
            out = (out_real.float() * sink_scale).to(x.dtype)
        else:
            # Exact reference fallback (supports FP64 gradcheck & CPU unit tests)
            scale = 1.0 / math.sqrt(d_h)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, T, T)
            q_idx = torch.arange(T, device=x.device).unsqueeze(1)
            kv_idx = torch.arange(T, device=x.device).unsqueeze(0)
            valid = (q_idx >= kv_idx) & ((q_idx - kv_idx) < self.window_size)
            scores = scores.masked_fill(~valid.unsqueeze(0).unsqueeze(0), float("-inf"))
            lse = torch.logsumexp(scores, dim=-1, keepdim=True)  # (B, H, T, 1)
            attn_probs = torch.exp(scores - lse)
            out_real = torch.matmul(attn_probs, v)
            sink_scale = torch.sigmoid(lse - self.z_sink.to(lse.dtype).view(1, H, 1, 1))
            out = out_real * sink_scale

        out = out.transpose(1, 2).contiguous().view(B, T, D_s)
        return self.out_proj(out)


class SwiGLUChannelMixer(nn.Module):
    """Horizontally fused SwiGLU FFN with stateless Philox dropout."""

    def __init__(self, cfg: AEONPulseConfig, layer_idx: int) -> None:
        super().__init__()
        self.d_s = cfg.d_s
        self.d_ff = cfg.d_ff
        self.dropout = cfg.dropout
        self.layer_idx = layer_idx
        self.register_buffer("layer_id_t", torch.tensor(layer_idx, dtype=torch.int64), persistent=False)

        self.gate_up = nn.Linear(cfg.d_s, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_s, bias=False)
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * cfg.n_layers))

    def single_pass(self, x: torch.Tensor, step_idx: int | torch.Tensor, iter_idx: int = 0) -> torch.Tensor:
        gu = self.gate_up(x)
        gate, up = torch.chunk(gu, 2, dim=-1)
        h = F.silu(gate) * up
        h = philox_dropout(h, self.dropout, self.training, step_idx, self.layer_id_t, subblock_id=1, iter_idx=iter_idx)
        return self.down(h)

    def forward(self, x: torch.Tensor, step_idx: int | torch.Tensor = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.single_pass(x, step_idx=step_idx, iter_idx=0)
        zero = out.new_zeros(())
        one = out.new_ones(())
        return out, one, zero


class HolographicThroatMixer(nn.Module):
    """Centered 25% token-local G_l throat with statically unrolled K_max=3 stick-breaking ACT."""

    def __init__(self, cfg: AEONPulseConfig, layer_idx: int) -> None:
        super().__init__()
        self.d_s = cfg.d_s
        self.k_max = cfg.throat_inner_steps
        self.rho_min = cfg.rho_min
        self.layer_idx = layer_idx
        self.register_buffer("layer_id_t", torch.tensor(layer_idx, dtype=torch.int64), persistent=False)

        self.core = SwiGLUChannelMixer(cfg, layer_idx=layer_idx)
        self.inner_norm = RMSNorm(cfg.d_s)
        self.halt_gate = nn.Linear(2, 1, bias=True)
        nn.init.zeros_(self.halt_gate.weight)
        nn.init.constant_(self.halt_gate.bias, -0.4)

    def forward(self, x: torch.Tensor, step_idx: int | torch.Tensor = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D_s = x.shape
        x_cur = x
        y_prev = None
        rem = x.new_ones(B, T, 1)
        y_accum = torch.zeros_like(x)
        expected_steps = x.new_zeros(B, T, 1)
        halt_probs_list: List[torch.Tensor] = []

        sqrt_d = math.sqrt(D_s)
        for k in range(self.k_max):
            y_k = self.core.single_pass(x_cur, step_idx=step_idx, iter_idx=k)

            # Universal detached contraction ratio (works identically for scan & attn layers)
            if y_prev is None:
                r_tilde = (y_k.detach().norm(dim=-1, keepdim=True) / sqrt_d)
            else:
                diff = (y_k - y_prev).detach().norm(dim=-1, keepdim=True)
                denom = y_prev.detach().norm(dim=-1, keepdim=True) + 1e-5
                r_tilde = diff / denom
            x_norm = x_cur.detach().norm(dim=-1, keepdim=True) / sqrt_d
            feats = torch.cat([r_tilde, x_norm], dim=-1).to(self.halt_gate.weight.dtype)

            raw_h = torch.sigmoid(self.halt_gate(feats)).to(x.dtype)
            is_last = (k == self.k_max - 1)
            if is_last:
                p_k = rem
            else:
                # Branchless stick-breaking bounded away from zero via rho_min
                rho = self.rho_min + (1.0 - self.rho_min) * raw_h
                p_k = rem * rho
                # Clamp tiny remainders cleanly without .item() graph break
                p_k = torch.where(rem < self.rho_min, rem, p_k)

            y_accum = y_accum + p_k * y_k
            expected_steps = expected_steps + float(k + 1) * p_k
            halt_probs_list.append(p_k)
            rem = (rem - p_k).clamp_min(0.0)
            y_prev = y_k
            if not is_last:
                x_cur = self.inner_norm(x_cur + y_k)

        # Mutual-information + dead-zone ponder hinge loss
        probs = torch.cat(halt_probs_list, dim=-1).clamp_min(1e-8)  # (B, T, K)
        h_cond = -(probs * torch.log(probs)).sum(dim=-1).mean()
        p_marg = probs.mean(dim=(0, 1)).clamp_min(1e-8)
        h_marg = -(p_marg * torch.log(p_marg)).sum()
        k_mean = expected_steps.mean()
        hinge = torch.relu(1.35 - k_mean).pow(2) + torch.relu(k_mean - 1.85).pow(2)
        ponder_loss = hinge + 0.05 * (h_cond - h_marg)
        return y_accum, k_mean, ponder_loss


class AEONPulseLayer(nn.Module):
    """Single dual-carrier reversible AEON-PULSE layer with SO(2) mixing and smooth DHP floor."""

    def __init__(self, cfg: AEONPulseConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.register_buffer("layer_id_t", torch.tensor(layer_idx, dtype=torch.int64), persistent=False)
        self.is_attn = ((layer_idx % cfg.attn_every) == (cfg.attn_every - 1))
        self.in_throat = (cfg.throat_start <= layer_idx < cfg.throat_end)

        self.theta = nn.Parameter(torch.full((cfg.d_s,), cfg.theta_init_rad))

        # AdS c_7 cooling profile initialized safely above DHP floor = 0.20 via softplus
        depth_frac = abs((layer_idx + 0.5) / cfg.n_layers - 0.5) * 2.0  # 1.0 outer -> 0.0 throat center
        gamma_init = 0.25 + 0.25 * depth_frac
        alpha_val = math.log(math.expm1(max(1e-4, gamma_init - cfg.dhp_floor)))
        self.alpha_F = nn.Parameter(torch.tensor(alpha_val))
        self.alpha_G = nn.Parameter(torch.tensor(alpha_val))

        self.norm_F = RMSNorm(cfg.d_s)
        self.norm_G = RMSNorm(cfg.d_s)

        if self.is_attn:
            self.mixer_F: nn.Module = KAMSlidingWindowAttention(cfg, layer_idx=layer_idx)
        else:
            self.mixer_F = UnitaryLindbladianScan(cfg.d_s, cfg.n_heads, cfg.n_layers)

        if self.in_throat:
            self.mixer_G: nn.Module = HolographicThroatMixer(cfg, layer_idx=layer_idx)
        else:
            self.mixer_G = SwiGLUChannelMixer(cfg, layer_idx=layer_idx)

        self._compiled_F = (
            torch.compile(self._run_F_uncompiled, fullgraph=True, dynamic=False)
            if cfg.compile_subblocks
            else self._run_F_uncompiled
        )
        self._compiled_G = (
            torch.compile(self._run_G_uncompiled, fullgraph=True, dynamic=False)
            if cfg.compile_subblocks
            else self._run_G_uncompiled
        )
        self.last_act_temp: Optional[torch.Tensor] = None
        self.last_k_mean: Optional[torch.Tensor] = None

    def _run_F_uncompiled(self, p_tilde: torch.Tensor) -> torch.Tensor:
        h = self.norm_F(p_tilde).to(self.norm_F.weight.dtype)
        return self.mixer_F(h).to(p_tilde.dtype)

    def _run_G_uncompiled(self, c_next: torch.Tensor, step_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm_G(c_next).to(self.norm_G.weight.dtype)
        out, k_mean, p_loss = self.mixer_G(h, step_idx=step_t)
        return out.to(c_next.dtype), k_mean.to(c_next.dtype), p_loss.to(c_next.dtype)

    def gammas(self) -> Tuple[torch.Tensor, torch.Tensor]:
        gF = self.cfg.dhp_floor + F.softplus(self.alpha_F)
        gG = self.cfg.dhp_floor + F.softplus(self.alpha_G)
        return gF, gG

    def rotate_fwd(self, c: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        th = self.theta.to(c.dtype)
        cos_t, sin_t = torch.cos(th), torch.sin(th)
        return cos_t * c - sin_t * p, sin_t * c + cos_t * p

    def rotate_inv(self, c_tilde: torch.Tensor, p_tilde: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        th = self.theta.to(c_tilde.dtype)
        cos_t, sin_t = torch.cos(th), torch.sin(th)
        return cos_t * c_tilde + sin_t * p_tilde, -sin_t * c_tilde + cos_t * p_tilde

    def forward_F(self, p_tilde: torch.Tensor, step_idx: int | torch.Tensor = 0) -> torch.Tensor:
        out = self._compiled_F(p_tilde)
        return philox_dropout(
            out, self.cfg.dropout, self.training, step_idx, self.layer_id_t, subblock_id=0, iter_idx=0
        )

    def forward_G(self, c_next: torch.Tensor, step_idx: int | torch.Tensor = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        step_t = (
            step_idx.to(device=c_next.device, dtype=torch.int64)
            if isinstance(step_idx, torch.Tensor)
            else self.layer_id_t.new_tensor(step_idx)
        )
        return self._compiled_G(c_next, step_t)

    def scan_F(self, p_tilde: torch.Tensor) -> torch.Tensor:
        """Compiled sub-block alias matching Gate-0 test contract."""
        return self.forward_F(p_tilde, step_idx=0)

    def swiglu_G(self, c_next: torch.Tensor) -> torch.Tensor:
        """Compiled sub-block alias matching Gate-0 test contract."""
        return self.forward_G(c_next, step_idx=0)[0]

    def forward_pair(self, c: torch.Tensor, p: torch.Tensor, step_idx: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Non-reversible eager single-layer step (used by JVP Lyapunov & Gate-0 reference)."""
        B, T, D_s = c.shape
        gF, gG = self.gammas()
        c_tilde, p_tilde = self.rotate_fwd(c, p)
        delta_c = gF.to(c.dtype) * self.forward_F(p_tilde, step_idx=step_idx)
        c_next = c_tilde + delta_c
        g_out, k_mean, _ = self.forward_G(c_next, step_idx=step_idx)
        delta_p = gG.to(p.dtype) * g_out
        p_next = p_tilde + delta_p
        # Kept differentiable on eager graph for Gate-0 reference gradcheck parity
        self.last_act_temp = (delta_c.pow(2).sum() + delta_p.pow(2).sum()) / (2.0 * B * T * D_s)
        self.last_k_mean = k_mean.detach()
        return c_next, p_next


class ReversibleStackFunction(torch.autograd.Function):
    """Unified O(1)-activation reversible stack handling Z_3 taps and T_l^act thermal adjoints."""

    @staticmethod
    def forward(ctx, c0, p0, layers, step_idx, anchor_taps, *flat_params):
        L = len(layers)
        anchor_set = set(anchor_taps)
        c = c0
        p = p0
        taps_list: List[torch.Tensor] = []
        act_temps_vals: List[torch.Tensor] = []
        ponder_total = c0.new_zeros(())

        B, T, D_s = c0.shape
        step_t = (
            step_idx.to(device=c0.device, dtype=torch.int64)
            if isinstance(step_idx, torch.Tensor)
            else torch.tensor(step_idx, device=c0.device, dtype=torch.int64)
        )
        with torch.no_grad():
            for l, layer in enumerate(layers):
                gF, gG = layer.gammas()
                c_tilde, p_tilde = layer.rotate_fwd(c, p)
                delta_c = gF.to(c.dtype) * layer.forward_F(p_tilde, step_idx=step_t)
                c = c_tilde + delta_c
                g_out, k_mean, p_loss = layer.forward_G(c, step_idx=step_t)
                delta_p = gG.to(p.dtype) * g_out
                p = p_tilde + delta_p

                layer.last_k_mean = k_mean.detach()
                t_l = (delta_c.pow(2).sum() + delta_p.pow(2).sum()) / (2.0 * B * T * D_s)
                act_temps_vals.append(t_l)
                ponder_total = ponder_total + p_loss
                if l in anchor_set:
                    taps_list.append(c.clone())

        act_temps = torch.stack(act_temps_vals)  # shape (L,)
        ctx.layers = layers
        ctx.step_idx = step_t
        ctx.anchor_taps = tuple(anchor_taps)
        ctx.param_counts = [len(list(layer.parameters())) for layer in layers]
        ctx.autocast_enabled = torch.is_autocast_enabled(c0.device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(c0.device.type) if ctx.autocast_enabled else None
        ctx.save_for_backward(c.detach(), p.detach())
        return (c, p, act_temps, ponder_total, *taps_list)

    @staticmethod
    def backward(ctx, dc_L, dp_L, d_act_temps, d_ponder, *d_taps):
        layers = ctx.layers
        step_idx = ctx.step_idx
        anchor_taps = ctx.anchor_taps
        anchor_map = {tap_l: i for i, tap_l in enumerate(anchor_taps)}

        c_cur, p_cur = ctx.saved_tensors
        gC = dc_L if dc_L is not None else torch.zeros_like(c_cur)
        gP = dp_L if dp_L is not None else torch.zeros_like(p_cur)
        B, T, D_s = c_cur.shape

        param_grads_by_layer: List[List[Optional[torch.Tensor]]] = [
            [None] * cnt for cnt in ctx.param_counts
        ]

        for l in range(len(layers) - 1, -1, -1):
            layer = layers[l]
            # 1. Inject Z_3 tap gradient BEFORE G_l backward regardless of tap spacing
            if l in anchor_map:
                dt = d_taps[anchor_map[l]]
                if dt is not None:
                    gC = gC + dt

            layer_params = list(layer.parameters())
            dT_l = d_act_temps[l] if d_act_temps is not None else c_cur.new_zeros(())
            dp_w = d_ponder if d_ponder is not None else c_cur.new_zeros(())

            # Identify subblock parameter slices cleanly
            # theta is excluded from F/G recompute so it gets closed-form orthogonal grad
            g_params = list(layer.norm_G.parameters()) + list(layer.mixer_G.parameters()) + [layer.alpha_G]
            f_params = list(layer.norm_F.parameters()) + list(layer.mixer_F.parameters()) + [layer.alpha_F]

            # 2. Local recompute + backward of G_l (O(1) single-layer graph)
            c_var = c_cur.detach().requires_grad_(True)
            with torch.enable_grad(), torch.amp.autocast(
                c_cur.device.type, enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype
            ):
                _, gG = layer.gammas()
                g_out, _, p_loss_G = layer.forward_G(c_var, step_idx=step_idx)
                delta_P = gG.to(p_cur.dtype) * g_out
                T_G = delta_P.pow(2).sum() / (2.0 * B * T * D_s)
                surr_G = (delta_P * gP).sum() + dT_l * T_G + dp_w * p_loss_G

            grads_G = torch.autograd.grad(
                surr_G, [c_var] + g_params, allow_unused=True
            )
            p_tilde = (p_cur - delta_P.detach()).to(p_cur.dtype)
            if grads_G[0] is not None:
                gC = gC + grads_G[0]

            # Map G grads back into layer parameter slots
            id_to_idx = {id(prm): idx for idx, prm in enumerate(layer_params)}
            for prm, grd in zip(g_params, grads_G[1:]):
                if grd is not None:
                    idx = id_to_idx[id(prm)]
                    prev = param_grads_by_layer[l][idx]
                    param_grads_by_layer[l][idx] = grd if prev is None else (prev + grd)

            # 3. Local recompute + backward of F_l
            p_tilde_var = p_tilde.detach().requires_grad_(True)
            with torch.enable_grad(), torch.amp.autocast(
                c_cur.device.type, enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype
            ):
                gF, _ = layer.gammas()
                delta_C = gF.to(c_cur.dtype) * layer.forward_F(p_tilde_var, step_idx=step_idx)
                T_F = delta_C.pow(2).sum() / (2.0 * B * T * D_s)
                surr_F = (delta_C * gC).sum() + dT_l * T_F

            grads_F = torch.autograd.grad(
                surr_F, [p_tilde_var] + f_params, allow_unused=True
            )
            c_tilde = (c_cur - delta_C.detach()).to(c_cur.dtype)
            if grads_F[0] is not None:
                gP = gP + grads_F[0]

            for prm, grd in zip(f_params, grads_F[1:]):
                if grd is not None:
                    idx = id_to_idx[id(prm)]
                    prev = param_grads_by_layer[l][idx]
                    param_grads_by_layer[l][idx] = grd if prev is None else (prev + grd)

            # 4. Exact FP32/FP64 SO(2) inverse rotation and adjoint
            c_prev, p_prev = layer.rotate_inv(c_tilde, p_tilde)
            th = layer.theta.to(c_cur.dtype)
            cos_t, sin_t = torch.cos(th), torch.sin(th)

            d_theta = (
                (-sin_t * c_prev - cos_t * p_prev) * gC
                + (cos_t * c_prev - sin_t * p_prev) * gP
            ).sum(dim=(0, 1))
            th_idx = id_to_idx[id(layer.theta)]
            param_grads_by_layer[l][th_idx] = d_theta.to(layer.theta.dtype)

            gC, gP = cos_t * gC + sin_t * gP, -sin_t * gC + cos_t * gP
            c_cur, p_cur = c_prev, p_prev

        # Store reconstructed input pair for Gate-0 drift verification hook
        layers[0]._last_reconstructed_pair = (c_cur.detach(), p_cur.detach())

        flat_grads: List[Optional[torch.Tensor]] = []
        for l_grads in param_grads_by_layer:
            flat_grads.extend(l_grads)
        return (gC, gP, None, None, None, *flat_grads)
