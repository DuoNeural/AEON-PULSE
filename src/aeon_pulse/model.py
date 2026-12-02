"""AEON-PULSE v2.1 full model, pre-normalized Z_3 readout, L2-tiled heads, and 2-group optimizer."""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AEONPulseConfig
from .layers import AEONPulseLayer, RMSNorm, ReversibleStackFunction


def compute_thermo_loss(
    act_temps: torch.Tensor,
    lambda_thermo: float = 1e-2,
    lambda_floor: float = 1e-2,
    t_min: float = 1e-3,
) -> torch.Tensor:
    """0th-Law Fourier conduction + cosine-annealed 3rd-Law ground-state innovation floor."""
    if act_temps.numel() <= 1:
        cond = act_temps.new_zeros(())
    else:
        diffs = act_temps[:-1] - act_temps[1:]
        cond = diffs.pow(2).sum()
    floor_pen = torch.relu(t_min - act_temps).pow(2).sum()
    return lambda_thermo * cond + lambda_floor * floor_pen


class _L2TiledHeadFn(torch.autograd.Function):
    """Streaming C=128 L2-resident head preventing (BT, V) activation materialization."""

    @staticmethod
    def forward(
        ctx,
        psi_raw: torch.Tensor,
        embed_weight: torch.Tensor,
        targets_flat: torch.Tensor,
        beta: torch.Tensor,
        head_type: str,
        chunk_size: int,
        z_loss_weight: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        BT, D_s = psi_raw.shape
        total_ce = psi_raw.new_zeros((), dtype=torch.float32)
        total_z = psi_raw.new_zeros((), dtype=torch.float32)
        compute_dtype = (
            torch.get_autocast_dtype(psi_raw.device.type)
            if torch.is_autocast_enabled(psi_raw.device.type)
            else embed_weight.dtype
        )

        with torch.no_grad():
            if head_type == "linear":
                e_compute = embed_weight.to(compute_dtype)
            else:
                e_compute = None
                D_c = D_s // 2
                psi_re, psi_im = psi_raw[:, :D_c].float(), psi_raw[:, D_c:].float()
                inv_psi = torch.rsqrt((psi_re.pow(2) + psi_im.pow(2)).sum(dim=-1, keepdim=True) + 1e-8)
                ph_re, ph_im = (psi_re * inv_psi).to(compute_dtype), (psi_im * inv_psi).to(compute_dtype)

                e_re, e_im = embed_weight[:, :D_c].float(), embed_weight[:, D_c:].float()
                inv_e = torch.rsqrt((e_re.pow(2) + e_im.pow(2)).sum(dim=-1, keepdim=True) + 1e-8)
                eh_re, eh_im = (e_re * inv_e).to(compute_dtype), (e_im * inv_e).to(compute_dtype)
                b_scale = beta.float()

            for start in range(0, BT, chunk_size):
                end = min(start + chunk_size, BT)
                t_chunk = targets_flat[start:end]
                if head_type == "linear":
                    logits = F.linear(psi_raw[start:end].to(compute_dtype), e_compute).float()
                else:
                    dot_re = F.linear(ph_re[start:end], eh_re) + F.linear(ph_im[start:end], eh_im)
                    dot_im = F.linear(ph_im[start:end], eh_re) - F.linear(ph_re[start:end], eh_im)
                    logits = b_scale * (dot_re.float().pow(2) + dot_im.float().pow(2))

                lse = torch.logsumexp(logits, dim=-1)
                total_ce = total_ce + F.cross_entropy(logits, t_chunk, reduction="sum")
                total_z = total_z + lse.pow(2).sum()

        ce_mean = total_ce / BT
        z_mean = z_loss_weight * (total_z / BT)
        loss = ce_mean + z_mean

        ctx.save_for_backward(psi_raw.detach(), embed_weight.detach(), targets_flat, beta.detach())
        ctx.head_type = head_type
        ctx.chunk_size = chunk_size
        ctx.z_loss_weight = z_loss_weight
        ctx.compute_dtype = compute_dtype
        return loss, ce_mean.detach(), z_mean.detach()

    @staticmethod
    def backward(ctx, grad_loss, _grad_ce, _grad_z):
        psi_raw, embed_weight, targets_flat, beta = ctx.saved_tensors
        head_type = ctx.head_type
        chunk_size = ctx.chunk_size
        z_loss_weight = ctx.z_loss_weight
        compute_dtype = ctx.compute_dtype
        BT, D_s = psi_raw.shape
        scale = grad_loss.float() / float(BT)

        d_psi = torch.zeros_like(psi_raw)
        d_embed = torch.zeros_like(embed_weight)
        d_beta = torch.zeros_like(beta)

        with torch.no_grad():
            if head_type == "linear":
                e_compute = embed_weight.to(compute_dtype)
                for start in range(0, BT, chunk_size):
                    end = min(start + chunk_size, BT)
                    t_chunk = targets_flat[start:end]
                    psi_c = psi_raw[start:end].to(compute_dtype)
                    logits = F.linear(psi_c, e_compute).float()
                    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                    probs = torch.exp(logits - lse)
                    d_logits = probs * (1.0 + 2.0 * z_loss_weight * lse)
                    d_logits[torch.arange(end - start, device=logits.device), t_chunk] -= 1.0
                    d_logits = (d_logits * scale).to(compute_dtype)
                    d_psi[start:end] = (d_logits @ e_compute).to(psi_raw.dtype)
                    d_embed.add_((d_logits.T @ psi_c).to(embed_weight.dtype))
            elif head_type == "gibbs_born":
                D_c = D_s // 2
                psi_re, psi_im = psi_raw[:, :D_c].float(), psi_raw[:, D_c:].float()
                psi_sq = (psi_re.pow(2) + psi_im.pow(2)).sum(dim=-1, keepdim=True) + 1e-8
                inv_psi = torch.rsqrt(psi_sq)
                ph_re_f, ph_im_f = psi_re * inv_psi, psi_im * inv_psi
                ph_re, ph_im = ph_re_f.to(compute_dtype), ph_im_f.to(compute_dtype)

                e_re, e_im = embed_weight[:, :D_c].float(), embed_weight[:, D_c:].float()
                e_sq = (e_re.pow(2) + e_im.pow(2)).sum(dim=-1, keepdim=True) + 1e-8
                inv_e = torch.rsqrt(e_sq)
                eh_re_f, eh_im_f = e_re * inv_e, e_im * inv_e
                eh_re, eh_im = eh_re_f.to(compute_dtype), eh_im_f.to(compute_dtype)
                b_scale = beta.float()

                d_ph_re = torch.zeros_like(ph_re_f)
                d_ph_im = torch.zeros_like(ph_im_f)
                d_eh_re = torch.zeros_like(eh_re_f)
                d_eh_im = torch.zeros_like(eh_im_f)
                db_accum = beta.new_zeros((), dtype=torch.float32)

                for start in range(0, BT, chunk_size):
                    end = min(start + chunk_size, BT)
                    t_chunk = targets_flat[start:end]
                    dot_re = F.linear(ph_re[start:end], eh_re) + F.linear(ph_im[start:end], eh_im)
                    dot_im = F.linear(ph_im[start:end], eh_re) - F.linear(ph_re[start:end], eh_im)
                    dr_f, di_f = dot_re.float(), dot_im.float()
                    ov_sq = dr_f.pow(2) + di_f.pow(2)
                    logits = b_scale * ov_sq
                    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                    probs = torch.exp(logits - lse)
                    d_logits = probs * (1.0 + 2.0 * z_loss_weight * lse)
                    d_logits[torch.arange(end - start, device=logits.device), t_chunk] -= 1.0
                    d_logits = d_logits * scale  # (c, V) float32

                    db_accum = db_accum + (d_logits * ov_sq).sum()
                    g_re = (2.0 * b_scale * d_logits * dr_f).to(compute_dtype)
                    g_im = (2.0 * b_scale * d_logits * di_f).to(compute_dtype)

                    d_ph_re[start:end] = (g_re @ eh_re - g_im @ eh_im).float()
                    d_ph_im[start:end] = (g_re @ eh_im + g_im @ eh_re).float()
                    d_eh_re.add_((g_re.T @ ph_re[start:end] + g_im.T @ ph_im[start:end]).float())
                    d_eh_im.add_((g_re.T @ ph_im[start:end] - g_im.T @ ph_re[start:end]).float())

                # Unit-sphere tangent projection Jacobian: d(x / ||x||) = (d_x_hat - <d_x_hat, x_hat> x_hat) / ||x||
                proj_p = (d_ph_re * ph_re_f + d_ph_im * ph_im_f).sum(dim=-1, keepdim=True)
                d_psi[:, :D_c] = ((d_ph_re - proj_p * ph_re_f) * inv_psi).to(psi_raw.dtype)
                d_psi[:, D_c:] = ((d_ph_im - proj_p * ph_im_f) * inv_psi).to(psi_raw.dtype)

                proj_e = (d_eh_re * eh_re_f + d_eh_im * eh_im_f).sum(dim=-1, keepdim=True)
                d_embed[:, :D_c] = ((d_eh_re - proj_e * eh_re_f) * inv_e).to(embed_weight.dtype)
                d_embed[:, D_c:] = ((d_eh_im - proj_e * eh_im_f) * inv_e).to(embed_weight.dtype)
                d_beta = db_accum.to(beta.dtype)

        return d_psi, d_embed, None, d_beta, None, None, None


def l2_tiled_head_loss(
    psi_raw: torch.Tensor,
    embed_weight: torch.Tensor,
    targets: torch.Tensor,
    head_type: str = "linear",
    beta: Optional[torch.Tensor] = None,
    chunk_size: int = 128,
    z_loss_weight: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L2-cache-friendly streaming tiled CE + z-loss (max 24 MiB @ C=128, V=49152 BF16)."""
    b = beta if beta is not None else psi_raw.new_tensor(16.0, dtype=torch.float32)
    return _L2TiledHeadFn.apply(
        psi_raw, embed_weight, targets.reshape(-1), b, head_type, chunk_size, z_loss_weight
    )


class AEONPulse(nn.Module):
    """Unified AEON-PULSE v2.1 language model."""

    def __init__(self, cfg: AEONPulseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_s)
        nn.init.normal_(self.embed.weight, mean=0.0, std=1.0 / math.sqrt(cfg.d_s))

        self.layers = nn.ModuleList([AEONPulseLayer(cfg, layer_idx=i) for i in range(cfg.n_layers)])
        self.anchor_taps = tuple(sorted(cfg.anchor_taps))
        self.anchor_indices = set(self.anchor_taps)

        # Pre-normalized Z_3 anchor RMSNorms (distinct norm per tap + terminal C_L if not already last tap)
        self.all_tap_indices = tuple(
            self.anchor_taps if (cfg.n_layers - 1) in self.anchor_taps else (*self.anchor_taps, cfg.n_layers - 1)
        )
        self.anchor_norms = nn.ModuleList([RMSNorm(cfg.d_s) for _ in self.all_tap_indices])
        self.z_bridge = nn.Parameter(torch.zeros(len(self.all_tap_indices)))  # wd = 0.0

        self.norm_C_out = RMSNorm(cfg.d_s)
        self.norm_P_out = RMSNorm(cfg.d_s)
        self.bridge_proj = nn.Linear(2 * cfg.d_s, cfg.d_s, bias=False)
        nn.init.normal_(self.bridge_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * cfg.n_layers))

        if cfg.head_type == "gibbs_born":
            self.gibbs_beta = nn.Parameter(torch.tensor(cfg.gibbs_beta_init))
        else:
            self.register_parameter("gibbs_beta", None)

        if cfg.norm_input_embed:
            self.embed_norm = RMSNorm(cfg.d_s)
        else:
            self.embed_norm = None

    @property
    def last_reconstructed_input(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Return (C0, P0) reconstructed at end of ReversibleStackFunction.backward."""
        return getattr(self.layers[0], "_last_reconstructed_pair", None)

    def _collect_stack_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def forward_stack(
        self,
        c0: torch.Tensor,
        p0: torch.Tensor,
        step_idx: int = 0,
        grad_accum: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, torch.Tensor], torch.Tensor]:
        """Run unified O(1) reversible stack returning (C_L, P_L, taps_dict, act_temps)."""
        flat_params = self._collect_stack_params()
        request_taps = tuple(t for t in self.anchor_taps)
        out = ReversibleStackFunction.apply(
            c0, p0, self.layers, step_idx, request_taps, *flat_params
        )
        c_L, p_L, act_temps, ponder_loss, *taps_list = out
        self._last_ponder_loss = ponder_loss
        self._last_grad_accum = grad_accum
        taps = {tap_l: tap_t for tap_l, tap_t in zip(request_taps, taps_list)}
        return c_L, p_L, taps, act_temps

    def readout(self, c_L: torch.Tensor, p_L: torch.Tensor, taps: Dict[int, torch.Tensor]) -> torch.Tensor:
        """Pre-normalized Z_3 dual-stream bridge (zero readout dropout)."""
        weights = F.softmax(self.z_bridge.float(), dim=0)
        c_out = c_L.new_zeros(c_L.shape)
        for idx, (tap_l, norm_a) in enumerate(zip(self.all_tap_indices, self.anchor_norms)):
            tap_tensor = taps[tap_l] if tap_l in taps else c_L
            c_out = c_out + weights[idx].to(c_L.dtype) * norm_a(tap_tensor)

        h_final = torch.cat([self.norm_C_out(c_out), self.norm_P_out(p_L)], dim=-1)
        return self.bridge_proj(h_final)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        step_idx: int = 0,
        t_min: float = 1e-3,
    ) -> Dict[str, torch.Tensor]:
        x = self.embed(input_ids)
        if self.embed_norm is not None:
            x = math.sqrt(self.cfg.d_s) * self.embed_norm(x)
        # Carriers strictly FP32 (or FP64 during double precision unit tests)
        carrier_dtype = torch.float64 if self.embed.weight.dtype == torch.float64 else torch.float32
        c0 = x.to(carrier_dtype)
        p0 = torch.zeros_like(c0)

        c_L, p_L, taps, act_temps = self.forward_stack(c0, p0, step_idx=step_idx)
        psi_raw = self.readout(c_L, p_L, taps)

        out: Dict[str, torch.Tensor] = {
            "psi_raw": psi_raw,
            "act_temps": act_temps,
            "ponder_loss": self._last_ponder_loss,
        }
        if targets is not None:
            lm_loss, ce_loss, z_loss = l2_tiled_head_loss(
                psi_raw.reshape(-1, self.cfg.d_s),
                self.embed.weight,
                targets,
                head_type=self.cfg.head_type,
                beta=self.gibbs_beta,
                chunk_size=self.cfg.loss_tile_size,
                z_loss_weight=self.cfg.z_loss_weight,
            )
            thermo = compute_thermo_loss(act_temps, t_min=t_min)
            total_loss = lm_loss + thermo + 0.015 * self._last_ponder_loss
            out.update(
                {
                    "loss": total_loss,
                    "ce_loss": ce_loss,
                    "z_loss": z_loss,
                    "thermo_loss": thermo,
                }
            )
        return out

    def build_optimizer_groups(self, weight_decay: float = 0.15) -> List[Dict[str, object]]:
        """Strict 2-group optimizer split (zero WD on 1D dynamics + radial-protected Gibbs-Born E)."""
        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            # Aura Catch 1: protect tied E from 37x radial WD decay when head_type == 'gibbs_born'
            if name == "embed.weight" and self.cfg.head_type == "gibbs_born":
                no_decay_params.append(param)
            elif param.ndim >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)
        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
