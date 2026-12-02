"""
AEON-PULSE v2.1 Architecture Diagnostic & Comparison Probe
==========================================================
EXPERIMENTAL RESEARCH CODE — NOT FOR PRODUCTION USE.

Computes:
1. Strict full non-overlapping WT103/WT2 validation PPL at T=256 and native seq_len
2. Layer-by-layer Appendix A directional Lyapunov, PR_rel (state & delta innovation), M_eff soliton count, gammas, z_bridge_w
3. Token-level HolographicThroatMixer ponder allocation vs Logit Entropy, Surprise (-log p_prev->cur), and CE
4. Matched-target Context Length Extrapolation (T = 256 -> 512 -> 1024 -> 2048 last-64 PPL)
5. Optional Gibbs-Born beta telemetry
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from aeon_pulse import AEONPulse, AEONPulseConfig  # noqa: E402
from train_aeon_pulse import NonOverlapChunkDataset, lyap_and_pr_diagnostic  # noqa: E402


def compute_pr_metrics(hidden: torch.Tensor) -> Tuple[float, float]:
    """Return un-normalized Participation Ratio PR in [1, D] and relative PR/D."""
    h = hidden.reshape(-1, hidden.shape[-1]).float()
    h2 = h.pow(2).mean(dim=0)
    denom = h2.pow(2).sum().item()
    if denom <= 1e-20:
        return 0.0, 0.0
    pr_raw = (h2.sum().pow(2).item()) / denom
    return pr_raw, pr_raw / float(h.shape[-1])


def safe_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute Pearson correlation safely with variance guards."""
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.numel() < 2 or af.std() < 1e-8 or bf.std() < 1e-8:
        return 0.0
    a0 = af - af.mean()
    b0 = bf - bf.mean()
    return float((a0 * b0).sum() / ((a0.norm() * b0.norm()) + 1e-8))


def compute_head_logits(
    psi_raw: torch.Tensor,
    embed_weight: torch.Tensor,
    head_type: str,
    beta: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compute exact FP32 logits matching _L2TiledHeadFn for linear or gibbs_born heads."""
    psi_f = psi_raw.float()
    e_f = embed_weight.float()
    if head_type == "linear":
        return F.linear(psi_f, e_f)
    d_c = psi_f.shape[-1] // 2
    psi_re, psi_im = psi_f[..., :d_c], psi_f[..., d_c:]
    inv_psi = torch.rsqrt((psi_re.pow(2) + psi_im.pow(2)).sum(dim=-1, keepdim=True) + 1e-8)
    ph_re, ph_im = psi_re * inv_psi, psi_im * inv_psi

    e_re, e_im = e_f[:, :d_c], e_f[:, d_c:]
    inv_e = torch.rsqrt((e_re.pow(2) + e_im.pow(2)).sum(dim=-1, keepdim=True) + 1e-8)
    eh_re, eh_im = e_re * inv_e, e_im * inv_e

    dot_re = F.linear(ph_re, eh_re) + F.linear(ph_im, eh_im)
    dot_im = F.linear(ph_im, eh_re) - F.linear(ph_re, eh_im)
    b_scale = beta.float() if beta is not None else 16.0
    return b_scale * (dot_re.pow(2) + dot_im.pow(2))


def throat_token_steps(mixer, x_normed: torch.Tensor) -> torch.Tensor:
    """Compute per-token stick-breaking ponder steps K(B, T) for a HolographicThroatMixer."""
    B, T, D_s = x_normed.shape
    x_cur = x_normed
    y_prev = None
    rem = x_normed.new_ones(B, T, 1)
    expected_steps = x_normed.new_zeros(B, T, 1)
    sqrt_d = math.sqrt(D_s)

    for k in range(mixer.k_max):
        y_k = mixer.core.single_pass(x_cur, step_idx=0, iter_idx=k)
        if y_prev is None:
            r_tilde = y_k.norm(dim=-1, keepdim=True) / sqrt_d
        else:
            diff = (y_k - y_prev).norm(dim=-1, keepdim=True)
            denom = y_prev.norm(dim=-1, keepdim=True) + 1e-5
            r_tilde = diff / denom
        x_norm = x_cur.norm(dim=-1, keepdim=True) / sqrt_d
        feats = torch.cat([r_tilde, x_norm], dim=-1).to(mixer.halt_gate.weight.dtype)
        raw_h = torch.sigmoid(mixer.halt_gate(feats)).to(x_normed.dtype)
        is_last = k == (mixer.k_max - 1)
        if is_last:
            p_k = rem
        else:
            rho = mixer.rho_min + (1.0 - mixer.rho_min) * raw_h
            p_k = torch.where(rem < mixer.rho_min, rem, rem * rho)
        expected_steps = expected_steps + float(k + 1) * p_k
        rem = (rem - p_k).clamp_min(0.0)
        y_prev = y_k
        if not is_last:
            x_cur = mixer.inner_norm(x_cur + y_k)
    return expected_steps.squeeze(-1)


@torch.no_grad()
def eval_nonoverlap(
    model: AEONPulse,
    val_tokens: torch.Tensor,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
    collect_ponder: bool = False,
) -> Dict[str, object]:
    """Evaluate zero-overlap chunks covering all validation tokens cleanly."""
    ds = NonOverlapChunkDataset(val_tokens, seq_len)
    batch_sz = max(1, min(8, 4096 // max(1, seq_len)))
    dl = DataLoader(ds, batch_size=batch_sz, shuffle=False, drop_last=False, num_workers=0)

    total_ce = 0.0
    total_tokens = 0
    k_all: List[torch.Tensor] = []
    ent_all: List[torch.Tensor] = []
    ce_all: List[torch.Tensor] = []
    surp_all: List[torch.Tensor] = []

    hooks = []
    batch_throat_k: List[torch.Tensor] = []
    batch_delta_norm: List[torch.Tensor] = []

    if collect_ponder:
        for layer in model.layers:
            if layer.in_throat:
                def _make_g_hook():
                    def _hook(mod, inp, out):
                        batch_throat_k.append(throat_token_steps(mod, inp[0]).detach())
                    return _hook
                hooks.append(layer.mixer_G.register_forward_hook(_make_g_hook()))
            elif layer.layer_idx == model.cfg.throat_start - 1:
                def _make_f_hook():
                    def _hook(mod, inp, out):
                        res_out = out[0] if isinstance(out, tuple) else out
                        batch_delta_norm.append(res_out.detach().float().norm(dim=-1))
                    return _hook
                hooks.append(layer.mixer_F.register_forward_hook(_make_f_hook()))

    for batch_idx, (vx, vy) in enumerate(dl):
        vx, vy = vx.to(device), vy.to(device)
        batch_throat_k.clear()
        batch_delta_norm.clear()
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            out = model(vx, targets=vy, step_idx=0, t_min=1e-4)
        n_tok = int(vy.numel())
        total_ce += out["ce_loss"].item() * n_tok
        total_tokens += n_tok

        if collect_ponder and batch_idx < 16:
            logits = compute_head_logits(
                out["psi_raw"], model.embed.weight, model.cfg.head_type, model.gibbs_beta
            )
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * torch.log(probs + 1e-9)).sum(dim=-1)
            tok_ce = F.cross_entropy(
                logits.view(-1, model.cfg.vocab_size), vy.view(-1), reduction="none"
            ).view_as(vy)
            if batch_throat_k:
                k_tok = torch.stack(batch_throat_k, dim=0).mean(dim=0)
                k_all.append(k_tok.cpu())
                ent_all.append(ent.cpu())
                ce_all.append(tok_ce.cpu())
                if batch_delta_norm:
                    surp_all.append(batch_delta_norm[0].cpu())

    for h in hooks:
        h.remove()

    avg_ce = total_ce / max(1, total_tokens)
    res: Dict[str, object] = {
        "seq_len": seq_len,
        "chunks": len(ds),
        "tokens": total_tokens,
        "val_ce": avg_ce,
        "val_ppl": math.exp(min(20.0, avg_ce)),
    }
    if k_all:
        k_cat = torch.cat(k_all)
        e_cat = torch.cat(ent_all)
        c_cat = torch.cat(ce_all)
        ponder_dict: Dict[str, float] = {
            "mean": float(k_cat.mean().item()),
            "std": float(k_cat.std().item()),
            "corr_k_entropy": safe_corr(k_cat, e_cat),
            "corr_k_ce": safe_corr(k_cat, c_cat),
        }
        if surp_all:
            s_cat = torch.cat(surp_all)
            ponder_dict["corr_k_upstream_norm"] = safe_corr(k_cat, s_cat)
        res["ponder"] = ponder_dict
    return res


@torch.no_grad()
def probe_checkpoint(args: argparse.Namespace) -> None:
    """Run full AEON-PULSE diagnostic suite and save JSON artifact."""
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    c = ckpt.get("config", {})
    taps = tuple(int(x.strip()) for x in str(c.get("anchor_taps", "4,7,10,15")).split(",") if x.strip())
    cfg = AEONPulseConfig(
        d_s=int(c.get("d_s", 512)),
        n_layers=int(c.get("n_layers", 16)),
        n_heads=int(c.get("n_heads", 8)),
        d_ff=int(c.get("d_ff", 1408)),
        attn_every=int(c.get("attn_every", 4)),
        throat_start=int(c.get("throat_start", 6)),
        throat_end=int(c.get("throat_end", 10)),
        anchor_taps=taps,
        window_size=int(c.get("window_size", 256)),
        dropout=float(c.get("dropout", 0.15)),
        head_type=str(c.get("head", "linear")),  # type: ignore[arg-type]
        vocab_size=int(c.get("vocab_size", 50257)),
        loss_tile_size=int(c.get("loss_tile_size", 256)),
        z_loss_weight=float(c.get("z_loss_weight", 1e-4)),
        shadow_throat_gap=bool(c.get("shadow_throat_gap", False)),
        norm_input_embed=bool(c.get("norm_input_embed", False)),
        compile_subblocks=False,
    )

    model = AEONPulse(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    val_tokens = torch.load(Path(args.data_dir) / "wt2_val.pt", weights_only=True)
    native_seq = int(c.get("seq_len", 512))

    # 1. Native + T=256 strict 0-overlap validation
    native_eval = eval_nonoverlap(model, val_tokens, native_seq, device, use_bf16, collect_ponder=True)
    if native_seq != 256:
        t256_eval = eval_nonoverlap(model, val_tokens, 256, device, use_bf16, collect_ponder=False)
    else:
        t256_eval = native_eval

    # 2. Layer-by-layer Appendix A Lyapunov, PR_rel (state P + innovation Delta C), gammas, throat_k
    sample_x = val_tokens[: 2 * 512].view(2, 512).long().to(device)
    lyap_diag = lyap_and_pr_diagnostic(model, sample_x)

    emb = model.embed(sample_x)
    if model.embed_norm is not None:
        emb = math.sqrt(cfg.d_s) * model.embed_norm(emb)
    c_s = emb.float()
    p_s = torch.zeros_like(c_s)

    layer_table = []
    soliton_p_layers: List[int] = []
    soliton_delta_layers: List[int] = []
    for i, layer in enumerate(model.layers):
        c_next, p_next = layer.forward_pair(c_s, p_s, step_idx=0)
        gF, gG = layer.gammas()
        pr_p_raw, pr_p_rel = compute_pr_metrics(p_next)
        pr_c_raw, pr_c_rel = compute_pr_metrics(c_next)
        is_sol_p = pr_p_rel < 0.35
        is_sol_d = float(lyap_diag["pr_rel"][i]) < 0.15
        if is_sol_p:
            soliton_p_layers.append(i)
        if is_sol_d:
            soliton_delta_layers.append(i)
        layer_table.append({
            "layer": i,
            "kind_F": "KAM_Attn" if layer.is_attn else "ComplexOU",
            "throat": layer.in_throat,
            "lyap": float(lyap_diag["lyap"][i]),
            "gamma_F": float(gF.item()),
            "gamma_G": float(gG.item()),
            "steps": float(layer.last_k_mean.item()) if layer.last_k_mean is not None else 1.0,
            "pr_p_raw": pr_p_raw,
            "pr_p_rel": pr_p_rel,
            "pr_c_raw": pr_c_raw,
            "pr_c_rel": pr_c_rel,
            "pr_delta_rel": float(lyap_diag["pr_rel"][i]),
            "soliton_p_lt_0.35": is_sol_p,
            "soliton_delta_lt_0.15": is_sol_d,
        })
        c_s, p_s = c_next, p_next

    # 3. Matched-target context extrapolation T = 256 -> 512 -> 1024 -> 2048 last-64
    extrap: Dict[str, Dict[str, float]] = {}
    anchor_ends = [2048 * (w + 1) for w in range(min(24, (len(val_tokens) - 2) // 2048))]
    for T in (256, 512, 1024, 2048):
        ce_last64 = 0.0
        n_toks = 0
        for end in anchor_ends:
            s = end - T
            xw = val_tokens[s:end].unsqueeze(0).long().to(device)
            yw = val_tokens[s + 1 : end + 1].unsqueeze(0).long().to(device)
            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                out_w = model(xw, targets=None, step_idx=0, t_min=1e-4)
            logits_last = compute_head_logits(
                out_w["psi_raw"][:, -64:, :], model.embed.weight, cfg.head_type, model.gibbs_beta
            )
            l64 = F.cross_entropy(
                logits_last.reshape(-1, cfg.vocab_size), yw[:, -64:].reshape(-1), reduction="sum"
            )
            ce_last64 += l64.item()
            n_toks += 64
        avg_l64 = ce_last64 / max(1, n_toks)
        extrap[str(T)] = {"last64_loss": avg_l64, "last64_ppl": math.exp(min(20.0, avg_l64))}

    z_weights = [round(w, 4) for w in torch.softmax(model.z_bridge.float(), dim=0).tolist()]
    out_obj = {
        "ckpt": args.ckpt,
        "step": ckpt.get("step"),
        "head_type": cfg.head_type,
        "params": sum(p.numel() for p in model.parameters()),
        "gibbs_beta": float(model.gibbs_beta.item()) if model.gibbs_beta is not None else None,
        "z_bridge_w": z_weights,
        "native_eval": native_eval,
        "t256_eval": t256_eval,
        "lyap_max": lyap_diag["lyap_max"],
        "lyap_L0": lyap_diag["lyap_L0"],
        "lyap_gap": lyap_diag["lyap_gap"],
        "soliton_p_layers_lt_0.35": soliton_p_layers,
        "soliton_delta_layers_lt_0.15": soliton_delta_layers,
        "layer_table": layer_table,
        "length_extrapolation_last64": extrap,
    }

    out_path = args.out or str(args.ckpt).replace(".pt", "_probe.json")
    with open(out_path, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(json.dumps(out_obj, indent=2))
    print(f"\nSaved AEON-PULSE probe -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Probe AEON-PULSE v2.1 checkpoint")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", default="/workspace/aeon_wt103")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default=None)
    probe_checkpoint(p.parse_args())
