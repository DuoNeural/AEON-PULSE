"""
AEON-PULSE v2.1 Training Harness — Pre-Launch Research Script
=============================================================
EXPERIMENTAL RESEARCH CODE — NOT FOR PRODUCTION USE.

Supports:
  - Gate-1 77M Ablation: L2-Tiled Linear (+ z-loss) vs Hardened Gibbs-Born POVM
  - Gate-2 361M Scaling: O(1) Reversible Dual-Carrier Stack + T_l^act Thermostat
  - Strict 0-leakage non-overlapping validation + Section 13 Appendix A Lyapunov & gap_layer telemetry
"""

import argparse
import json
import math
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from aeon_pulse import AEONPulse, AEONPulseConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AEON-PULSE v2.1 (Experimental Research)")
    p.add_argument("--run", type=str, default="gate1_77m_linear")
    p.add_argument("--head", type=str, choices=["linear", "gibbs_born"], default="linear")
    p.add_argument("--vocab-size", type=int, default=50257)
    p.add_argument("--d-s", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=16)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1408)
    p.add_argument("--attn-every", type=int, default=4)
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--throat-start", type=int, default=6)
    p.add_argument("--throat-end", type=int, default=10)
    p.add_argument("--anchor-taps", type=str, default="4,7,10,15")
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--loss-tile-size", type=int, default=128)
    p.add_argument("--z-loss-weight", type=float, default=1e-4)
    p.add_argument("--norm-input-embed", action="store_true")
    p.add_argument("--shadow-throat-gap", action="store_true")
    p.add_argument("--no-compile", action="store_true")

    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=600)
    p.add_argument("--weight-decay", type=float, default=0.15)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--t-min-start", type=float, default=1e-3)
    p.add_argument("--t-min-end", type=float, default=1e-4)
    p.add_argument("--beta-warmup-steps", type=int, default=2000)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", action="store_true")

    p.add_argument("--data-dir", type=str, default="/workspace/aeon_wt103")
    p.add_argument("--out-dir", type=str, default="/workspace/aeon_pulse/runs")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    return p.parse_args()


class RandomOffsetDataset(Dataset):
    """Random sliding windows over flat 1D token tensor."""

    def __init__(self, tokens: torch.Tensor, seq_len: int) -> None:
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.seq_len - 1)

    def __getitem__(self, idx: int):
        x = self.tokens[idx : idx + self.seq_len].long()
        y = self.tokens[idx + 1 : idx + self.seq_len + 1].long()
        return x, y


class NonOverlapChunkDataset(Dataset):
    """Strict 0-overlap validation dataset covering every token chunk in val split."""

    def __init__(self, tokens: torch.Tensor, seq_len: int) -> None:
        self.tokens = tokens
        self.seq_len = seq_len
        self.n_chunks = max(0, (len(tokens) - 1) // seq_len)

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, i: int):
        s = i * self.seq_len
        x = self.tokens[s : s + self.seq_len].long()
        y = self.tokens[s + 1 : s + self.seq_len + 1].long()
        return x, y


def get_lr(step: int, total_steps: int, base_lr: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def get_t_min(step: int, total_steps: int, t_start: float, t_end: float) -> float:
    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return t_end + (t_start - t_end) * cosine


def lyap_and_pr_diagnostic(
    model: AEONPulse, x_batch: torch.Tensor
) -> Dict[str, object]:
    """Eval-only Section 13 Appendix A layerwise directional Lyapunov + PR_rel diagnostic (FP32 central diff)."""
    model.eval()
    eps = 1e-3
    with torch.no_grad():
        emb = model.embed(x_batch)
        if model.embed_norm is not None:
            emb = math.sqrt(model.cfg.d_s) * model.embed_norm(emb)
        c = emb.float()
        p = torch.zeros_like(c)
        vc = F.normalize(torch.randn_like(c), dim=-1)
        vp = F.normalize(torch.randn_like(p), dim=-1)
        # Jointly unit-normalize tangential perturbation across (c, p)
        v_norm = torch.sqrt(vc.pow(2).sum(-1, keepdim=True) + vp.pow(2).sum(-1, keepdim=True)).clamp_min(1e-8)
        vc = vc / v_norm
        vp = vp / v_norm

        lyaps: List[float] = []
        pr_rels: List[float] = []
        D_s = float(model.cfg.d_s)

        for layer in model.layers:
            c_next, p_next = layer.forward_pair(c, p, step_idx=0)
            c_p, p_p = layer.forward_pair(c + eps * vc, p + eps * vp, step_idx=0)
            c_m, p_m = layer.forward_pair(c - eps * vc, p - eps * vp, step_idx=0)
            jvc = (c_p - c_m) / (2.0 * eps)
            jvp = (p_p - p_m) / (2.0 * eps)

            in_norm = torch.sqrt(vc.pow(2).sum(-1) + vp.pow(2).sum(-1)).clamp_min(1e-8)
            out_norm = torch.sqrt(jvc.pow(2).sum(-1) + jvp.pow(2).sum(-1)).clamp_min(1e-8)
            lyaps.append(round(torch.log(out_norm / in_norm).mean().item(), 4))

            # Relative Participation Ratio PR_rel of innovation vector (c_next - c) across D_s channels
            delta_e = (c_next - c).pow(2).mean(dim=(0, 1)).clamp_min(1e-12)
            pr_rel = (delta_e.sum().pow(2) / (D_s * delta_e.pow(2).sum())).item()
            pr_rels.append(round(pr_rel, 4))

            vc = jvc / out_norm.unsqueeze(-1)
            vp = jvp / out_norm.unsqueeze(-1)
            c, p = c_next, p_next

    return {
        "lyap": lyaps,
        "lyap_max": max(lyaps),
        "lyap_L0": lyaps[0],
        "lyap_gap": lyaps[model.cfg.gap_layer],
        "pr_rel": pr_rels,
        "pr_rel_L0": pr_rels[0],
        "pr_rel_gap": pr_rels[model.cfg.gap_layer],
    }


@contextmanager
def no_compile_eval(model: AEONPulse):
    """Temporarily run eager uncompiled subblocks during eval/probes to avoid shape/autocast Dynamo guards."""
    saved = []
    for l in model.layers:
        saved.append((l._compiled_F, l._compiled_G))
        l._compiled_F = l._run_F_uncompiled
        l._compiled_G = l._run_G_uncompiled
    try:
        yield
    finally:
        for l, (cF, cG) in zip(model.layers, saved):
            l._compiled_F = cF
            l._compiled_G = cG


@torch.no_grad()
def evaluate(
    model: AEONPulse, val_loader: DataLoader, device: torch.device, use_bf16: bool, step: int, t_min: float
) -> Dict[str, float]:
    model.eval()
    total_ce = 0.0
    total_tokens = 0
    for vx, vy in val_loader:
        vx = vx.to(device, non_blocking=True)
        vy = vy.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            out = model(vx, targets=vy, step_idx=step, t_min=t_min)
        n_tok = int(vy.numel())
        total_ce += out["ce_loss"].item() * n_tok
        total_tokens += n_tok
    val_ce = total_ce / max(1, total_tokens)
    val_ppl = math.exp(min(20.0, val_ce))
    return {"val_ce": val_ce, "val_ppl": val_ppl, "val_tokens": total_tokens}


def main() -> None:
    args = parse_args()
    use_bf16 = args.bf16 and (not args.no_bf16)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    run_dir = Path(args.out_dir) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    metrics_path = run_dir / "metrics.jsonl"

    def log_line(msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    taps = tuple(int(x.strip()) for x in args.anchor_taps.split(",") if x.strip())
    cfg = AEONPulseConfig(
        d_s=args.d_s,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        attn_every=args.attn_every,
        throat_start=args.throat_start,
        throat_end=args.throat_end,
        anchor_taps=taps,
        window_size=args.window_size,
        dropout=args.dropout,
        head_type=args.head,  # type: ignore[arg-type]
        vocab_size=args.vocab_size,
        loss_tile_size=args.loss_tile_size,
        z_loss_weight=args.z_loss_weight,
        shadow_throat_gap=args.shadow_throat_gap,
        norm_input_embed=args.norm_input_embed,
        compile_subblocks=(not args.no_compile),
    )

    train_tokens = torch.load(Path(args.data_dir) / "wt2_train.pt", weights_only=True)
    val_tokens = torch.load(Path(args.data_dir) / "wt2_val.pt", weights_only=True)
    val_ds = NonOverlapChunkDataset(val_tokens, args.seq_len)

    g = torch.Generator().manual_seed(args.seed)
    max_train_start = len(train_tokens) - args.seq_len - 1
    offsets_pos = torch.arange(args.seq_len + 1)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )

    model = AEONPulse(cfg).to(device)
    groups = model.build_optimizer_groups(weight_decay=args.weight_decay)
    grouped_ids = {id(p) for grp in groups for p in grp["params"]}
    all_req_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert grouped_ids == all_req_ids, "Optimizer group mismatch!"
    if args.head == "gibbs_born":
        assert id(model.embed.weight) in {id(p) for p in groups[1]["params"]}, (
            "Aura Catch 1 failed: embed.weight must have wd=0.0 under gibbs_born!"
        )

    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    start_step = 0
    best_val_ppl = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        best_val_ppl = float(ckpt.get("best_val_ppl", float("inf")))

    n_params = sum(p.numel() for p in model.parameters())
    log_line(
        f"START AEON-PULSE run={args.run} head={args.head} params={n_params/1e6:.2f}M "
        f"L={cfg.n_layers} D_s={cfg.d_s} d_ff={cfg.d_ff} W={cfg.window_size} seq={args.seq_len} "
        f"B={args.batch}x{args.grad_accum} lr={args.lr} wd={args.weight_decay} drop={args.dropout} "
        f"gap_layer=L{cfg.gap_layer:02d} compile={cfg.compile_subblocks} train_tok={len(train_tokens):,} val_chunks={len(val_ds)}"
    )

    step_t = torch.tensor(start_step, device=device, dtype=torch.int64)
    probe_x, _ = next(iter(val_loader))
    probe_x = probe_x[: min(2, args.batch)].to(device)

    t0 = time.time()
    tokens_since_log = 0
    loss_accum = 0.0
    ce_accum = 0.0
    z_accum = 0.0
    th_accum = 0.0
    k_accum = 0.0

    for step in range(start_step, args.steps):
        model.train()
        step_t.fill_(step)
        lr_val = get_lr(step, args.steps, args.lr, args.warmup, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_val

        t_min = get_t_min(step, args.steps, args.t_min_start, args.t_min_end)
        if model.gibbs_beta is not None:
            if step < args.beta_warmup_steps:
                model.gibbs_beta.requires_grad_(False)
                b_val = 4.0 + 12.0 * (float(step) / float(max(1, args.beta_warmup_steps)))
                with torch.no_grad():
                    model.gibbs_beta.fill_(b_val)
            elif not model.gibbs_beta.requires_grad:
                model.gibbs_beta.requires_grad_(True)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_ce = 0.0
        step_z = 0.0
        step_th = 0.0
        last_temps = None

        for micro in range(args.grad_accum):
            starts = torch.randint(0, max_train_start, (args.batch,), generator=g)
            seq_blk = train_tokens[starts.unsqueeze(1) + offsets_pos.unsqueeze(0)].long()
            bx = seq_blk[:, :-1].to(device, non_blocking=True)
            by = seq_blk[:, 1:].to(device, non_blocking=True)
            tokens_since_log += int(bx.numel())

            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                out = model(bx, targets=by, step_idx=step_t, t_min=t_min)
                scaled_loss = out["loss"] / float(args.grad_accum)

            scaled_loss.backward()
            step_loss += out["loss"].item() / float(args.grad_accum)
            step_ce += out["ce_loss"].item() / float(args.grad_accum)
            step_z += out["z_loss"].item() / float(args.grad_accum)
            step_th += out["thermo_loss"].item() / float(args.grad_accum)
            last_temps = out["act_temps"].detach()

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        loss_accum += step_loss
        ce_accum += step_ce
        z_accum += step_z
        th_accum += step_th
        throat_ks = [
            layer.last_k_mean.item()
            for layer in model.layers
            if layer.in_throat and layer.last_k_mean is not None
        ]
        k_accum += (sum(throat_ks) / max(1, len(throat_ks))) if throat_ks else 1.0

        if (step + 1) % args.log_every == 0:
            dt = max(1e-6, time.time() - t0)
            tps = tokens_since_log / dt
            n = float(args.log_every)
            e_norm = model.embed.weight.detach().float().norm(dim=-1).mean().item()
            b_str = f" beta={model.gibbs_beta.item():.2f}" if model.gibbs_beta is not None else ""
            t_mean = last_temps.mean().item() if last_temps is not None else 0.0
            t_min_obs = last_temps.min().item() if last_temps is not None else 0.0
            peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            eta_h = ((args.steps - step - 1) * dt / n) / 3600.0
            log_line(
                f"step={step+1}/{args.steps} loss={loss_accum/n:.4f} ce={ce_accum/n:.4f} "
                f"ppl={math.exp(min(20.0, ce_accum/n)):.2f} z={z_accum/n:.5f} th={th_accum/n:.5f} "
                f"k={k_accum/n:.3f} T_mean={t_mean:.4e} T_min={t_min_obs:.4e} "
                f"|E|={e_norm:.3f}{b_str} lr={lr_val:.2e} tok/s={tps:.0f} peak={peak_gb:.2f}GiB ETA={eta_h:.2f}h"
            )
            t0 = time.time()
            tokens_since_log = 0
            loss_accum = ce_accum = z_accum = th_accum = k_accum = 0.0

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            with no_compile_eval(model):
                ev = evaluate(model, val_loader, device, use_bf16, step + 1, t_min)
                diag = lyap_and_pr_diagnostic(model, probe_x)
            gammas_F = [round(l.gammas()[0].item(), 3) for l in model.layers]
            z_weights = [round(w, 4) for w in torch.softmax(model.z_bridge.float(), dim=0).tolist()]
            is_best = ev["val_ppl"] < best_val_ppl
            if is_best:
                best_val_ppl = ev["val_ppl"]
                torch.save(
                    {
                        "step": step + 1,
                        "config": vars(args),
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_val_ppl": best_val_ppl,
                    },
                    run_dir / "aeon_pulse_best.pt",
                )
            log_line(
                f"[EVAL] step={step+1} val_ce={ev['val_ce']:.4f} val_ppl={ev['val_ppl']:.2f} "
                f"best={best_val_ppl:.2f} lyap_max={diag['lyap_max']:+.4f} L0={diag['lyap_L0']:+.4f} "
                f"gap_L{cfg.gap_layer:02d}_lyap={diag['lyap_gap']:+.4f} "
                f"PR_rel(L0={diag['pr_rel_L0']:.3f},gap={diag['pr_rel_gap']:.3f}) z_w={z_weights}"
            )
            if diag["lyap_max"] > 0.0:
                log_line(f"[ALERT] Positive Lyapunov catastrophe detected! lyap={diag['lyap']}")
            rec = {
                "step": step + 1,
                **ev,
                "best_val_ppl": best_val_ppl,
                "gammas_F": gammas_F,
                "z_bridge_w": z_weights,
                "gibbs_beta": model.gibbs_beta.item() if model.gibbs_beta is not None else None,
                "embed_rms": model.embed.weight.detach().float().norm(dim=-1).mean().item(),
                **diag,
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            with open(run_dir / "summary.json", "w") as f:
                json.dump(rec, f, indent=2)

        if (step + 1) % args.save_every == 0:
            torch.save(
                {
                    "step": step + 1,
                    "config": vars(args),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val_ppl": best_val_ppl,
                },
                run_dir / f"ckpt_{step+1}.pt",
            )


if __name__ == "__main__":
    main()
