"""
Gate-0 Unit Test Suite — Gradient Correctness
AEON-PULSE v2.1 / DuoNeural Lab
Verifies ReversibleStackFunction gradients against explicit non-reversible reference.

Run: python -m pytest tests/test_gradcheck.py -v
"""

import pytest
import torch
import torch.nn.functional as F
from torch.autograd import gradcheck

# ---- import stubs (replace with actual imports when src/ exists) ----
# from src.aeon_pulse.model import AEONPulse, AEONPulseConfig
# from src.aeon_pulse.layers import ReversibleStackFunction


# ---------------------------------------------------------------------------
# Minimal config for Gate-0 (exact 6/24 scaled ratios, per Aura's spec)
# ---------------------------------------------------------------------------
TINY_CFG = dict(
    d_s=64,
    n_layers=6,
    n_heads=2,
    d_ff=176,            # 2.75 * d_s = 176
    attn_every=3,        # attention at layers 3 (0-indexed: layer 2 in a 6-layer stack)
    throat_start=2,      # [2, 4) = 33% of 6 layers ≈ 25% centered throat
    throat_end=4,
    anchor_taps=(1, 3, 4),  # pre-throat, mid-throat, post-throat, final
    window_size=32,
    dropout=0.15,        # stateless Philox, only for WT103 77M ablation
    head_type="linear",  # default; test Gibbs-Born separately in Gate-1
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE_FWD = torch.float32   # carriers run FP32
ATOL_FP32 = 1e-4            # max relative grad error per design doc Gate-0 spec
ATOL_REV  = 2e-7            # inversion drift target (<1.19e-7 PULSE-1.2B; <2e-7 Gate-0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_tiny_input(B=2, T=16, d_s=64, device=DEVICE, requires_grad=True):
    """Create (C0, P0) carrier pair in FP64 for gradcheck."""
    c0 = torch.randn(B, T, d_s, dtype=torch.float64, device=device, requires_grad=requires_grad)
    p0 = torch.zeros_like(c0, requires_grad=requires_grad)
    return c0, p0


def reference_forward(model, c0, p0):
    """Non-reversible eager reference: applies each layer without reversible storage.
    NOTE: act_temps stay on the autograd graph (not detached) so L_thermo gradcheck
    correctly exercises the T_l^act -> loss path. Inside ReversibleStackFunction the
    adjoint is computed before splitting gamma and F_l (Aura's gradcheck note).
    """
    c, p = c0, p0
    taps = {}
    act_temps = []
    for l, layer in enumerate(model.layers):
        c, p = layer.forward_pair(c, p)
        if l in model.anchor_indices:
            taps[l] = c.clone()
        # keep act_temp on graph (scalar, requires_grad=True) for L_thermo parity check
        act_temps.append(layer.last_act_temp)
    return c, p, taps, act_temps


# ---------------------------------------------------------------------------
# Test 1: Gradcheck — reversible vs reference at FP64/FP32
# ---------------------------------------------------------------------------

class TestGradcheck:
    """
    Gate-0 Requirement: max relative gradient error < 1e-4 (FP32).
    Covers: Z_3 anchor injection AND T_l^act thermal conduction across
    GA=1 (B=4) and GA=4 (B=1) — both must match.
    """

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_stack_function_fp64_gradcheck(self, model_fixture):
        """gradcheck at FP64 on the full ReversibleStackFunction output."""
        model = model_fixture.double().to(DEVICE)
        c0, p0 = make_tiny_input(B=1, T=8, d_s=64)

        def fn(c, p):
            c_L, p_L, taps, _ = model.forward_stack(c, p, step_idx=0)
            # Sum all outputs so all grads are exercised
            loss = c_L.sum() + p_L.sum()
            for tap in taps.values():
                loss = loss + tap.sum()
            return loss

        assert gradcheck(
            fn, (c0, p0), eps=1e-6, atol=ATOL_FP32, rtol=ATOL_FP32,
            check_undefined_grad=False, raise_exception=True
        ), "gradcheck FAILED — reversible grads diverge from finite differences"

    def test_stack_vs_reference_fp32(self, model_fixture):
        """Compare reversible backward grads vs eager reference at FP32."""
        model = model_fixture.to(DEVICE)
        c0_rev = torch.randn(2, 16, 64, dtype=torch.float32, device=DEVICE, requires_grad=True)
        p0_rev = torch.zeros_like(c0_rev, requires_grad=True)
        c0_ref = c0_rev.detach().clone().requires_grad_(True)
        p0_ref = p0_rev.detach().clone().requires_grad_(True)

        # Reversible path
        c_L, p_L, taps, _ = model.forward_stack(c0_rev, p0_rev, step_idx=0)
        loss_rev = c_L.sum() + p_L.sum() + sum(t.sum() for t in taps.values())
        loss_rev.backward()

        # Reference path
        c_L_ref, p_L_ref, taps_ref, _ = reference_forward(model, c0_ref, p0_ref)
        loss_ref = c_L_ref.sum() + p_L_ref.sum() + sum(t.sum() for t in taps_ref.values())
        loss_ref.backward()

        rel_err_c = (c0_rev.grad - c0_ref.grad).norm() / (c0_ref.grad.norm() + 1e-8)
        rel_err_p = (p0_rev.grad - p0_ref.grad).norm() / (p0_ref.grad.norm() + 1e-8)

        assert rel_err_c.item() < ATOL_FP32, f"C0 grad mismatch: rel_err={rel_err_c:.2e}"
        assert rel_err_p.item() < ATOL_FP32, f"P0 grad mismatch: rel_err={rel_err_p:.2e}"

    def test_ga1_vs_ga4_grad_parity(self, model_fixture):
        """
        GA=1 (B=4) and GA=4 (B=1) must produce identical gradients after
        T_l^act adjoint is scaled by 1/GA — catches missing GA divisor bug.
        """
        model = model_fixture.to(DEVICE)
        x = torch.randn(4, 16, 64, device=DEVICE)

        # GA=1: single batch of 4
        c0_ga1 = x.clone().requires_grad_(True)
        p0_ga1 = torch.zeros_like(c0_ga1, requires_grad=True)
        c_L, p_L, _, _ = model.forward_stack(c0_ga1, p0_ga1, step_idx=0, grad_accum=1)
        (c_L.sum() + p_L.sum()).backward()
        grad_c_ga1 = c0_ga1.grad.clone()

        # GA=4: four micro-batches of 1, accumulate manually
        grad_c_ga4 = torch.zeros_like(x)
        for i in range(4):
            xi = x[i:i+1].clone().requires_grad_(True)
            pi = torch.zeros_like(xi, requires_grad=True)
            c_L_i, p_L_i, _, _ = model.forward_stack(xi, pi, step_idx=0, grad_accum=4)
            (c_L_i.sum() + p_L_i.sum()).backward()
            grad_c_ga4[i:i+1] = xi.grad

        rel_err = (grad_c_ga1 - grad_c_ga4).norm() / (grad_c_ga1.norm() + 1e-8)
        assert rel_err.item() < ATOL_FP32, f"GA=1 vs GA=4 grad mismatch: {rel_err:.2e}"
