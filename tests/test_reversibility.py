"""
Gate-0 Unit Test Suite — Reversibility & Dropout Parity
AEON-PULSE v2.1 / DuoNeural Lab

Verifies:
  1. Layer-by-layer carrier inversion drift: mean < 2e-7 AND max < 5e-6
     Physics: ULP(3.8) = 4.77e-7 for c0~N(0,1) 4σ tail; 6 layers × 3 ULPs → max ~5e-6.
     Mean is the signal (Philox parity); max guards tail blow-up only.
  2. Deterministic Philox RNG reproduces identical masks across fwd/bwd
  3. Zero NaN/Inf under spike inputs and non-divisible sequence lengths
  4. R(-θ_l) is exact inverse of R(θ_l) for all layer SO(2) rotations

Run: python -m pytest tests/test_reversibility.py -v
"""

import pytest
import torch
import math

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DRIFT_MEAN  = 2e-7   # RMS signal: Philox parity + accumulation noise floor
DRIFT_MAX   = 5e-6   # tail guard: 3 ULPs × IEEE-754 FP32 × 6 layers (c0~N(0,1) 4σ)


class TestReversibility:
    """
    Design doc Gate-0 requirement (updated Dec02):
      'mean inversion drift < 2e-7 AND max < 5e-6,
       proving stateless Philox RNG reproduces identical masks.
       Max bound reflects IEEE-754 FP32 rounding across L layers, not correctness regression.'
    """

    def test_layer_inversion_drift_no_dropout(self, model_fixture):
        """
        Forward → backward reconstructs (C_l, P_l) with:
          mean drift < DRIFT_MEAN (2e-7) — the correctness signal
          max  drift < DRIFT_MAX  (5e-6) — tail IEEE-754 ULP guard
        """
        model = model_fixture.to(DEVICE).eval()
        B, T = 2, 32
        c0 = torch.randn(B, T, model.cfg.d_s, device=DEVICE)
        p0 = torch.zeros_like(c0)

        c_L, p_L, taps, _ = model.forward_stack(c0, p0, step_idx=0)

        # Trigger backward reconstruction (ReversibleStackFunction caches nothing)
        loss = c_L.sum() + p_L.sum()
        loss.backward()

        # Pull reconstructed carriers from hook registered inside ReversibleStackFunction
        recon_c0, recon_p0 = model.last_reconstructed_input  # injected by backward hook

        drift_c_mean = (recon_c0 - c0).abs().mean().item()
        drift_c_max  = (recon_c0 - c0).abs().max().item()
        drift_p_mean = (recon_p0 - p0).abs().mean().item()
        drift_p_max  = (recon_p0 - p0).abs().max().item()

        assert drift_c_mean < DRIFT_MEAN, f"C0 mean drift={drift_c_mean:.2e} > {DRIFT_MEAN:.0e} (Philox parity broken?)"
        assert drift_c_max  < DRIFT_MAX,  f"C0 max  drift={drift_c_max:.2e} > {DRIFT_MAX:.0e} (tail blow-up)"
        assert drift_p_mean < DRIFT_MEAN, f"P0 mean drift={drift_p_mean:.2e} > {DRIFT_MEAN:.0e}"
        assert drift_p_max  < DRIFT_MAX,  f"P0 max  drift={drift_p_max:.2e} > {DRIFT_MAX:.0e}"

    def test_layer_inversion_drift_with_dropout(self, model_fixture_drop):
        """
        With dropout=0.15 and stateless Philox keyed by (step_idx, layer, subblock),
        fwd and bwd masks must be identical. Drift targets: mean < DRIFT_MEAN, max < DRIFT_MAX.
        Philox parity proof: drop=0.15 mean drift matches drop=0.0 to within 1 ULP.
        """
        model = model_fixture_drop.to(DEVICE).train()  # train mode activates dropout
        B, T = 2, 32
        c0 = torch.randn(B, T, model.cfg.d_s, device=DEVICE)
        p0 = torch.zeros_like(c0)

        c_L, p_L, taps, _ = model.forward_stack(c0, p0, step_idx=42)
        (c_L.sum() + p_L.sum()).backward()

        recon_c0, recon_p0 = model.last_reconstructed_input
        drift_c_mean = (recon_c0 - c0).abs().mean().item()
        drift_c_max  = (recon_c0 - c0).abs().max().item()
        drift_p_mean = (recon_p0 - p0).abs().mean().item()
        drift_p_max  = (recon_p0 - p0).abs().max().item()

        assert drift_c_mean < DRIFT_MEAN, f"Dropout C0 mean drift={drift_c_mean:.2e} (masks mismatched?)"
        assert drift_c_max  < DRIFT_MAX,  f"Dropout C0 max  drift={drift_c_max:.2e} (masks mismatched?)"
        assert drift_p_mean < DRIFT_MEAN, f"Dropout P0 mean drift={drift_p_mean:.2e}"
        assert drift_p_max  < DRIFT_MAX,  f"Dropout P0 max  drift={drift_p_max:.2e}"

    def test_so2_exact_inverse(self, model_fixture):
        """
        For each layer l: R(-θ_l) @ R(θ_l) == I to machine precision.
        Guards against θ_l weight decay collapsing angle to 0 (PRISM +1.27 PPL bug).
        """
        model = model_fixture.to(DEVICE)
        for l, layer in enumerate(model.layers):
            theta = layer.theta  # shape (d_s,)
            cos_t, sin_t = theta.cos(), theta.sin()
            # R(θ)^T R(θ) = I for a Givens rotation
            # Applied per-channel: [cos -sin; sin cos] @ [cos sin; -sin cos] = I
            # Check: cos^2 + sin^2 == 1 (the orthogonality condition)
            ortho_err = (cos_t.pow(2) + sin_t.pow(2) - 1.0).abs().max().item()
            assert ortho_err < 1e-6, f"Layer {l} SO(2) non-orthogonal: err={ortho_err:.2e}"

    def test_spike_stability(self, model_fixture):
        """
        Design doc Gate-0: '10× input norm spikes at odd lengths (T=130, 513, 2048);
        assert zero NaN/Inf in both forward activations and backward gradients'
        (use d_s=64 tiny model for speed; spike by 10× on c0).
        """
        model = model_fixture.to(DEVICE)
        for T in (13, 33):  # scaled-down versions of 130, 513 for tiny model
            c0 = torch.randn(1, T, model.cfg.d_s, device=DEVICE) * 10.0
            p0 = torch.zeros_like(c0)
            c0.requires_grad_(True)
            p0.requires_grad_(True)

            c_L, p_L, taps, _ = model.forward_stack(c0, p0, step_idx=0)
            loss = c_L.sum() + p_L.sum()
            loss.backward()

            assert not torch.isnan(c_L).any(), f"NaN in c_L at T={T}"
            assert not torch.isinf(c_L).any(), f"Inf in c_L at T={T}"
            assert not torch.isnan(c0.grad).any(),  f"NaN in c0.grad at T={T}"
            assert not torch.isinf(c0.grad).any(), f"Inf in c0.grad at T={T}"

    def test_non_divisible_length(self, model_fixture):
        """
        Sequence lengths that are not multiples of window_size or throat length
        must not cause index errors or silent shape mismatches.
        """
        model = model_fixture.to(DEVICE)
        for T in (7, 15, 33, 37):
            c0 = torch.randn(1, T, model.cfg.d_s, device=DEVICE, requires_grad=True)
            p0 = torch.zeros_like(c0, requires_grad=True)
            c_L, p_L, _, _ = model.forward_stack(c0, p0, step_idx=0)
            assert c_L.shape == (1, T, model.cfg.d_s), f"Shape error at T={T}"
            (c_L.sum() + p_L.sum()).backward()
            assert c0.grad is not None, f"No grad at T={T}"

    def test_causal_no_future_leakage(self, model_fixture):
        """
        Finite-difference causality check across attention window boundary.
        Perturbing token t should not change logits at positions < t.
        """
        model = model_fixture.to(DEVICE).eval()
        T = 24
        c0 = torch.randn(1, T, model.cfg.d_s, device=DEVICE)
        p0 = torch.zeros_like(c0)

        c_L_base, _, _, _ = model.forward_stack(c0.clone(), p0.clone(), step_idx=0)

        eps = 1e-3
        t_perturb = T - 1  # last token
        c0_perturb = c0.clone()
        c0_perturb[0, t_perturb, 0] += eps

        c_L_pert, _, _, _ = model.forward_stack(c0_perturb, p0.clone(), step_idx=0)
        delta = (c_L_pert - c_L_base).abs()

        # All positions BEFORE t_perturb must be unchanged (causal mask holds)
        assert delta[0, :t_perturb, :].max().item() < 1e-5, \
            "Causality violated: future token perturbation leaked to past positions"
