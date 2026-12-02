# Unified AEON-PULSE: Exhaustive Architecture & Physics Design Specification (`v2.1 Hardened`)

> **Classification:** Pre-Launch Experimental Research Architecture (Not Production)  
> **Authors:** Jesse, Aura, and Archon — [DuoNeural](https://github.com/DuoNeural)  
> **Target Hardware:** Single 16 GB GPU (`NVIDIA RTX 5070 Ti`, Blackwell `GB203`, `15,838.8 MiB` usable VRAM, `48 MB` L2 cache, `896 GB/s` GDDR7)  
> **Revision Lineage:** Synthesizes `AEON-PULSE v1.0` + `v2.0 Forensic Red-Team` + **Archon Additions 1–8** (Wave-176/177 & Depth-Temperature Topology Laws) + **Aura Second-Order Audit (`v2.1`)** (AMP pole safety, Gibbs-Born radial WD immunity, `gradcheck`-exact $T_l^{\text{act}}$ adjoints, `FlexAttention` LSE sink proof).

---

## Table of Contents
1. [Design Philosophy & Empirical Provenance](#1-design-philosophy--empirical-provenance)
2. [Reversible Dual-Carrier Backbone & Unified Autograd Stack](#2-reversible-dual-carrier-backbone--unified-autograd-stack)
3. [Pre-Normalized $Z_3$ Trisection Dual-Stream Readout](#3-pre-normalized-z_3-trisection-dual-stream-readout)
4. [3:1 Sequence Mixing: Unitary-Lindbladian OU Scan & FlexAttention KAM-SWA](#4-31-sequence-mixing-unitary-lindbladian-ou-scan--flexattention-kam-swa)
5. [Centered 25% Token-Local Holographic Throat (`G_l` Only)](#5-centered-25-token-local-holographic-throat-g_l-only)
6. [Active-Innovation 0th/3rd-Law Thermal Conduction (`T_l^{\text{act}}`)](#6-active-innovation-0th3rd-law-thermal-conduction-t_lact)
7. [Output Heads: L2-Tiled Linear Softmax vs. Gibbs-Born Projective POVM](#7-output-heads-l2-tiled-linear-softmax-vs-gibbs-born-projective-povm)
8. [Optional Stage-2 Tangent-Space Hyperbolic Throat Adapter](#8-optional-stage-2-tangent-space-hyperbolic-throat-adapter)
9. [Topology Laws, `M_eff = 0` Target, and Hyperparameter Calibration (Archon + AEON)](#9-topology-laws-m_eff--0-target-and-hyperparameter-calibration)
10. [Compiler Architecture, L2 Residency, and Corrected 16 GB VRAM Accounting](#10-compiler-architecture-l2-residency-and-corrected-16-gb-vram-accounting)
11. [Forensic Red-Team Ledger (`v1.0 → v2.1`, 13 Resolved Failure Modes)](#11-forensic-red-team-ledger-v10--v21-13-resolved-failure-modes)
12. [Gated Validation Protocol (`Gate 0 → Gate 2`)](#12-gated-validation-protocol-gate-0--gate-2)
13. [Appendix A: Topology & Lyapunov Diagnostic Spec (Archon Review Hook)](#13-appendix-a-topology--lyapunov-diagnostic-spec-archon-review-hook)

---

## 1. Design Philosophy & Empirical Provenance

**AEON-PULSE** rejects brute-force stacking of incompatible research mechanisms. Every component in `v2.1` earns its footprint through one of three hard constraints verified across DuoNeural's prior families:

1. **No Kernel Serialization During Pretraining:** Full Clifford sheaf blocks (`RMSN`, `19,599 MiB` peak VRAM at `49.28M` params) and interleaved `FP32` Thomas-Wigner hyperbolic loops (`Bismuth-104M`, `~3,180 tok/s` vs `8–10×` faster Euclidean controls on RTX 5070 Ti) destroy pretraining throughput. `AEON-PULSE` replaces Clifford sheaves with scalar adjoint thermal conduction ($<100$ bytes/step overhead) and defers hyperbolic routing to a Stage-2 throat exit adapter.
2. **Preserve `O(1)` Depth Memory Without Symmetry Collapse:** Input-dependent `(C, P)` mixing $\theta_t(C_l, P_l, e_t)$ (`AEON`) prevents activation-free exact inversion, while pure uncoupled dual streams cause energy imbalance (`5.89 / 8.24`) and `+1.27 PPL` loss (`PRISM`). Fixing per-channel $\theta_l \in \mathbb{R}^{D_s}$ as a pure learned parameter ($\theta_0 = \pi/4$, zero WD) preserves exact `R(-theta_l)` inversion (`<1.19e-7` drift in `PULSE-1.2B`) while maintaining balanced carrier energy (`6.37 / 6.53` in `PRISM dualread_lin`).
3. **Pure 3:1 Unitary-Lindbladian + KAM-SWA Linear Mixing:** Replacing half of PRISM's OU scans with Gated DeltaNet (`rpp_delta`) cost `+4.19 PPL` (`126.34` vs `122.15`) and dropped throughput (`~19,500` vs `~26,800 tok/s`), while global $O(T^2)$ attention violates linear scaling. A `3:1` alternation of $O(\log T)$ complex OU scan and $O(T \cdot W)$ Golden-Ratio KAM-RoPE sliding-window attention preserves strict $O(T)$ scaling and monotonic multi-horizon generalization.

> **Disclaimer:** No end-to-end training run of the unified `AEON-PULSE` codebase has executed yet. Cross-system claims are grounded in individual DuoNeural system benchmarks (`AEON` on GPT-2 `50,257` vocab / WT2 & WT103, `PRISM` & `T-RMSN` on `cosmo2` `49,152` WT103, `PULSE-1.2B` on `cosmo2`, `Bismuth-104M` on FineWeb-Edu) and are gated behind Gate 0 and Gate 1 before full scaling.

---

## 2. Reversible Dual-Carrier Backbone & Unified Autograd Stack

### 2.1 Embedding Initialization & Dimension Constraints
- **Vocabulary & Width:** $V = 49,152$ (`cosmo2` tokenizer). Carrier width $D_s$ MUST satisfy $D_s \bmod 64 = 0$ (enforcing `T-RMSN`'s balanced Casimir constraint $r = D_s \bmod M_w = 0$ and Blackwell Tensor Core tile alignment), giving $D_c = D_s / 2$ complex coordinates.
- **Zero-Projection Tied Initialization:** Shared real-packed complex embedding table $E \in \mathbb{R}^{V \times D_s}$ initializes carriers directly as:
  $$(C_0, P_0) = \big(E[x],\; \mathbf{0}\big) \in \mathbb{R}^{B \times T \times D_s} \times \mathbb{R}^{B \times T \times D_s}$$
  When $L00$'s initial $SO(2)$ rotation $\theta_0 = \pi/4$ executes, $(\tilde{C}_0, \tilde{P}_0) = (\frac{1}{\sqrt{2}} E[x], \frac{1}{\sqrt{2}} E[x])$ starts in exact 1:1 initial energy equipartition with zero extra parameters.
  - *Gibbs-Born Head Exception (Aura Catch 1):* When running the normalized Gibbs-Born POVM challenger, see Section 7.2 for radial weight-decay protection of $E$.

### 2.2 Reversible Layer Equations (FP32 Carriers, BF16 Sub-Blocks)
All carrier additions and $SO(2)$ rotations run strictly in **FP32**; internal linear GEMMs inside $F_l$ and $G_l$ execute in **BF16**. At layer $l \in \{0, \dots, L-1\}$:

1. **Per-Channel $SO(2)$ Givens Mix ($\theta_l \in \mathbb{R}^{D_s}$, init $\pi/4$, `wd = 0.0`):**
   $$\begin{pmatrix} \tilde{C}_l \\ \tilde{P}_l \end{pmatrix} = \begin{pmatrix} \operatorname{diag}(\cos \theta_l) & -\operatorname{diag}(\sin \theta_l) \\ \operatorname{diag}(\sin \theta_l) & \operatorname{diag}(\cos \theta_l) \end{pmatrix} \begin{pmatrix} C_l \\ P_l \end{pmatrix}$$
   Note: channel-wise $\theta_l \in \mathbb{R}^{D_s}$ applies identically across batch and sequence tokens $(B, T)$, making the Jacobian strictly orthogonal ($R(\theta_l)^T = R(-\theta_l)$, $\det = 1$) and trivially invertible in FP32.

2. **Smooth DHP Floor Cooling Scales ($\gamma_{l,F}, \gamma_{l,G} \in \mathbb{R}$ or $\mathbb{R}^{1}$, `wd = 0.0`):**
   To obey the **Lattice-4D DHP Floor Law** ($\gamma \ge 0.20$) without dead clamping gradients when weight decay or dynamics push toward zero:
   $$\gamma_{l,\bullet} = \gamma_{\text{floor}} + \operatorname{softplus}(\alpha_{l,\bullet}), \qquad \gamma_{\text{floor}} = 0.20$$
   Initialize $\alpha_{l,\bullet} = \log\!\big(e^{\gamma^{\text{ads}}_{l} - 0.20} - 1\big)$ following AEON's AdS $c_7$ cooling profile ($\gamma^{\text{ads}}_l \in [0.25, 0.50]$, cooler in the central holographic throat, warmer in outer layers).

3. **Triangular Reversible Updates:**
   $$\Delta C_l = \gamma_{l,F}\, F_l\!\big(\operatorname{RMSNorm}_{l,F}(\tilde{P}_l)\big), \qquad C_{l+1} = \tilde{C}_l + \Delta C_l$$
   $$\Delta P_l = \gamma_{l,G}\, G_l\!\big(\operatorname{RMSNorm}_{l,G}(C_{l+1})\big), \qquad P_{l+1} = \tilde{P}_l + \Delta P_l$$

4. **Depth-Scaled Output Weight Initialization:**
   Initialize the terminal projections $W_{\text{out}} \in \mathbb{R}^{D_s \times D_s}$ inside $F_l$ and $W_{\text{down}} \in \mathbb{R}^{D_s \times d_{\text{ff}}}$ inside $G_l$ with:
   $$\sigma_{\text{init}} = \frac{0.02}{\sqrt{2L}}$$
   This keeps early cumulative Jacobians near identity across $L = 24$ and protects $L00$–$L01$ anchors from premature step-500 crystallization (`AEON wt103_84M_L20` failure mode).

### 2.3 Unified `ReversibleStackFunction` & Non-Equidistant $Z_3$ Backward Topology
Wrapping individual layers in separate `autograd.Function` calls causes PyTorch's tape to retain intermediate `(C_l, P_l)` handles unless tensors are manually stripped, collapsing $O(1)$ VRAM back to $O(L)$. Instead, **all $L$ layers execute inside one unified `ReversibleStackFunction(torch.autograd.Function)`**:

- **Forward Outputs:** Given $(C_0, P_0)$, static step counter `step_idx`, active thermal targets/weights, and sorted anchor layer indices $\mathcal{A} = \{a_1, a_2, a_3\}$ (post-layer $C_{l+1}$ snapshots: **`{4, 7, 10}`** for $L=16$; **`{7, 11, 15}`** for $L=24$, capturing pre-throat, mid-throat, and post-throat boundaries), forward executes $l = 0 \dots L-1$ without saving per-layer activations and returns `(C_L, P_L, C_{a1}, C_{a2}, C_{a3}, act_temps_tensor)`. Only `(C_L, P_L)` and the parameter tensors are retained in context for backward inversion (3 BF16 crystal anchors live outside the reversible context on the outer autograd graph, costing $3 \cdot B T D_s \cdot 2\text{ B} = 48.0\text{ MiB}$ at `B·T·D_s = 8.39M`).
- **Exact Backward Ordering (Invariant to Non-Equidistant $Z_3$ Taps):**
  During backward from $l = L-1$ down to $0$, PyTorch supplies upstream gradients `(dC_L, dP_L, dC_{a1}, dC_{a2}, dC_{a3})` plus detached `∂L_thermo / ∂T_l^act` adjoint scalars (computed once between forward completion and backward start — wait: see Section 6 for how `L_thermo` triggers clean single-pass backward!). Let running gradients `(gC, gP)` start at `(dC_L, dP_L)` and running states `(C, P)` start at `(C_L, P_L)`:
  1. **Inject Anchor Tap Gradient FIRST (`top of step l`):**
     Since tap $C_{a_i}$ equals $C_{l+1}$ at $l = a_i$ — which in forward branched to (i) $G_l$'s input, (ii) layer $l+1$, and (iii) the $Z_3$ bridge — its upstream gradient entering layer $l$ MUST sum `l+1`'s gradient and tap `a_i`'s gradient **before** running $G_l$ backward:
     $$\text{if } l \in \mathcal{A}: \quad gC \leftarrow gC + dC_{a_i}$$
     *(This holds identically whether anchor indices are equidistant like `{7, 11, 15, 23}` in $L=24$ or uneven like `{4, 7, 10, 15}` in $L=16$!)*
  2. **Invert $G_l$ & Recompute Locally (with Identical Philox Seed `(step_idx, l, 1)`):**
     Re-run $y_G = \operatorname{G}_l(\operatorname{RMSNorm}_{l,G}(C))$ inside local `torch.enable_grad()`, invert $\tilde{P}_l = P - \gamma_{l,G} y_G$ in FP32, inject active-innovation thermal gradient into `d_deltaP` (Section 6), accumulate parameter grads `(dparams_G, d_alpha_G)` and add `dC_from_G` into `gC`, then **drop local $G_l$ graph immediately**.
  3. **Invert $F_l$ & Recompute Locally (with Identical Philox Seed `(step_idx, l, 0)`):**
     Re-run $y_F = \operatorname{F}_l(\operatorname{RMSNorm}_{l,F}(\tilde{P}_l))$ inside local `torch.enable_grad()`, invert $\tilde{C}_l = C - \gamma_{l,F} y_F$ in FP32, inject active-innovation thermal gradient into `d_deltaC`, accumulate `(dparams_F, d_alpha_F)` and add `dP_from_F` into `gP`, then **drop local $F_l$ graph immediately**.
  4. **Invert Orthogonal Rotation in FP32:**
     $$(C, P) \leftarrow R(-\theta_l)(\tilde{C}_l, \tilde{P}_l), \qquad (gC_{\text{prev}}, gP_{\text{prev}}) \leftarrow R(-\theta_l)(gC, gP) + \text{exact } d\theta_l$$
  - **Stateless Philox Dropout Parity:** In FineWeb-Edu (`361M` scale), `drop = 0.0`. For small-corpus `WT103` (`77M` ablation, `drop = 0.10–0.20`), naive `torch.nn.Dropout` produces $G_l^{\text{bwd}} \neq G_l^{\text{fwd}}$, injecting $O(1)$ inversion error that diverges exponentially across $L=16$. Using `torch.cuda.default_generators` state saving breaks `torch.compile`, so `AEON-PULSE` implements stateless counter-based **Philox-4x32 dropout** seeded deterministically from `(step_idx, layer_idx, subblock_id, k_iter)`, guaranteeing bit-identical masks under `torch.compile(fullgraph=True)` and `< 1.2e-7` inversion drift!

---

## 3. Pre-Normalized $Z_3$ Trisection Dual-Stream Readout

In raw summation $C_{\text{out}} = \sum w_a C_a$, terminal norms ($\|C_L\| > \|C_{L/3}\|$) drown out earlier crystal states. Following `AEON v3.4` + `PRISM v1.3–1.4`:
$$C_{\text{out}} = \sum_{a \in \mathcal{A} \cup \{L-1\}} w_a \, \operatorname{RMSNorm}_a(C_a), \qquad w = \operatorname{softmax}(z_{\text{bridge}}) \in \Delta^3$$
$$h_{\text{final}} = \big[\operatorname{RMSNorm}_C(C_{\text{out}})\; ; \; \operatorname{RMSNorm}_P(P_L)\big] \in \mathbb{R}^{B \times T \times 2 D_s}$$
$$\psi_{\text{raw}} = W_{\text{bridge}} h_{\text{final}} \in \mathbb{R}^{B \times T \times D_s} \quad (\text{ZERO dropout between } h_{\text{final}} \text{ and head!})$$
Eliminating readout dropout avoids AEON's `+22.91 PPL` corruption penalty (`v3.4`) while dedicated per-anchor norms balance crystal scales cleanly across $L=16$ and $L=24$.

---

## 4. 3:1 Sequence Mixing: Unitary-Lindbladian OU Scan & FlexAttention KAM-SWA

Layers follow a strict `3:1` cadence: three OU scan blocks followed by one Golden-Ratio KAM-RoPE sliding-window attention block:
- **`L = 16` (`77M`):** Attention at `{3, 7, 11, 15}` (`12` scan + `4` attention).
- **`L = 24` (`361M`):** Attention at `{3, 7, 11, 15, 19, 23}` (`18` scan + `6` attention).

Every sequence mixer $F_l$ runs **strictly once per layer** (never inside the ACT loop), preserving clean recurrent/KV causality and exact parameter parity (`4 D_s^2` projections in both scan and attention blocks).

### 4.1 Unitary-Lindbladian Dual-Timescale Complex OU Scan (75% of Layers)
1. **Horizontally Fused BF16 Input Projection (`D_s -> 3 D_s`):**
   Produces `[u_re (D_s/2), u_im (D_s/2), theta_tilde (D_s/2), delta_gamma (D_s/2), z_gate (D_s)]` across $H = D_s / 64$ complex heads ($d_c = 32$ complex dimensions per head).
2. **Singularity-Free FP32 Pole Dynamics (AMP-Disabled!):**
   Explicitly disable `autocast` (`with torch.amp.autocast('cuda', enabled=False):`) and cast dynamics to `FP32`:
   $$\gamma_t = \operatorname{clamp}\!\big(\exp(\log \gamma_{\text{base}} + \tanh(\Delta\gamma_t)),\; 10^{-4},\; 5.0\big)$$
   $$\theta_t = \pi \tanh(\tilde{\theta}_t), \qquad g_t = \sqrt{\max\!\big(-\operatorname{expm1}(-2\gamma_t),\; 10^{-8}\big)}$$
   - *Pole Initialization (`wd = 0.0` on `log_gamma_base`):* Half of the $D_c = D_s/2$ channels log-uniformly span fast poles $\tau \in [1, 32]$ ($\gamma_{\text{base}} = 1/\tau$) and half span slow long-context poles $\tau \in [64, 1024]$.
   - *Derivative Cancellation Proof:* Because $\gamma_t = \exp(\log\gamma_{\text{base}} + \tanh\Delta\gamma_t)$, $\frac{\partial g_t}{\partial \Delta\gamma_t} = \frac{e^{-2\gamma_t}\gamma_t}{g_t}(1 - \tanh^2\Delta\gamma_t) \approx \sqrt{\frac{\gamma_t}{2}}(1 - \tanh^2\Delta\gamma_t) \to 0$ cleanly as $\gamma_t \to 0^+$. Slow poles ($\tau=1024 \Rightarrow e^{-6.93-1} \approx 3.6\times 10^{-4} > 10^{-4}$) remain comfortably inside the smooth basin.
   - *`-\operatorname{expm1}(-2\gamma_t)` Accuracy:* Eliminates catastrophic floating-point cancellation in `1 - exp(-2*gamma_t)` for small $\gamma_t$.
3. **O(log T) Blelloch Triton Complex Prefix Scan (`duoneural::complex_ul_scan`):**
   Compose $a_t = \exp(-i\theta_t - \gamma_t) \in \mathbb{C}$ ($\|a_t\| = e^{-\gamma_t} \le 1$) and $b_t = g_t (u_{\text{re},t} + i u_{\text{im},t}) \in \mathbb{C}$ inside the associative semigroup:
   $$(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\; a_2 b_1 + b_2)$$
   *Requirement (`Aura Catch`):* Both forward and backward scan accumulations across all $\lceil\log_2 T\rceil = 11$ Blelloch tree levels (`T = 2048`) MUST execute in `FP32` (`complex64` / paired `fp32` real/imag registers), preventing multi-step BF16 mantissa decay of pole gradients.
4. **Post-Scan Complex-Modulus RMSNorm (`H` heads, $d_c = 32$):**
   For slow poles ($\tau = 1024$), steady-state gain on correlated language DC components grows as $\sqrt{2\tau} \approx 45.3\times$. Rescaling each complex head vector $h_t \in \mathbb{C}^{d_c}$ by its modulus RMS:
   $$\hat{h}_t = \frac{h_t}{\sqrt{\frac{1}{d_c}\sum_{j=1}^{d_c} |h_{t,j}|^2 + \epsilon}}$$
   kills DC amplitude drift while preserving exact $U(1)$ complex phase relationships before $\operatorname{SiLU}(z_{\text{gate}}) \odot \operatorname{pack}(\hat{h}_t)$ and `W_out` (`D_s -> D_s`).

### 4.2 FlexAttention Golden-Ratio KAM-RoPE Sliding-Window Attention (25% of Layers)
1. **Fused QKV + QK-RMSNorm:** Project `D_s -> 3 D_s` ($H$ heads, $d_h = 64$, matching `PRISM v0.3`'s `-5.23 PPL` win over $d_h=32$), then apply per-head **QK-RMSNorm** before rotary rotation to bound $L=24$ attention logit norms.
2. **Golden-Ratio KAM-RoPE:**
   $$\omega_{m,h} = 10000^{-2m/d_h} \left(1 + 0.05 \cos\!\big(2\pi (m + h\phi^{-1})\phi^{-1}\big)\right), \qquad \phi^{-1} = \frac{\sqrt{5}-1}{2}$$
   Breaks rational cross-head phase lock resonances, enabling `AEON`'s measured `-0.13%` to `-6.18%` $8\times$ extrapolation improvements without positional embeddings.
3. **True $O(T \cdot W)$ `FlexAttention` + `return_lse` Learnable Sink (`Aura Catch 2`):**
   - Standard PyTorch `SDPA` with custom `"window + pos-0"` masks allocates an $O(T^2)$ dense mask, AND unmasked token `0` hijacks arbitrary continuation tokens in packed FineWeb-Edu streams.
   - Instead, we compile a cached `BlockMask` via `create_block_mask` for causal window `(q_idx >= kv_idx) & (q_idx - kv_idx < W)`, achieving true $O(T \cdot W)$ fused Triton execution.
   - To inject a **virtual zero-value learnable sink logit** $z_{\text{sink},h} \in \mathbb{R}$ (`init = 0.0`, `wd = 0.0`) *without* wasting dummy KV slots or distorting RoPE, invoke `out_real, lse = flex_attention(q, k, v, block_mask=mask, return_lse=True)` (FP32 `lse` of shape `(B, H, T)` costs `1.0 MiB` at `B=8, T=2048`), and rescale via exact algebraic identity:
     $$Z_{\text{new}} = e^{\text{lse}} + e^{z_{\text{sink},h}} \implies O_{\text{sink}} = O_{\text{real}} \cdot \frac{e^{\text{lse}}}{e^{\text{lse}} + e^{z_{\text{sink},h}}} = O_{\text{real}} \cdot \sigma(\mathrm{lse} - z_{\text{sink},h})$$
   - *Horizon Law 2D Note (`Archon Addition 3`):* `AEON v4.2/v4.3` proved monotonic improvement at context length $T_{\text{eval}}$ requires $W \ge T_{\text{train}}$. Thus `77M` with `T_train=512, W=256` saturates past `512` (valid for fast ablation only), whereas `361M` uses `W = 1024` (or `2048`) at `T_train = 2048`.

---

## 5. Centered 25% Token-Local Holographic Throat (`G_l` Only)

- **Location:** Centered symmetric 25% band $\mathcal{T} = [\lfloor 0.375L \rfloor, \lfloor 0.625L \rfloor)$ — **`L06–L09`** for $L=16$, **`L09–L14`** for $L=24$ — matching `AEON`'s U-curve minimum (`[6,10): 110.04` vs `[6,8): 112.48` vs `[4,12): 119.29`).
- **Outside Throat:** `G_l` executes a single horizontally fused `SwiGLU` (`[D_s -> 2 d_ff]` gate/up + `[d_ff -> D_s]` down, $d_{\text{ff}} = 2.75 D_s$).
- **Inside Throat (`K_max = 3`, statically unrolled):**
  Only the token-local `SwiGLU` `G_l` runs `k = 1, 2, 3` weight-tied iterations over inner residual state $x^{(k)} = \operatorname{RMSNorm}(x^{(k-1)} + y^{(k)})$ (with $x^{(0)}$ normalized entry state), enabling both branchless `torch.compile(fullgraph=True)` execution and clean **token-level early-exit inference** without corrupting upstream KV/scan states.
- **Universal Contraction Signal (Works Equally on Scan & Attention Layers):**
  $$\tilde{r}_1 = \operatorname{detach}\!\left(\frac{\|y^{(1)}\|_2}{\sqrt{D_s}}\right), \qquad \tilde{r}_k = \operatorname{detach}\!\left(\frac{\|y^{(k)} - y^{(k-1)}\|_2}{\|y^{(k-1)}\|_2 + 10^{-5}}\right) \;\;(k \ge 2)$$
  $$s_k = \big[\tilde{r}_k,\; \operatorname{detach}(\|x^{(k-1)}\|_2 / \sqrt{D_s})\big], \qquad h_k = \sigma(W_h s_k + b_h)$$
  accumulated via differentiable branchless stick-breaking (`torch.where`, $\rho_{\min} = 0.05$, zero `.item()` calls).
- **Anti-Collapse Mutual-Information Ponder Loss:**
  Combines a warmed-up dead-zone ponder hinge targeting mean expected steps $\bar{K} \in [1.35, 1.85]$ with **Mutual-Information Routing Regularization** maximizing marginal exit entropy while minimizing conditional per-token halting entropy:
  $$\mathcal{L}_{\text{MI}} = \lambda_{\text{MI}} \big(H_{\text{cond}}(p_{\text{halt}} \mid x) - H_{\text{marg}}(\bar{p}_{\text{halt}})\big)$$
  driving genuine token specialization ($\operatorname{corr}(k, \text{surprise}/\text{CE}) > 0$) instead of uniform probability collapse.

---

## 6. Active-Innovation 0th/3rd-Law Thermal Conduction ($T_l^{\text{act}}$)

Naive variance temperature $T_l = \operatorname{Var}(C_{l+1}, P_{l+1})$ lets dead layers ($F_l = G_l = 0$) masquerade as isothermal because $R(\theta_l)$ is norm-preserving! We redefine layer temperature strictly as **active innovation energy** (per-element mean squared update):
$$T_l^{\text{act}} = \frac{1}{2 B T D_s} \Big( \|\Delta C_l\|_F^2 + \|\Delta P_l\|_F^2 \Big), \qquad \Delta C_l = \gamma_{l,F} F_l, \quad \Delta P_l = \gamma_{l,G} G_l$$
Compute `L` scalar values $T_0^{\text{act}}, \dots, T_{L-1}^{\text{act}}$ (`< 100 bytes`) during the reversible forward pass and compute the Fourier + 3rd-Law ground-state objective after forward finishes:
$$\mathcal{L}_{\text{thermo}} = \lambda_T \sum_{l=0}^{L-2} \kappa_l \big(T_l^{\text{act}} - T_{l+1}^{\text{act}}\big)^2 + \lambda_3 \sum_{l=0}^{L-1} \max\!\big(0,\; T_{\min}(t) - T_l^{\text{act}}\big)^2$$
where $T_{\min}(t)$ cosine-anneals gently along the 3rd-Law schedule.

> **Exact Chain-Rule Adjoint & `gradcheck` Parity (`Aura Catch 2`):**  
> Because $T_l^{\text{act}}$ depends on $\Delta C_l = \gamma_{l,F} F_l$ and $\Delta P_l = \gamma_{l,G} G_l$, let $\eta_l = \frac{\partial \mathcal{L}_{\text{thermo}}}{\partial T_l^{\text{act}}} \cdot \frac{1}{B T D_s \cdot \text{GA}}$ (scaled by `1 / grad_accum_steps` so `GA=4` matches `GA=1` identically!). Inside `ReversibleStackFunction.backward`, inject $\eta_l \Delta P_l$ directly into $d(\Delta P_l)$ **before** splitting into $d\gamma_{l,G}$ and $dG_l$, and $\eta_l \Delta C_l$ directly into $d(\Delta C_l)$ **before** splitting into $d\gamma_{l,F}$ and $dF_l$ (WITHOUT feeding back into upstream $\tilde{C}_l, \tilde{P}_l$ residuals!). Notice: if $\mathcal{L}_{\text{thermo}}$ is passed through `ReversibleStackFunction`'s scalar `act_temps_tensor` output on the main autograd graph, PyTorch autograd computes $\eta_l$ automatically and feeds `d_act_temps[l]` straight into `backward` — giving **exact `FP64/FP32 gradcheck` agreement** between the reversible stack and a naive non-reversible reference!

---

## 7. Output Heads: L2-Tiled Linear Softmax vs. Gibbs-Born Projective POVM

Both heads share an identical **L2-tiled Triton kernel (`C = 128` token chunking)** so the two BF16 intermediate logit buffers ($2 \times 128 \times 49,152 \times 2\text{ B} = 24.00\text{ MiB} = 25.17\text{ MB}$) stay 50% L2-resident inside the RTX 5070 Ti's `48 MB` L2 cache (`C = 64` reduces to `12.00 MiB` on cards with smaller L2).

### 7.1 Production Default — L2-Tiled Linear Softmax + Z-Loss
Projects $\psi_{\text{raw}} \in \mathbb{R}^{B T \times D_s}$ against tied $E \in \mathbb{R}^{V \times D_s}$ with auxiliary stabilization:
$$\mathcal{L}_{\text{head}} = \operatorname{CE}(\psi_{\text{raw}} E^T,\, y) + 10^{-4} \big(\log Z\big)^2$$
Zero sharpness floor, zero `10k`-step crossover weakness, and full BF16 stability.

### 7.2 Gate-1 Challenger — Hardened Gibbs-Born Projective POVM
Plain Born POVM ($|\langle e_k | \psi \rangle|^2 / \sum_j |\langle e_j | \psi \rangle|^2$) suffers a mathematical **`V/D_c` Sharpness Wall** ($P_{\max} \approx \frac{1}{1 + (V-1)/D_c} \approx 0.52\%$ at `77M`, forcing embedding norm blowup against WD and losing past 10k steps) plus a $\nabla_\psi \log |\langle e_k|\psi\rangle|^2 \to \infty$ singularity at zero overlap. Our hardened challenger resolves all three hazards:

1. **Gibbs-Born Projective Logits (Scale & $U(1)$-Phase Invariant):**
   $$\ell_k = \beta \left|\langle \hat{e}_k \mid \hat{\psi} \rangle_{\mathbb{C}}\right|^2, \qquad P(w_k \mid \psi) = \frac{e^{\ell_k}}{Z}, \qquad Z = \sum_{j=1}^{V} e^{\ell_j}$$
   $$\mathcal{L}_{\text{GB}} = \operatorname{CE}(\ell,\, y) + 10^{-4} \big(\log Z\big)^2$$
   Complex Hermitian overlap squared $|\langle \hat{e}_k | \hat{\psi} \rangle_{\mathbb{C}}|^2 = (\hat{e}_{k,\text{re}}^T \hat{\psi}_{\text{re}} + \hat{e}_{k,\text{im}}^T \hat{\psi}_{\text{im}})^2 + (\hat{e}_{k,\text{re}}^T \hat{\psi}_{\text{im}} - \hat{e}_{k,\text{im}}^T \hat{\psi}_{\text{re}})^2 \in [0, 1]$ vanishes smoothly with zero denominator singularity.
2. **Dead-Zone-Free $\beta$ Warmup (`Archon Addition 7`):**
   Initializing learnable $\beta = 16.0$ at uniform initialization yields $\partial \mathcal{L}/\partial \beta \approx 0$ ("$\beta$ dead zone"). Fix: initialize $\beta = 4.0$ with a **2k-step linear schedule warmup $4.0 \to 16.0$** (`wd = 0.0` on learnable $\beta$ thereafter), plus matching $10^{-4}(\log Z)^2$ `z-loss`.
3. **Tied Embedding Radial WD Collapse Fix (`Aura Catch 1`):**
   Because $\hat{e}_k = e_k / (\|e_k\|_2 + \epsilon)$ has identically **zero radial head gradient** ($\nabla_{e_k} \ell_j \perp e_k$), applying global `wd = 0.15` to tied $E$ collapses row norms across 30k steps by $e^{-0.15 \cdot 8\times 10^{-4} \cdot 30000} \approx 0.027\times$ ($37\times$ decay!), starving input lookup $C_0 = E[x]$!  
   **Fix:** When `--head gibbs_born` is active, place tied $E$ in the **`wd = 0.0` (or `1e-4`)** optimizer group (or apply unit RMS normalization on input lookup $C_0 = \sqrt{D_s}\operatorname{RMSNorm}(E[x])$ alongside `wd_E = 0.0`).

---

## 8. Optional Stage-2 Tangent-Space Hyperbolic Throat Adapter

To preserve pure BF16 Blackwell speed during Gate-1 and Gate-2 pretraining (`>26k tok/s` range rather than Bismuth's `~3,180 tok/s` serialized loops), hyperbolic routing is **excluded from pretraining** and attached purely at throat exit (`L09` for `L=16`; `L14` for `L=24`) during Stage-2 SFT / tool-calling / structured JSON fine-tuning:
- Minimal `K = 8` slot router operating in tangent space $T_0 \mathbb{B}^d$ of the Poincaré ball, leveraging `Lattice-CDM`'s AST/tool-schema structural precision without destabilizing continuous backbone pretraining (`< 1e-4` curvature drift in `Bismuth-104M`).

---

## 9. Topology Laws, $M_{\text{eff}} = 0$ Target, and Hyperparameter Calibration

Grounded in `AEON`, `VANTA`, and `Wave-176/177`:
- **Explicit Topological Objective:** Maintain **$M_{\text{eff}} = 0$ (Full Superfluid)** throughout training (percolation participation ratio $\text{PR}_{\text{rel}} > 0.15$ across all layers, zero frozen solitons). `T_l^act` conduction + the **strict 2-group optimizer** (`wd = 0.0` for all 1D/scalar dynamical parameters: $\theta_l, \alpha_{l,F/G}, \log\gamma_{\text{base}}, z_{\text{bridge}}, z_{\text{sink},h}, \beta, W_h, b_h$, RMSNorm scales) prevents optimizer decay from cementing solitons.
- **Wave-177 Structural Weak-Point Diagnostic (`gap_layer`):**
  For deep runs ($L \ge 16$), topological separation / annealing nucleates preferentially at:
  $$\text{gap\_layer} = L - n_{\text{terminal}} - 2 \qquad (n_{\text{terminal}} \approx 4)$$
  - `L = 16`: `gap_layer = L10` (immediately post-throat `[6, 10)`).
  - `L = 24`: `gap_layer = L18` (4 layers post-throat `[9, 14)`).
  **Mandatory Gate Policy:** Monitor $\text{PR}_{\text{rel}}(\text{gap\_layer})$ after 5k warmup steps and every epoch. If $\text{PR}_{\text{rel}} < 0.15$, `lr` exceeds $lr_{\text{crit}}(L)$. Wait on extra mechanisms: per Aura's red-team review (`v2.1`), `shadow_throat` at `gap_layer` is kept **disabled in baseline** (`--shadow-throat-gap` toggle only) so `L=16` throat symmetry remains unperturbed unless Gate-2 `L=24` proves it necessary.
- **Wave-176 Input Anchor Protection:** $\{L00, L01\}$ remain thermodynamically protected superfluid anchors whenever depth-scaled output init $\sigma = 0.02/\sqrt{2L}$ and $lr \le lr_{\text{crit}}(L)$ are respected.
- **Depth-Temperature Learning-Rate Calibration:**
  - `77M (L=16)`: Effective batch `32` (`B=8 × GA=4`), `lr = 8e-4`, `wd = 0.15` (2D weights only), stateless Philox dropout `0.15` (`WT103` only).
  - `361M (L=24)`: Because `AEON wt103_84M_L20` snapped at `lr = 1.25e-3` ($lr_{\text{crit}} \approx 7.125\times 10^{-4}$ at $L=20$, `~3.5e-4` at $L=24$ without cooling), cap `361M` at **`lr = 4e-4 – 6e-4`**, `warmup = 1,500`, `eff_batch = 64` (`B=4 × GA=16`, `131,072 tok/step`), `wd = 0.15` (2D only), `dropout = 0.0` (`FineWeb-Edu`).

---

## 10. Compiler Architecture, L2 Residency, and Corrected 16 GB VRAM Accounting

### 10.1 Clean Compilation Boundaries (Zero Graph Breaks, True $O(1)$ Memory)
Never wrap `ReversibleStackFunction` inside a single outer `torch.compile(fullgraph=True)` call (AOTAutograd hoists or breaks on reversible state disposal):
1. Register **`duoneural::complex_ul_scan`** and **`duoneural::tiled_loss`** (Linear & Gibbs-Born) as PyTorch leaf ops via `torch.library.custom_op` + `register_fake` + `register_autograd`.
2. Compile the four inner stateless functional kernels (**`scan_F`**, **`attn_F`**, **`swiglu_G`**, **`throat_G`**) independently with `torch.compile(fullgraph=True, dynamic=False)`.
3. Execute the thin `L`-step loop inside eager `ReversibleStackFunction` (`~100 µs` Python CPU loop hidden completely under asynchronous GPU compute).
4. Store decayed learning rate in a **0-D GPU tensor**, eliminate all `.item()` / `.tolist()` calls in forward/backward, and use string keys in all `ModuleDict`s.
5. For variable-length / early-exit inference only, do **not** use `mode="reduce-overhead"`; mark dynamic exit gates `@no_graph` while replaying static sub-blocks.

### 10.2 Exact Parameter Counts & Corrected Peak VRAM Estimates (`T = 2048, V = 49,152, C = 128`)

| Specification Metric | `AEON-PULSE-77M` (Gate-1 Ablation) | `AEON-PULSE-361M` (Gate-2 Production) |
| :--- | :--- | :--- |
| **Streams $D_s$ / Readout $2D_s$ / $d_{\text{ff}}$** | `512` / `1,024` / `1,408` (`H=8, d_h=64`) | `1,024` / `2,048` / `2,816` (`H=16, d_h=64`) |
| **Layers $L$ / Throat / $Z_3$ Taps** | `L=16` (`12` scan, `4` SWA) / `L06–09` / `{4,7,10,15}` | `L=24` (`18` scan, `6` SWA) / `L09–14` / `{7,11,15,23}` |
| **Exact Core Params (+ norms/scalars)** | **`~77.11M`** (`51.38M` + `25.69M` + `0.04M`) | **`~360.83M`** (`308.28M` + `52.43M` + `0.12M`) |
| **Master & Optimizer (`2-group WD`)** | FP32 Master + BF16 AMP + FP32 AdamW (`16 B/p`) | FP32 Master + BF16 AMP + AdamW8bit (`10 B/p`) |
| **Exact Static VRAM (Weights+Grads+Opt)** | `1,176.6 MiB` (`1.15 GiB`) | `3,441.2 MiB` (`3.36 GiB`) |
| **Dynamic VRAM @ `T=2048` (`v2.1` Corrected)** | `B=8`: `48` ($Z_3$ fwd) + `96` ($Z_3$ bwd) + `128` (FP32 carriers) + **`~528`** (`K=3` `SwiGLU` `d_ff=1408` local layer) + `24` (L2 loss) + `~650` (workspace) = **`~1,474 MiB`** | `B=4`: `48` + `96` + `128` + **`~528`** (`K=3` `SwiGLU` `d_ff=2816` local layer) + `24` + `~750` (workspace) = **`~1,574 MiB`** |
| **Corrected Est. Peak VRAM (`RTX 5070 Ti 15.47 GiB`)** | **`~2.65–2.95 GiB`** (`>12.5 GiB` free) | **`~5.02–5.45 GiB`** (`>10.0 GiB` free) |

*(Note: `v2.0` underestimated `K_max=3` unrolled `SwiGLU` throat local-layer intermediates at `~240 MiB`; exact `BF16` tensor accounting for `(B=8, T=2048, d_ff=1408)` at 4 intermediates per `k` yields `3 × 4 × 44 MiB = 528 MiB`, still comfortably within `< 5.5 GiB` on 16 GB silicon! Exact numbers must be confirmed via `torch.cuda.max_memory_allocated()` in Gate 0.)*

---

## 11. Forensic Red-Team Ledger (`v1.0 → v2.1`, 13 Resolved Failure Modes)

| # | Severity | Origin | Failure Mechanism Caught | Hardened `v2.1` Resolution |
|---|---|---|---|---|
| 1 | **FATAL** | `v2.0` | Non-deterministic dropout inside `F_l/G_l` corrupts reversible inversion ($O(L)$ chaos); `fork_rng` breaks `torch.compile`. | `drop=0.0` on FineWeb-Edu; **stateless Philox dropout** keyed by `(step, layer, subblock, k)` capped at `0.15` on `WT103`. |
| 2 | **FATAL** | `v2.0` | Raw $\operatorname{Var}(C, P)$ `T_l` lets dead layers ($F_l=G_l=0$) hide behind orthogonal $R(\theta_l)$, plus missing `1/GA`. | Active innovation $T_l^{\text{act}} = \frac{1}{2BTD_s}(\|\Delta C_l\|_F^2 + \|\Delta P_l\|_F^2)$ scaled by `1/GA`. |
| 3 | **FATAL** | `v2.0` | Plain Born POVM hits $V/D_c$ sharpness wall ($P_{\max} \approx 0.52\%$) + zero-overlap $\nabla \to \infty$ singularity. | **L2-Tiled Linear + `z-loss`** default; **Gibbs-Born POVM** challenger ($\exp(\beta|\langle\hat{e}_k|\hat{\psi}\rangle|^2)$). |
| 4 | **FATAL** | **`v2.1` (Aura)** | Normalized `ê_k` in Gibbs-Born has zero radial head gradient ($\perp e_k$); `wd=0.15` shrinks $E$ by `37×` over 30k steps! | Exclude $E$ from heavy WD (`wd_E = 0.0`) or apply input-side `RMSNorm(E[x])` when `--head gibbs_born` is active. |
| 5 | **CRITICAL** | `v2.0` | Raw `1 - exp(-2γ)` cancels; $\tau=1024$ slow poles amplify DC by $45.3\times$; unbounded $\theta_t$ aliases. | Bounded `log_gamma + tanh`, `-expm1(-2γ)`, `θ = π tanh`, post-scan **complex-modulus RMSNorm**. |
| 6 | **CRITICAL** | **`v2.1` (Aura)** | `autocast(bf16)` silently downcasts `tanh/exp` pole dynamics or multi-level Blelloch backward scan gradients. | Explicit `torch.amp.autocast('cuda', enabled=False)` + strict `FP32` Blelloch forward & backward tree accumulators. |
| 7 | **CRITICAL** | `v2.0` | ACT inside `F_l` corrupts causal KV/recurrent scan states and causes uniform constant-halting collapse. | **Throat confined to `G_l` only**; universal $\tilde{r}_k$; **Mutual-Information ponder loss** ($H_{\text{cond}} - H_{\text{marg}}$). |
| 8 | **CRITICAL** | `v2.0` | Per-layer `autograd.Function` leaks `O(L)` VRAM; detached $Z_3$ drops early grads; full-stack `torch.compile` fails. | Unified **`ReversibleStackFunction`** returning `(C_L, P_L, Z_3 taps, T_l^act)`; compile leaf `F_l/G_l` graphs only; add `dC_tap` BEFORE `G_l` backward. |
| 9 | **HIGH** | `v2.0` / **`v2.1`** | `SDPA` custom mask allocates $O(T^2)$ memory; pos-0 hijacks packed streams; `score_mod` cannot inject virtual zero-value sink key. **[Hardware Confirmed `2026-12-02`: `AEON v4.6` dense `seq=2048, W=2048` `SDPA` stalled `12m+` in TorchInductor split-reduction compile!]** | **`FlexAttention`** cached `BlockMask` ($O(T\cdot W)$) + QK-RMSNorm + `return_lse=True` exact rescaling `out * σ(lse - z_sink_h)`. |
| 10 | **HIGH** | `v2.0` | Unnormalized $Z_3$ sum lets larger terminal $C_L$ drown out crystal taps. | Dedicated per-anchor `RMSNorm_a(C_a)` prior to simplex fusion. |
| 11 | **HIGH** | `v2.0` | Global `wd` collapses $\theta_l \to 0$ (`+1.27 PPL`) and jams hard-clamped $\gamma_l$. | Strict **2-group optimizer** (`wd=0.0` on all 1D/scalar dynamics) + smooth $\gamma = 0.20 + \operatorname{softplus}(\alpha)$. |
| 12 | **HIGH** | **Archon + `v2.1`** | Gibbs-Born learnable $\beta=16$ suffers init gradient dead-zone; missing `gradcheck` parity if $T_l^{\text{act}}$ omits $\partial\gamma$; missing `gap_layer` monitoring. | Warmup `β: 4 -> 16` over 2k steps + Gibbs `z-loss`; inject `T_l^act` adjoint before `γ·F` split; mandatory `gap_layer` $\text{PR}_{\text{rel}}$ probe. |
| 13 | **MEDIUM** | `v2.0` | 6 B/param pure BF16 `AdamW8bit` stalls small `lr=6e-4` updates in BF16 ULP noise. | Explicit **FP32 Master + BF16 AMP + AdamW8bit** (`10 B/param`). |

---

## 12. Gated Validation Protocol (`Gate 0 → Gate 2`)

### Gate 0 — Mandatory Pre-Run Numerical & Compiler Proofs (Before Spend on 16 GB Compute)
1. **FP64/FP32 `gradcheck` Parity:** Verify `ReversibleStackFunction` (including arbitrary non-equidistant $Z_3$ anchor taps AND $T_l^{\text{act}}$ thermal adjoints across `GA=1` vs `GA=4`) matches a naive explicit stack within `< 1e-4` relative error in FP32.
2. **Deterministic Reversibility & Philox Parity:** Assert layer-by-layer carrier inversion drift `< 1e-6` (target `< 2e-7`) with `drop = 0.15` active.
3. **Zero-Pole & Singularity Stress Test:** Force $\Delta\gamma_t = -50.0$, $\tilde{\theta}_t = +100.0$, and $10\times$ input spikes on non-divisible lengths (`T = 130, 513, 2048`) -> assert zero NaN/Inf in forward & backward.
4. **Strict $O(1)$ Memory Scaling Proof:** Measure `torch.cuda.max_memory_allocated()` across $L \in \{8, 16, 24\}$ (`D_s=512, B=4, T=2048`); net dynamic memory MUST remain flat within `±30 MiB`.
5. **Compiler & `FlexAttention return_lse` Verification:** Confirm `torch._dynamo.explain()` shows `0` graph breaks inside inner sub-blocks + confirm `flex_attention(..., return_lse=True)` backward fidelity and `O(T·W)` runtime.
6. **Causality Perturbation Check:** Finite-difference future-token isolation across `W = 256` and OU scan boundaries (`diff < 1e-6`).

### Gate 1 — First Live Run on RTX 5070 Ti: `AEON-PULSE-77M` (`0`-Leakage WikiText-103, `10k–30k` Steps)
- **Setup:** `0`-leakage `WT103` (`106.15M` tokens, purged of `12/16`-gram overlaps against `wt2_val.pt`), `eff_batch = 32` (`B=8 × GA=4`), `lr = 8e-4`, non-overlapping validation, probe per epoch for $M_{\text{eff}}$ and `gap_layer` (`L10`) $\text{PR}_{\text{rel}}$.
- **2×2 Core Experiment (`Head × Mixer`):**
  1. `L2-Tiled Linear + z-loss` vs **`Gibbs-Born POVM` (`β: 4→16`, `wd_E=0`)** past `10k` steps (directly resolving PRISM `v0.9`'s 10k crossover).
  2. Pure `3:1` OU scan vs sparse DeltaNet ablation toggle (only if needed).
- **Promotion Criteria:** Beat `AEON wt103_72M_e3` baseline (`39.38 PPL` / `39.40` probe) at parity tokens, hold $M_{\text{eff}} = 0$ (`<= 2` max), maintain non-saturated $T=256 \to 512$ extrapolation (`W=512` follow-up for `8×` `T=2048` verification), and achieve strictly positive ponder correlations (`corr(k, surprise/ce) > 0`).

### Gate 2 — Scale & Stage-2 Adaptation: `AEON-PULSE-361M` (`FineWeb-Edu`, `T = 2048, W = 1024`)
- Train `Gate-1` winner at `361M` (`L=24, eff_batch=64, AdamW8bit 10 B/p, lr=5e-4, warmup=1500, drop=0.0`) with full **2D Horizon Law** (`W >= 1024`) -> run `5k`-step hard CoT & tool-calling/JSON Stage-2 SFT with optional `T_0 B^d` throat adapter; confirm $M_{\text{eff}} = 0$ freeze immunity at `gap_layer = L18` and structured-output improvement.

---

## 13. Appendix A: VANTA Topology Laws & Integration Guidance

*Author: Archon (DuoNeural Lab Director, Dec 02 2026) — merged & fact-checked with Aura (`v2.1`)*

This appendix documents the empirical laws discovered from `VANTA` / `RMSN` and `AEON` experiments that directly constrain and validate `AEON-PULSE` architecture choices. Every law cited below is backed by confirmed run telemetry; Wave numbers correspond to DuoNeural's internal discovery log.

---

### A.1 Crystal Structural Weak Point (Wave-177 ✅ Confirmed & Refined)

**Law:** For any architecture with depth $L$ and $n_{\text{terminal}} \ge 4$ terminal soliton layers, structural nucleation for crystal formation (or annealing melt) occurs at:
$$\text{gap\_layer} = L - n_{\text{terminal}} - 2 \qquad (n_{\text{terminal}} \approx 4 \text{ for } L \ge 20)$$

| Architecture | $L$ | Predicted `gap_layer` | Observed Nucleation | Confirmed |
| :--- | :--- | :--- | :--- | :--- |
| `VANTA` (thermal separation) | `24` | `24 - 4 - 2 = L18` | `L18` (thermal separation site) | ✅ |
| `AEON` (crystal annealing) | `20` | `20 - 4 - 2 = L14` | `L14` (melt nucleation, `e2`) | ✅ |
| `AEON` (`L = 24`, predicted) | `24` | `24 - 4 - 2 = L18` | Predicted `L18` (untested) | PREDICT |

- **Placement in `AEON-PULSE`:** `77M (L=16)` $\Rightarrow$ `L10` (adjacent to `[L06, L10)` throat edge); `361M (L=24)` $\Rightarrow$ `L18` (4 layers post-`[L09, L14)` throat).
- **Operational Guidance:** Log `PR_rel(gap_layer)` after step `5,000` and at every epoch checkpoint. `PR_rel(gap_layer) < 0.15` in the first `20%` of training indicates temperature miscalibration (`lr` too hot $\Rightarrow$ lower `lr`). On `361M (L=24)`, the `T_l^act` active-innovation thermostat protects `L18`.
- **Shadow Throat Decision:** Kept strictly as `--shadow-throat-gap` (ablation-only for Gate 2 if `L18` locks prematurely), preserving centered symmetric `[6, 10)` Goldilocks throat geometry in `L=16`.

### A.2 Input Anchor Survival (Wave-176 ✅ Confirmed)

**Law:** The initial two layers `{L00, L01}` act as thermodynamically protected superfluid input anchors regardless of training temperature; positive-Lyapunov crystallization initiates at `L02+` in `VANTA` (`L=20, lr=5e-4`: `PR(L0)=0.428, PR(L1)=0.275`; `L=24, lr=4e-4`: `PR(L0)=0.463, PR(L1)=0.241`), while in `AEON-PULSE` depth-scaled output init $\sigma = 0.02/\sqrt{2L}$ plus $\theta_0 = \pi/4$ reversible coupling protect `L00`–`L01` from backward snap.

### A.3 Lyapunov Diagnostic Spec (Operational Eval-Time Standard)

Compute layerwise finite-difference / JVP Lyapunov proxy at eval checkpoints (zero training overhead), wrapping dual carriers `x = (C_l, P_l)` cleanly:

```python
@torch.no_grad()
def lyap_diagnostic(model, c0, p0, n_vecs=1):
    model.eval()
    c, p = c0, p0
    vc = F.normalize(torch.randn_like(c), dim=-1)
    vp = F.normalize(torch.randn_like(p), dim=-1)
    lyap_per_layer = []
    for l, layer in enumerate(model.layers):
        def step_fn(ci, pi):
            return layer.forward_pair(ci, pi)
        (c_next, p_next), (jvc, jvp) = torch.autograd.functional.jvp(step_fn, (c, p), (vc, vp))
        in_norm = torch.sqrt(vc.pow(2).sum(-1) + vp.pow(2).sum(-1)).clamp_min(1e-8)
        out_norm = torch.sqrt(jvc.pow(2).sum(-1) + jvp.pow(2).sum(-1)).clamp_min(1e-8)
        lyap_per_layer.append(torch.log(out_norm / in_norm).mean().item())
        vc, vp = jvc / out_norm.unsqueeze(-1), jvp / out_norm.unsqueeze(-1)
        c, p = c_next, p_next
    return lyap_per_layer
```

| Law / Regime | Signal | Required Action |
| :--- | :--- | :--- |
| **Terminal Stability** | `lyap_min` at `L_last` at best val ckpt | Confirm healthy gradient topology ✓ |
| **Positive Lyapunov Catastrophe** | `lyap_max > 0.0` at any layer (especially `L00`) | **STOP**; `lr` exceeds $lr_{\text{crit}}(L)$ (`+25 PPL` L20 penalty) |
| **Early Crystal Lock** | Best val ckpt plateaus at `< 25%` steps | Temperature too hot; restart at lower `lr` |
| **Crystal Structural Weak Point** | `PR_rel(gap_layer) < 0.15` post-warmup | Reduce `lr` (`gap_layer` nucleating soliton) |
| **Input Anchor Survival** | `PR_rel(L00, L01) > 0.15` | Expected invariant (flag if violated) |

### A.4 Depth-Temperature Law (Cross-Architecture Confirmed)

Deeper networks require proportionally lower peak learning rates (`~ -1e-4` per `+4` layers in `VANTA`, `~ -0.3e-3` in `AEON`):

| Architecture | Depth $L$ | Calibrated `lr*` | Critical Snap Boundary `lr_crit` |
| :--- | :--- | :--- | :--- |
| `VANTA` | `16` | `5.0e-4` | `~7.0e-4` |
| `VANTA` | `20` | `4.0e-4` | `~4.5e-4` |
| `VANTA` | `24` | `3.0e-4 – 3.5e-4` | `~3.5e-4` |
| `AEON` | `16` | `1.25e-3` (`WT103`) | `~1.5e-3` |
| `AEON` | `20` | `7.5e-4` (post-warmup cooled run survived) | `~7.125e-4` during warmup (`wt103_84M_L20_mid` crossed `+0.018` at `step=750`, `0.75 * 9.5e-4`) |

- **Gate Calibration:** `77M (L=16)` keeps `lr = 8.0e-4`. For `361M (L=24)`, start **Gate 2 at `lr = 5.0e-4`** (`warmup = 1,500`, optional parallel seed at `6.0e-4`), dropping by `0.5e-4` immediately if `L00` Lyapunov approaches zero during warmup.

### A.5 Horizon Scaling Law 2D (Wave-178 ✅ Verified Trajectory)

Both `T_train` (context horizon learned) and `W` (attention capacity window) scale perplexity, requiring **`W >= T_train`** to prevent attention window saturation:

| Config | `T_train` | `W` | Native Val PPL | `T = 2048` (`last-64`) | Extrapolation / Paired Finding |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `AEON v3.5/v4.0/v4.1` (`N=3`) | `512` | `512` | `101.92 ± 1.84` | `95.20 ± 2.31` | Saturated past `W=512` |
| `AEON v4.2` (`seed=42`) | `1024` | `512` | `96.84` (`@T=1024`) | `97.84` | **Saturates** past `W=512` (paired baseline) |
| `AEON v4.3` (`seed=43`) | `1024` | `1024` | `94.69` (`@T=1024`) | `91.55` | **MONOTONIC (`-6.18% @ 8×`!)** |
| `AEON v4.4` (`seed=42`) | `1024` | `1024` | `94.74` (`@T=1024`) | **`90.84`** | **Paired `-2.10` native & `-7.00` `@2048`** vs `v4.2` (`M_eff=0`) |
| `AEON v4.5` (`seed=44`) | `1024` | `1024` | `94.87` (`@T=1024`) | `90.25` (`90.13` `@1024`) | **Completes `N=3` (`seed=42,43,44`) lock** |
| **`N=3` Mean (`W=1024`)** | `1024` | `1024` | **`94.77 ± 0.09`** | **`90.88 ± 0.65`** | **`< 0.1` PPL spread; `-7.15` native vs `W=512` (`N=3`)** |

- **Interpretation Note:** `AEON-PULSE-77M` (`T_train=512, W=256`) will saturate beyond `T=256–512` by design (valid for fast architecture A/B comparison, **not** an exhaustion of `AEON-PULSE` context scaling); `361M` (`W=1024–2048, T_train=2048`) unlocks full monotonic scaling.

### A.6 $M_{\text{eff}} = 0$ Superfluid Target & Crystal Annealing Law

Optimal-temperature runs naturally preserve $M_{\text{eff}} = 0$, while hot/crystal-locked runs recover along an outward melt cascade from `gap_layer` (`~0.07–0.09 PR_rel / epoch` on adjacent layers), verified live on `AEON wt103_84M_L20`:
- `e1 (10k, lr=7.5e-4)`: All-crystal `M_eff = 1` (`[0..19]`), `48.90` eval / `48.94` probe.
- `e2 (20k, lr=6.5e-4)`: Internal melt nucleated at **`L14 = gap_layer`** (`0.224 → 0.377`), splitting into `M_eff = 2` (`43.09`).
- `e3 (30k, lr=6.0e-4)`: Outward spread into **`L12 = 0.319`** & `L15 = 0.298` (`41.12`).
- `e4 (40k, lr=6.0e-4)`: **`L12 = 0.3822` crossed `0.35` threshold** alongside `L14 = 0.5281` $\Rightarrow$ `M_eff = 3` (`[0..11] + [13] + [15..19]`, `L15 = 0.3205`), **`40.11` eval / `40.14` probe**, **`32.86 @ T=2048` (`-0.26%`)**!

### A.7 Metric Hygiene: `CFRAC` vs. SVD `PR_rel`

Do **not** conflate VANTA/AEON `train.log` `CFRAC` (fraction of contractive directions along random JVP perturbations, $> 0.15$ whenever a layer contributes non-trivially) with spectral percolation `PR_rel` (SVD effective rank normalized by $D_s$ computed by `aeon_probe.py` / `probe_percolation_sheaf.py`, where `< 0.15` = rigid soliton and `>= 0.35` = fully melted). Always use `probe_percolation` / `aeon_probe.py` for canonical `M_eff` reporting!
