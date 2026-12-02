# AEON-PULSE Implementation & Verification Checklist (`v2.1 Hardened`)

> **Repo Rule:** Living document — keep every checkbox, failure log, and empirical adjustment synchronized as kernels, tests, and Gate runs execute.  
> **Hardware Target:** Single 16 GB GPU (`NVIDIA RTX 5070 Ti`, Blackwell `sm_120`, `48 MB` L2, `15,838.8 MiB` usable VRAM).

---

## Phase 0 — Repository, Environment & Hardware Verification
- [x] **0.1 Design Specification Locked:** `README.md` and `design_doc.md` (`v2.1`) drafted jointly by Jesse, Aura, and Archon.
- [x] **0.2 Archon Review & Appendix A Merge:** Integrated Archon's VANTA / Wave-176 / Wave-177 topology diagnostic appendix (`lyap_approx_l`, `gap_layer` spec, Depth-Temperature `lr_crit` calibration, Horizon 2D correction, and `CFRAC` vs `PR_rel` hygiene) into Section 13 of `design_doc.md`.
- [ ] **0.3 Create GitHub Repo `DuoNeural/AEON-PULSE`:** Push `README.md`, `design_doc.md`, `checklist.md`, and empty `src/` + `tests/` scaffold.
- [ ] **0.4 Local Target Hardware Check (`RTX 5070 Ti` on arrival):**
  - Record exact `torch.__version__`, `triton.__version__`, `cuda` toolkit, GPU name, usable VRAM (`MiB`), and exact L2 cache size (`nvidia-smi` / `cudaGetDeviceProperties`).
  - Confirm `flex_attention(..., return_lse=True)` works natively in `bf16` + `fp32` on installed PyTorch build without fallback.
  - Confirm `bitsandbytes` / `torchao` / `optimi` availability for `AdamW8bit` + FP32 master weights (`10 B/param` path for `361M`).
- [ ] **0.5 Clean Dataset & Tokenizer Verification (`0`-Leakage Standard):**
  - Verify `cosmo2` tokenizer (`V = 49,152`) and zero-overlap `WT103` binary shard directory (`106,145,050` tokens, purged of `12/16`-grams vs `wt2_val.pt`).
  - Verify `FineWeb-Edu` streaming / tokenized shard loader for Gate-2 (`T = 2048`).

### `[Phase 0 — Open Decisions / Learnings / Modifications]`
- *Decision pending:* Decide `C = 128` (`24.00 MiB` working buffer, `50%` of `48 MB` L2 on RTX 5070 Ti) vs runtime auto-downshift to `C = 64` (`12.00 MiB`) if tested on smaller L2 cards (`RTX 4080S / 5060`).
- *(Space reserved for live hardware/environment findings...)*

---

## Phase 1 — Core Leaf Kernels & `torch.library.custom_op` Schema
*(Rule: Zero inline Triton calls inside compiled Python graphs without formal `register_fake` + `register_autograd`!)*

### 1.1 Complex Unitary-Lindbladian Blelloch Scan (`duoneural::complex_ul_scan`)
- [ ] **1.1.1 Implement Dynamics Projection & Parameterization (`FP32`, AMP Disabled):**
  - Wrap dynamics math in `with torch.amp.autocast('cuda', enabled=False):`.
  - Horizontally fused BF16 linear `D_s -> 3*D_s`, cast dynamics slices `(u_re, u_im, theta_tilde, delta_gamma)` to `.float()`.
  - `gamma_base` initialized half fast ($\tau \in [1, 32]$) and half slow ($\tau \in [64, 1024]$) in `log_gamma_base` (`wd = 0.0`).
  - Apply singularity-free clamping:
    - `gamma_t = torch.clamp(torch.exp(log_gamma_base + torch.tanh(delta_gamma)), 1e-4, 5.0)`
    - `theta_t = math.pi * torch.tanh(theta_tilde)`
    - `g_t = torch.sqrt(torch.clamp(-torch.expm1(-2.0 * gamma_t), min=1e-8))`
  - **Gotcha Check:** Verify `u_re, u_im` shapes stay `(B, T, H, d_c)` with `T` contiguous (`stride(-2) == H*d_c` or `T` inner depending on Triton tiling layout) for warp coalescing!
- [ ] **1.1.2 Implement Forward & Backward $O(\log T)$ Blelloch Prefix Scan in Triton:**
  - Associative semigroup `(a2, b2) o (a1, b1) = (a2*a1, a2*b1 + b2)`, `a_t = exp(-i*theta_t - gamma_t)`, `b_t = g_t * (u_re + i*u_im)`.
  - Enforce **strict `FP32` accumulation** in both forward AND backward reverse-scan passes across all tree levels (`T` up to `4096`).
  - Handle arbitrary non-power-of-two `T` (`130, 513, 2048`) cleanly (mask out-of-bounds lanes to semigroup identity `(1 + 0j, 0 + 0j)`).
- [ ] **1.1.3 Register `duoneural::complex_ul_scan` Custom Op:**
  - Add `torch.library.custom_op`, `register_fake`, and `register_autograd` (saving minimal `a_re, a_im, h_re, h_im` in FP32 — inside `ReversibleStackFunction` only 1 layer exists at a time!).
- [ ] **1.1.4 Post-Scan Complex-Modulus RMSNorm + Gate:**
  - Normalize per-head `(d_c = 32)` by modulus RMS $\sqrt{\frac{1}{d_c}\sum |h_{t,j}|^2 + \epsilon}$, apply `F.silu(z_gate) * normed_h`, project `W_out` (`init std = 0.02 / sqrt(2L)`).

### 1.2 L2-Tiled Fused Output Heads (`duoneural::tiled_loss`)
- [ ] **1.2.1 Production Default — L2-Tiled Linear Softmax + Z-Loss (`C = 128`):**
  - Chunk `BT` by `C = 128`, cast/project `psi_chunk @ E.T` in BF16 (`24.00 MiB` peak buffer), compute stable online log-sum-exp `Z`, exact CE + `1e-4 * log(Z)^2`, and analytical `d_psi` / accumulated `dE` without storing `(BT, V)` tensors.
- [ ] **1.2.2 Gate-1 Challenger — Hardened Gibbs-Born Projective POVM:**
  - Compute normalized `psi_hat` and normalized `E_hat` (`F.normalize` in `ℂ^{D_c}` per token/vocab row, chunked inside kernel — zero materialized `(V, D_s)` float copies outside `E`).
  - Compute $|\langle \hat{e}_k | \hat{\psi} \rangle_{\mathbb{C}}|^2$ in `C = 128` tiles, scale by learnable `beta` (**init `4.0`, linear warmup `4.0 -> 16.0` over `2,000` steps**, then free learnable with `wd = 0.0`), compute CE + matching `1e-4 * log(Z)^2` z-loss.
  - Analytical Wirtinger gradients back through both `psi_hat` renormalization Jacobian and `E_hat` renormalization Jacobian (`accumulate -> dE`).
  - **Radial WD Trap Fix (`Aura Catch 1`):** Enforce `wd = 0.0` (or `<= 1e-4`) on tied `E` whenever `--head gibbs_born` is active, or enable `--norm-input-embed` (`C_0 = sqrt(D_s) * RMSNorm(E[x])`).

### 1.3 Stateless Counter-Based Philox-4x32 Dropout
- [ ] **1.3.1 Implement Deterministic Tensor Dropout Helper:**
  - Given `(step_tensor_or_int, layer_idx, subblock_id, k_iter)` + `(B, T, D)` shape, generate uniform hashes using pure arithmetic Philox-4x32 / Threefry step in Triton or vectorized PyTorch integer arithmetic (zero PyTorch RNG state reads, zero `.item()`, `fullgraph=True` safe!).
  - Confirm identical mask sequence across forward recompute and backward recompute AND exact zero-mask parity when `p = 0.0`.

### `[Phase 1 — Open Decisions / Learnings / Modifications]`
- *Gotcha watch:* Verify whether `torch.library.custom_op` + `FlexAttention` interact cleanly inside `torch.enable_grad()` local recompute blocks inside `ReversibleStackFunction.backward`.
- *(Space reserved for kernel benchmarks & numerical diffs...)*

---

## Phase 2 — Sub-Blocks (`F_l`, `G_l`) & Unified `ReversibleStackFunction`

### 2.1 Attention Sub-Block (`attn_F`, 25% of Layers)
- [ ] **2.1.1 Fused QKV (`D_s -> 3*D_s`, `d_h = 64`) + Pre-RoPE QK-RMSNorm.**
- [ ] **2.1.2 Golden-Ratio KAM-RoPE Module:**
  - Precompute per-head frequencies $\omega_{m,h} = 10000^{-2m/d_h}(1 + 0.05 \cos(2\pi (m + h\phi^{-1})\phi^{-1}))$ for `(H, d_h//2)` cached as FP32 buffer.
- [ ] **2.1.3 Cached `FlexAttention` BlockMask ($W \in \{256, 512, 1024\}$) + `return_lse` Sink:**
  - Causal window mask `(q_idx >= kv_idx) & (q_idx - kv_idx < W)`, cached keyed by `(T, W, device)`.
  - Run `out_real, lse = flex_attention(q, k, v, block_mask=mask, return_lse=True)`.
  - Apply algebraic sink scaling `out = out_real * torch.sigmoid(lse.transpose(1, 2).unsqueeze(-1) - z_sink_h.view(1, 1, H, 1))` (`z_sink_h` init `0.0`, `wd = 0.0`).
  - Terminal `W_out` projection (`std = 0.02 / sqrt(2L)`).

### 2.2 Channel Mixer & Token-Local Throat (`swiglu_G`, `throat_G`)
- [ ] **2.2.1 Standard `SwiGLU` Outside Throat:**
  - Horizontally fused `[D_s -> 2 * d_ff]` (`d_ff = 2.75 * D_s`, `1408` @ `77M`, `2816` @ `361M`), `silu(gate) * up`, stateless Philox dropout (`p` in `0.0`–`0.15`), `W_down` (`std = 0.02 / sqrt(2L)`).
- [ ] **2.2.2 Centered 25% Statically Unrolled Holographic Throat (`L06–L09` @ `L=16`, `L09–L14` @ `L=24`):**
  - Statically unroll `k = 1, 2, 3` (`K_max = 3`) over inner pre-norm state `x^{(k)} = RMSNorm_inner(x^{(k-1)} + y^{(k)})` (`W_down` depth-scaled!).
  - Universal detached contraction features `s_k = [r_tilde_k, ||x^{(k-1)}||_2 / sqrt(D_s)]`.
  - Branchless `torch.where` stick-breaking (`rho_min = 0.05`) + zero `.item()`/`.tolist()` calls -> accumulate `y_accum`, weighted expected ponder steps `K_bar`, and conditional/marginal exit distributions `p_halt(b, t, k)`.
  - Emit throat telemetry scalars (detached mean `K`, `k_std`, `MI_loss`, `hinge_loss`) cleanly without Python sync.
- [ ] **2.2.3 Mutual-Information + Dead-Zone Ponder Loss:**
  - Hinge penalty outside `[1.35, 1.85]`, warmed up linearly over `[ponder_warmup_start, ponder_warmup_end]`.
  - MI term `lambda_mi * (H_cond - H_marg)` using clamped `log(p + 1e-8)`.
- [ ] **2.2.4 Optional Inference Early-Exit Flag + Optional `--shadow-throat-gap` (Off by Default):**
  - Mark inference early-exit path cleanly without breaking training graph; keep `--shadow-throat-gap` strictly disabled in default `v2.1` config.

### 2.3 Unified `ReversibleStackFunction` & Thermal Conduction ($T_l^{\text{act}}$)
- [ ] **2.3.1 Inner Compilation Helpers:**
  - Wrap stateless functional `scan_F`, `attn_F`, `swiglu_G`, `throat_G` via `torch.compile(fullgraph=True, dynamic=False)` (with bypass toggle for Gate-0 `gradcheck` / eager debugging!).
- [ ] **2.3.2 Smooth AdS $c_7$ Floor Parameterization:**
  - Store `alpha_F`, `alpha_G` (`wd = 0.0`), compute `gamma = 0.20 + F.softplus(alpha)` (`gamma` init along AdS $c_7$ `[0.25, 0.50]` profile).
- [ ] **2.3.3 Unified Forward (`O(1)` Activation Memory):**
  - Step `l = 0 .. L-1` under `torch.no_grad()` (except saving final `(C_L, P_L)` + outer-graph-tracked `C_taps[0..2]` + scalars `T_l_act`).
  - Inside layer `l`: FP32 `R(theta_l)`, recomputed `y_F = F_l(...)`, `C_{l+1} = C_tilde + gamma_F * y_F`, `y_G = G_l(...)`, `P_{l+1} = P_tilde + gamma_G * y_G`, record `T_l_act = mean((gamma_F*y_F)^2 + (gamma_G*y_G)^2)` across `(C, P)`.
  - Snapshot `C_{l+1}` if `l in {a_1, a_2, a_3}` (`{4, 7, 10}` @ `L=16`, `{7, 11, 15}` @ `L=24`).
- [ ] **2.3.4 Exact Thermal Loss & Unified Backward (`l = L-1 .. 0`):**
  - Outer graph computes `L_thermo` as a differentiable function of `act_temps_tensor` (`0th-Law` Fourier conduction + cosine-annealed `3rd-Law` variance floor), scaling cleanly with PyTorch autograd + `1/GA` loss division!
  - Inside `ReversibleStackFunction.backward`: receive `(dC_L, dP_L, dC_tap1, dC_tap2, dC_tap3, d_act_temps)` and reverse step `l = L-1 .. 0`:
    1. **FIRST:** `if l in anchor_map: gC = gC + dC_taps[anchor_map[l]]`!
    2. Compute local forward of `G_l` with `enable_grad()`, invert `P_tilde = P - gamma_G * y_G` (FP32), form synthetic gradient `g_deltaP = gP + (d_act_temps[l] / (B * T * D_s)) * (gamma_G * y_G)` (`Aura Catch 2`: matches `∂L/∂(γ_G y_G)` -> exact `∂γ` and `∂G`!), backprop locally to get `(d_C_from_G, d_alpha_G, dparams_G)`, add `d_C_from_G` into `gC`, discard `G_l` graph!
    3. Compute local forward of `F_l` with `enable_grad()`, invert `C_tilde = C - gamma_F * y_F` (FP32), form synthetic gradient `g_deltaC = gC + (d_act_temps[l] / (B * T * D_s)) * (gamma_F * y_F)`, backprop locally to get `(d_P_tilde_from_F, d_alpha_F, dparams_F)`, add `d_P_tilde_from_F` into `gP`, discard `F_l` graph!
    4. Invert `(C, P) = R(-theta_l)(C_tilde, P_tilde)` in FP32, apply exact $R(\theta_l)^T$ Jacobian + `dtheta_l`, update `(gC, gP)`.
- [ ] **2.3.5 Pre-Normalized $Z_3$ Readout Bridge:**
  - Independent `RMSNorm_a` on each anchor `{a_1, a_2, a_3, L-1}`, softmax-weighted sum `C_out`, concat `[RMSNorm_C(C_out); RMSNorm_P(P_L)]`, zero-dropout `W_bridge` (`2*D_s -> D_s`).

### `[Phase 2 — Open Decisions / Learnings / Modifications]`
- *Gotcha watch:* Notice `theta_l` inverse rotation and `dtheta_l` gradient MUST match analytical derivatives of `[cos θ, -sin θ; sin θ, cos θ]` w.r.t. `(C_l, P_l)` before stepping to `l-1`! Verify via Gate-0 `gradcheck`.
- *(Space reserved for topology tweaks & anchor experiments...)*

---

## Phase 3 — Gate-0 Unit Proof Suite (Mandatory Before Any Paid GPU Training)
*(Every single test below MUST exit `0` cleanly on target GPU before launching Gate 1!)*

- [ ] **3.1 `gradcheck` Parity (`tests/test_gradcheck.py`):**
  - Tiny model (`L=6`, attention at `{2, 5}`, throat at `{2, 3}`, uneven $Z_3$ taps `{1, 3, 4}` + `{5}`, thermal conduction active, Philox dropout both `0.0` and `0.15`).
  - Compare `ReversibleStackFunction` parameter/input gradients (weights, `theta_l`, `alpha_F/G`, `z_bridge`, `log_gamma_base`, `z_sink_h`, `beta`, `E`) against naive non-reversible PyTorch autograd reference -> require max rel error `< 1e-4` (FP32) / `< 1e-7` (FP64 eager kernels).
  - Verify `GA = 1 (B=4)` gradients match `GA = 4 (B=1)` accumulated gradients identically (proving `1/GA` thermal & loss parity!).
- [ ] **3.2 Deterministic Reversibility Drift Test (`tests/test_reversibility.py`):**
  - Run `L=24` (`361M` geometry or mini width) forward + inverse pass with `drop=0.0` and `drop=0.15`; verify max `||C_reconstructed - C_0||_inf < 1e-6` (target `< 2e-7`).
- [ ] **3.3 Zero-Pole & Shock Singularity Torture Test (`tests/test_scan_stability.py`):**
  - Inject $\Delta\gamma_t = -50.0$, $\tilde{\theta}_t = +100.0$, `10x` norm spikes, odd lengths `T in {130, 513, 2048}` -> assert zero `NaN`/`Inf` in activations and all gradients + monotonic contraction recovery.
- [ ] **3.4 Exact `O(1)` Depth Memory Scaling Proof (`tests/test_memory_o1.py`):**
  - Measure `torch.cuda.max_memory_allocated()` for `L in {8, 16, 24}` (`D_s=512, B=4, T=2048`). Subtract exact static param+grad buffer sizes -> confirm dynamic VRAM stays flat within `±30 MiB`.
- [ ] **3.5 Compiler Zero-Break & `FlexAttention` Sink Test (`tests/test_compile_flex.py`):**
  - Run `torch._dynamo.explain()` & `TORCH_LOGS="graph_breaks"` across `scan_F`, `attn_F`, `swiglu_G`, `throat_G` at `T=512` and `T=2048` -> assert `0` graph breaks, constant latency across 0-D `lr` updates, and exact match between `return_lse` sink formula and naive dense reference softmax with explicit zero-value sink key.
- [ ] **3.6 Causality Perturbation Isolation (`tests/test_causality.py`):**
  - Perturb token `t = 129` / `t = 300`; confirm logits `t < t_perturb` change by `0.0` (max diff `< 1e-6` in BF16 / `0` in FP32) across both scan and SWA layers and $Z_3$ bridge.

### `[Phase 3 — Open Decisions / Learnings / Modifications]`
- *(Record exact measured Gate-0 tolerances, PyTorch version quirks, and `max_memory_allocated()` telemetry here...)*

---

## Phase 4 — Training Harness, Optimizer Split & Telemetry Diagnostics
- [ ] **4.1 Strict 2-Group Optimizer Builder:**
  - Group `0` (`weight_decay = 0.15`): 2D+ weight matrices (`W_proj`, `W_out`, `W_gate_up`, `W_down`, `W_bridge`), **EXCEPT** tied `E` MUST move to `wd = 0.0` when `--head gibbs_born` is active!
  - Group `1` (`weight_decay = 0.0`): all 1D/scalar/dynamical parameters (`theta_l`, `alpha_F`, `alpha_G`, `log_gamma_base`, `RMSNorm` weights, `z_bridge`, `z_sink_h`, `W_h`, `b_h`, `beta`).
  - Assert `assert all(...)` coverage test confirming zero missed or misclassified parameters!
- [ ] **4.2 0-D GPU LR Tensor + Gibbs-Born `beta` Warmup (`4.0 -> 16.0` over `2k` steps).**
- [ ] **4.3 Eval-Time Physics & Topology Probes (Zero Train Overhead):**
  - Non-overlapping chunked val PPL + native $T_{\text{train}}$ and multi-horizon extrapolation sweep (`256 -> 512 -> 1024 -> 2048` with `last-64` token parity).
  - Eval-only random-vector Lyapunov proxy `lyap_approx_l` across all layers.
  - Hook up `probe_percolation` at step `5,000` (warmup soliton check) and epoch boundaries logging **`M_eff`** and **`PR_rel(gap_layer)`** (`L10` @ `77M`, `L18` @ `361M`).
  - Ponder telemetry: `throat_k_mean`, `k_std`, `corr(k, surprise)`, `corr(k, entropy)`, `corr(k, ce)`, active `T_l^act` profile.

### `[Phase 4 — Open Decisions / Learnings / Modifications]`
- *(Track throughput benchmarks `tok/s` vs PRISM/AEON baselines here...)*

---

## Phase 5 — Gate 1: `AEON-PULSE-77M` on `0`-Leakage `WT103` (`RTX 5070 Ti`)
- [ ] **5.1 Baseline Throughput & Memory Smoke (`200` steps):** Confirm `~2.6–2.9 GiB` peak VRAM, zero `NaN`s, `>20k tok/s` range throughput.
- [ ] **5.2 Core Head A/B (`10k -> 30k` steps, `eff_batch=32`, `lr=8e-4`, `T_train=512, W=256`, `drop=0.15`):**
  - [ ] Run A: `L2-Tiled Linear + z-loss` (`1e-4 log^2 Z`)
  - [ ] Run B: `Gibbs-Born POVM` (`beta: 4->16`, `z-loss`, `wd_E=0`) — settle the `10k` step crossover definitively!
- [ ] **5.3 Optional Mixer Check (`2×2` only if justified):** Sparse DeltaNet (`L10, L12`) ablation vs pure `3:1` OU scan.
- [ ] **5.4 Gate-1 Promotion Audit:**
  - Non-overlapping `WT103` PPL `< 39.38` (`AEON wt103_72M_e3` reference) at parity tokens?
  - `M_eff = 0` (`<= 2` max), `PR_rel(L10) >= 0.15`?
  - `corr(k, surprise/ce) > 0`?
  - Horizon `W=512` follow-up verification (`T=256 -> 2048` monotonic `<= 0%` drift)?

### `[Phase 5 — Open Decisions / Learnings / Modifications]`
- *(Log exact Gate-1 trajectories, 10k crossover outcome, and probe JSON hashes here...)*

---

## Phase 6 — Gate 2: `AEON-PULSE-361M` Scale & Stage-2 Hyperbolic Adapter (`RTX 5070 Ti`)
- [ ] **6.1 Pretrain Gate-1 Winner (`L=24`, `FineWeb-Edu`, `T=2048`, `W=1024`, `B=4 × GA=16 = 64`, `AdamW8bit + FP32 master`, `lr=5e-4`, `warmup=1500`, `drop=0.0`):**
  - Verify step-5k `PR_rel(L18 = gap_layer) >= 0.15` (`Wave-177` gate).
  - Verify `<= 5.5 GiB` peak VRAM on `RTX 5070 Ti`.
  - Confirm full **2D Horizon Law** (`T=256 -> 2048` monotonic improvement).
- [ ] **6.2 Stage-2 Tangent-Space Throat Adapter (`T_0 B^d`, `K=8` slots at `L14` exit):**
  - Run `5,000`-step hard CoT + structured JSON / `APIGen` tool-calling SFT with vs without tangent-space adapter.
  - Measure SFT accuracy gain, foundational `WT103` retention vs `T-RMSN`, and `M_eff` freeze immunity.

### `[Phase 6 — Open Decisions / Learnings / Modifications]`
- *(Record Gate-2 scaling behavior, whether `--shadow-throat-gap` was ever needed at `L18`, and Stage-2 SFT results here...)*
