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
- [x] **1.1.1 Implement Dynamics Projection & Parameterization (`FP32`, AMP Disabled):** (`src/aeon_pulse/ou_scan.py`) — verified `UnitaryLindbladianScan` AMP-disabled dynamics + `-expm1(-2γ)` + post-scan modulus RMSNorm.
- [~] **1.1.2 Implement Forward & Backward $O(\log T)$ Blelloch Prefix Scan (`PyTorch Done` / `Triton CUDA Pending`):** Pure `O(log T)` parallel Blelloch semigroup + exact conj-transpose backward scan implemented & verified via `FP64` `gradcheck` (`src/aeon_pulse/ou_scan.py`); Blackwell Triton kernel pending CUDA verification on RTX 5070 Ti.
- [x] **1.1.3 Register `duoneural::complex_ul_scan` Custom Op:** Registered with `register_fake` in `src/aeon_pulse/ou_scan.py`.
- [x] **1.1.4 Post-Scan Complex-Modulus RMSNorm + Gate:** Implemented in `UnitaryLindbladianScan.forward`.

### 1.2 L2-Tiled Fused Output Heads (`duoneural::tiled_loss`)
- [~] **1.2.1 Production Default — L2-Tiled Linear Softmax + Z-Loss (`C = 128`):** PyTorch chunked L2-tiled loop verified end-to-end (`missing_grads=[]` in `src/aeon_pulse/model.py`); fused Triton backward kernel pending RTX 5070 Ti CUDA.
- [~] **1.2.2 Gate-1 Challenger — Hardened Gibbs-Born Projective POVM:** Chunked Hermitian overlap + `1e-4 log(Z)^2` z-loss + `build_optimizer_groups` (`wd_E = 0.0` protection!) verified end-to-end (`missing_grads=[]`); live `beta: 4 -> 16` scheduler hook pending Phase 4 trainer.

### 1.3 Stateless Counter-Based Philox Dropout
- [x] **1.3.1 Implement Deterministic Tensor Dropout Helper:** Implemented stateless counter-seeded `philox_dropout` in `src/aeon_pulse/philox.py` (bit-identical mask parity verified: `drop=0.15` backward drift `mean_c=1.75e-7`, identical to `drop=0.0` `mean_c=1.81e-7`!).

### `[Phase 1 — Open Decisions / Learnings / Modifications]`
- *Gotcha watch:* Verify whether `torch.library.custom_op` + `FlexAttention` interact cleanly inside `torch.enable_grad()` local recompute blocks inside `ReversibleStackFunction.backward`.
- *(Space reserved for kernel benchmarks & numerical diffs...)*

---

## Phase 2 — Sub-Blocks (`F_l`, `G_l`) & Unified `ReversibleStackFunction`

### 2.1 Attention Sub-Block (`attn_F`, 25% of Layers)
- [x] **2.1.1 – 2.3.5 Backbone, Mixers, Throat & Unified `ReversibleStackFunction` Implemented (`src/aeon_pulse/layers.py`, `src/aeon_pulse/model.py`):**
  - `KAMSlidingWindowAttention` (`FlexAttention` `return_lse=True` sink on CUDA + exact reference fallback for CPU/FP64), `SwiGLUChannelMixer`, `HolographicThroatMixer` (`K_max=3` unrolled MI + hinge), `ReversibleStackFunction` (non-equidistant `Z_3` injection + exact `T_l^act` local autograd surrogate), pre-normalized `$Z_3$` bridge, and strict 2-group `build_optimizer_groups` (`wd_E=0.0` for `gibbs_born`).
  - *Verified on CPU:* Full **`FP64` `gradcheck = True` (`Z_3` taps + `T_l^act`)**, `test_stack_vs_reference_fp32 PASSED`, `test_ga1_vs_ga4_grad_parity PASSED`, `test_so2_exact_inverse PASSED`, `test_spike_stability PASSED`, `test_non_divisible_length PASSED`, `test_causal_no_future_leakage PASSED`, `missing_grads=[]` for both `linear` and `gibbs_born`.
  - *Pending CUDA (`RTX 5070 Ti`):* `FlexAttention` `BlockMask` + `return_lse` backward compile test, inner `torch.compile(fullgraph=True)` check, and `O(1)` `max_memory_allocated` proof (`test_memory_o1.py`).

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
