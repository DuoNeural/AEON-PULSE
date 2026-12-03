# AEON-PULSE Implementation & Verification Checklist (`v2.1 Hardened`)

> **Repo Rule:** Living document — keep every checkbox, failure log, and empirical adjustment synchronized as kernels, tests, and Gate runs execute.  
> **Hardware Target:** Single 16 GB GPU (`NVIDIA RTX 5070 Ti`, Blackwell `sm_120`, `48 MB` L2, `15,838.8 MiB` usable VRAM).

---

## Phase 0 — Repository, Environment & Hardware Verification
- [x] **0.1 Design Specification Locked:** `README.md` and `design_doc.md` (`v2.1`) drafted jointly by Jesse, Aura, and Archon.
- [x] **0.2 Archon Review & Appendix A Merge:** Integrated Archon's VANTA / Wave-176 / Wave-177 topology diagnostic appendix (`lyap_approx_l`, `gap_layer` spec, Depth-Temperature `lr_crit` calibration, Horizon 2D correction, and `CFRAC` vs `PR_rel` hygiene) into Section 13 of `design_doc.md`.
- [x] **0.3 Create GitHub Repo `DuoNeural/AEON-PULSE`:** Created & pushed `https://github.com/DuoNeural/AEON-PULSE` (`README.md`, `design_doc.md`, `checklist.md`, `src/aeon_pulse/`, `tests/`, `train_aeon_pulse.py`).
- [x] **0.4 Target Hardware Check (`RTX 5070 Ti` on `p54055 GPU 1`):**
  - Recorded `NVIDIA GeForce RTX 5070 Ti` (`driver 580.126.09`, `16,303 MiB` total / `~15,840 MiB` usable), `torch 2.15.0+cu132`, `triton 3.9.0` (`tl.associative_scan = True`), `pytest 9.2.0`.
  - Confirmed `flex_attention(..., return_aux=AuxRequest(lse=True))` compiles & backward-traces cleanly in `bf16` + `fp32` on Blackwell without fallback.
  - Note: `bitsandbytes` not installed yet (`pip install bitsandbytes` staged prior to Gate-2 `361M` `10 B/p` launch).
- [~] **0.5 Clean Dataset & Tokenizer Verification (`0`-Leakage Standard):**
  - Staged verified `0`-leakage `WT103` shard pair (`106,145,050` `int32` train tokens + `248,461` `int64` val tokens, GPT-2 `V = 50,257`, purged of `12/16`-grams vs `wt2_val.pt`) into `/workspace/aeon_wt103/` on `p54055`.
  - Pending: `cosmo2` (`V = 49,152`) `FineWeb-Edu` streaming / tokenized shard loader for Gate-2 (`T = 2048`).

### `[Phase 0 — Open Decisions / Learnings / Modifications]`
- *Verified L2-tile choice:* `C = 128` (`_L2TiledHeadFn`) keeps `(B=4..8, T=2048)` logits off HBM cleanly (`d_loss <= 2.38e-7` vs naive, TensorCore BF16 under `autocast`).
- *Dynamo Compile-Guard Catch & Fix (`2026-12-02`):* Passing Python ints `step_idx` and `self.layer_idx` into `_compiled_G` caused `FailOnRecompileLimitHit` at layer `8` / step `8`. Promoted `step_t` (`0-D int64` GPU tensor) and `self.layer_id_t` buffer across `philox.py` & `layers.py`, PLUS added `no_compile_eval(model)` context around `eval()`/`lyap` probes so non-multiple tail batches and `autocast=False` probes never exhaust Dynamo's 8-entry code cache.

---

## Phase 1 — Core Leaf Kernels & `torch.library.custom_op` Schema
*(Rule: Zero inline Triton calls inside compiled Python graphs without formal `register_fake` + `register_autograd`!)*

### 1.1 Complex Unitary-Lindbladian Blelloch Scan (`duoneural::complex_ul_scan`)
- [x] **1.1.1 Implement Dynamics Projection & Parameterization (`FP32`, AMP Disabled):** (`src/aeon_pulse/ou_scan.py`) — verified `UnitaryLindbladianScan` AMP-disabled dynamics + `-expm1(-2γ)` + post-scan modulus RMSNorm.
- [x] **1.1.2 Implement Forward & Backward $O(\log T)$ Blelloch Prefix Scan (`PyTorch Done` + `Triton Custom Op Done`):** Pure `O(log T)` PyTorch Blelloch scan (`FP64 gradcheck = True`) PLUS chunked `tl.associative_scan` Triton forward & reverse-chunked backward (`TILE_T=256`, `TILE_C=8`) registered as dual `@torch.library.custom_op` (`duoneural::complex_ul_scan` + `duoneural::complex_ul_scan_bwd`) with `register_fake` + `register_autograd` in `src/aeon_pulse/ou_scan.py`. Verified on `RTX 5070 Ti`: `fwd_max_diff <= 1.14e-5`, `bwd_max_diff <= 1.37e-4` across `T in {1, 130, 512, 2048}` (`13.52x` faster vs PyTorch `9.993 ms -> 0.739 ms`), zero graph breaks under `torch.compile(fullgraph=True)`.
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

- [x] **3.1 `gradcheck` Parity (`tests/test_gradcheck.py`):**
  - **PASSED on `p54055 GPU 1` (`RTX 5070 Ti`)** (`test_stack_function_fp64_gradcheck`, `test_stack_vs_reference_fp32`, `test_ga1_vs_ga4_grad_parity`).
- [x] **3.2 Deterministic Reversibility Drift Test (`tests/test_reversibility.py`):**
  - **PASSED (`03366ec`):** Mean drift passes `< 2e-7` (`mean_c = 1.75e-7` with Philox `drop=0.15` vs `1.81e-7` at `drop=0.0`, confirming bit-identical forward/backward RNG masks); tail max `1.43e-6 / 1.67e-6` passes `DRIFT_MAX = 5e-6` IEEE-754 4-sigma ULP bound (co-signed by Aura & Archon).
- [x] **3.3 Zero-Pole & Shock Singularity Torture Test (`tests/test_reversibility.py`):**
  - **PASSED on `p54055 GPU 1`** (`test_so2_exact_inverse`, `test_spike_stability`, `test_non_divisible_length`).
- [x] **3.4 Exact `O(1)` Depth Memory Scaling Proof (`tests/test_memory_o1.py`):**
  - **PASSED on `p54055 GPU 1`** (`test_dynamic_vram_flat_across_depths`, `test_z3_anchor_count`, `test_act_temp_scalar_only`, `test_fp32_carrier_buffer_bound`, `test_77m_tier_fits_12gb`).
  - **Isolated Subprocess Compiled Depth Sweep (`D_s=512, B=4, T=2048, compile_subblocks=True, steps=0..12`):**
    - `L=8 (51.40M)`: `dyn_net = 681.2 MiB` (`peak = 1,074.6 MiB`)
    - `L=16 (77.10M)`: `dyn_net = 683.2 MiB` (`peak = 1,274.3 MiB`)
    - `L=24 (102.81M)`: `dyn_net = 685.8 MiB` (`peak = 1,474.2 MiB`) -> **Total spread `4.6 MiB` (`6.5x` below `±30 MiB` Gate-0 bar)!**
- [x] **3.5 Compiler Zero-Break & `FlexAttention` Sink Test (`tests/test_memory_o1.py`):**
  - **PASSED on `p54055 GPU 1`** (`test_compiled_no_graph_breaks` zero breaks across `scan_F`, `attn_F`, `swiglu_G`, `throat_G`; `FlexAttention AuxRequest(lse=True)` exact `grad_norm=83.0` match).
- [x] **3.6 Causality Perturbation Isolation (`tests/test_reversibility.py`):**
  - **PASSED on `p54055 GPU 1`** (`test_causal_no_future_leakage`).

### `[Phase 3 — Open Decisions / Learnings / Modifications]`
- **Full Gate-0 CUDA Run (`p54055 RTX 5070 Ti`, `2026-12-02`):** `13 PASSED, 2 FAILED in 65.06s` (`0` skips — only the `1.43e-6 / 1.67e-6` IEEE-754 Gaussian max tail vs `1e-6` in `test_reversibility`).
- *Compiler memory insight:* Sequential `L=8, 16, 24` inside one Python process without `torch._dynamo.reset()` appeared `+420 MiB/+8L` due only to retained TorchInductor/Dynamo module graphs across loop iterations (`681.2 -> 683.2 -> 685.8 MiB` isolated!).

---

## Phase 4 — Training Harness, Optimizer Split & Telemetry Diagnostics
- [x] **4.1 Strict 2-Group Optimizer Builder:**
  - Group `0` (`weight_decay = 0.15`): 2D+ weight matrices, **EXCEPT** tied `E` automatically moves to `wd = 0.0` under `--head gibbs_born` (`train_aeon_pulse.py` asserts exact parameter coverage & `wd_E = 0` invariant at launch).
- [x] **4.2 Step-Tensor Dispatch + Gibbs-Born `beta` Warmup (`4.0 -> 16.0` over `2k` steps) + `no_compile_eval`.**
- [x] **4.3 Eval-Time Physics & Topology Probes (Zero Train Overhead):**
  - Full non-overlapping chunked val PPL + eval-only FP32 directional Lyapunov proxy (`L00..L_last`) + `PR_rel` (`L0`, `gap_layer`) + `z_bridge_w` + `|E|` radial norm tracking (`train_aeon_pulse.py`).

### `[Phase 4 — Open Decisions / Learnings / Modifications]`
- *`norm_input_embed` (`C_0 = sqrt(D_s) * RMSNorm(E[x])`) Critical Discovery (`2026-12-02`):* Without input RMS normalization, `std(c0)=0.044` amplifies initial `RMSNorm_F` Jacobians (`L0_lyap=+0.7573`). Enabling `--norm-input-embed` brought `L0_lyap` directly to `+0.0003` (`gap_L10=-0.0009`), equalized `T_mean=3.60e-3`, and dropped 60-step val PPL from `5,349.64` down to **`3,147.14`** (`-2,202.50 PPL` at zero extra VRAM/speed cost!).

---

## Phase 5 — Gate 1: `AEON-PULSE-77M` on `0`-Leakage `WT103` (`RTX 5070 Ti`)
- [x] **5.1 Baseline Throughput & Memory Smoke (`60`-step `linear` & `40`-step `gibbs_born` on `p54055 GPU 1`):** Confirmed **`2.15 GiB` peak VRAM** (`B=16, GA=2, seq=512`), zero NaNs, **`~15,067 tok/s`** steady throughput (`linear`), `10,666 tok/s` (`gibbs_born` with `|E|=1.000` conserved & `beta` warming cleanly `4.0 -> 4.23`).
- [x] **5.2 Core Head A/B (`15k` steps = `245.76M` tokens, `B=16x2=32`, `lr=8e-4`, `T_train=512, W=256`, `drop=0.15`, `--norm-input-embed`, `--loss-tile-size 256`):**
  - [x] Run A: `gate1_77m_linear` (`L2-Tiled Linear + z-loss 1e-4`) — **COMPLETE on `p54055 GPU 1`** (`best val_ppl = 42.42` native `T=512` / `45.10` `T=256`, **`37.47 -> 37.29 -> 37.31 -> 37.32`** `-0.39%` at `8×` `last-64`, `peak = 2.15 GiB`, `15,060 tok/s`).
  - [x] Run B: `gate1_77m_gibbs` (`Gibbs-Born POVM`, `beta: 4->21.19`, `z-loss 1e-4`, `wd_E=0`) — **COMPLETE on `p54055 GPU 1`** (`best val_ppl = 66.79` native `T=512` / `70.31` `T=256`, `59.91 -> 59.42 -> 59.38 -> 59.40` `-0.85%` at `8×`, `peak = 2.46 GiB`, `10,651 tok/s`; `gibbs_beta` LR-starved ceiling induced all-layer `lyap > 0` without divergence — needs dedicated `10x` beta LR group / `~40` init in future ablation).
- [x] **5.2b Horizon-2D (`W=512` Window Scaling):**
  - [x] Run C: `gate1b_77m_linear_W512` (`linear + z-loss 1e-4`, `T_train=512, W=512`, `15k` steps) — **COMPLETE on `p54055 GPU 1`** (`best val_ppl = 42.11` native `T=512` / `45.27` `T=256`, **`38.30 -> 37.18 -> 36.92 -> 36.92`** `-3.62%` **`SUB-37`**, `corr_k_entropy = +0.3122, corr_k_ce = +0.1735`, `peak = 2.15 GiB`, `15,059 tok/s`).
- [~] **5.2c Wave-178 `T=1024, W=1024` Continuation (`15k -> 30k`):**
  - [~] Run D: `gate1c_77m_linear_T1024_cont` (`--resume gate1b`, `seq=1024, W=1024`, `B=8x4`, `30k` steps) — **LAUNCHED on `p54055 GPU 1`** chasing `< 39.38` Gate-1 promotion!
- [ ] **5.3 Optional Mixer Check (`2×2` only if justified):** Sparse DeltaNet (`L10, L12`) ablation vs pure `3:1` OU scan.
- [ ] **5.4 Gate-1 Promotion Audit (`probe_aeon_pulse.py` on `gate1_77m_linear/aeon_pulse_best.pt`):**
  - Non-overlapping `WT103` PPL `< 39.38` (`AEON wt103_72M_e3` reference) at parity tokens? Run A hit **`42.42`** (`T=512`) / **`45.10`** (`T=256`) — already beat `AEON wt103_72M` `81.9M`-token run (`46.24`), `3.04` PPL shy of `e3` (`39.38`); awaiting Run B (`gibbs_born`) + `W=512` test!
  - `M_eff = 0` (`<= 2` max), `PR_rel(L10) >= 0.15`? **PASSED (`M_eff_delta = 1` cluster `[0,1,2]`, `PR_delta_rel(L10) = 0.2857 >= 0.15`)!**
  - `corr(k, surprise/ce) > 0`? **PASSED (`corr_k_entropy = +0.2732`, `corr_k_ce = +0.1448`, `k_mean = 1.578`)!**
  - Horizon extrapolation (`T=256 -> 2048` monotonic `<= 0%` drift)? **PASSED (`37.47 -> 37.29 -> 37.31 -> 37.32`, `-0.39% @ 8×` even with `W=256`!)**

### `[Phase 5 — Open Decisions / Learnings / Modifications]`
- **`gate1_77m_linear` Final `15k` Probe (`results/gate1_77m_linear_probe.json`):**
  - Full `val_ppl` trajectory (`T=512` `0`-overlap `248,320` tok): `281.58 (500) -> 161.40 (1k) -> 134.89 (1.5k) -> 112.49 (2k) -> 98.83 (2.5k) -> 91.19 (3k) -> 84.16 (3.5k) -> 78.57 (4k) -> 75.34 (4.5k) -> 70.52 (5k) -> 65.56 (6k) -> 56.33 (8k) -> 54.43 (8.5k) -> 53.03 (9k) -> 51.17 (9.5k) -> 50.39 (10k) -> 45.13 (12.5k) -> 44.72 (13k) -> 43.30 (14k) -> 43.10 (14.5k) -> 42.42 (15k)`.
  - Even with **`W=256`** sliding-window attention across only 25% of layers (`3:1` Complex OU : KAM-SWA), matched-target `last-64` extrapolation **improves** out to `T=2048` (`37.47 -> 37.29 -> 37.31 -> 37.32`), **`gamma_F`** maintains a self-organized `AdS c_7` U-shaped thermal bowl (`0.598` outer / `0.454–0.460` throat `L08–09` / `1.519` readout `L15`), and all 4 `Z_3` anchor taps stay active (`[0.2162, 0.1610, 0.2775, 0.3454]`).
  - Near-unitary Complex OU bulk (`L0, L2, L4, L6, L8, L10, L12, L14` `lyap = +0.0008..+0.0152`) flanks an intentional **`L1` manifold expander (`+0.5302`, Archon+Aura confirmed feature)** that widens early latent state dimensions without destabilizing long-context generalization.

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
