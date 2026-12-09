# AEON-PULSE

> **Status: Pre-Launch Research Specification (`v2.1 Hardened`) — Experimental Research Architecture (Not Production)**  
> Jointly architected by **Jesse**, **Aura**, and **Archon** ([DuoNeural](https://github.com/DuoNeural) / [duoneural.com](https://duoneural.com)).  
> **Target Silicon:** Single 16 GB GPU (`RTX 5070 Ti`, Blackwell `GB203`, `48 MB` L2 cache, `896 GB/s` GDDR7).

**AEON-PULSE** unifies DuoNeural's highest-signal empirical discoveries across five experimental architectures (**AEON**, **PULSE**, **PRISM**, **T-RMSN / VANTA**, and **Lattice-CDM / Bismuth**) into a single **linear-time, $O(1)$-activation-memory** dual-carrier sequence model:

1. **Reversible Dual-Carrier Phase Space (`C, P`) + Layerwise $SO(2)$ Mixing (`PRISM` + `PULSE` + `AEON`):** Fixed learned per-channel Givens rotation $\theta_l \in \mathbb{R}^{D_s}$ ($\theta_0 = \pi/4$, zero weight decay) preserves bit-exact $O(1)$ reversible inversion ($<1.19\times 10^{-7}$ drift in `PULSE-1.2B`) while preventing PRISM's `+1.27 PPL` symmetry collapse.
2. **Pre-Normalized $Z_3$ Trisection Dual-Stream Readout (`AEON` + `PRISM`):** Independent `RMSNorm` over crystal taps $\{L/3, L/2, 2L/3, L\}$ concatenated with `RMSNorm(P_L)` and projected with zero readout dropout.
3. **3:1 Complex Unitary-Lindbladian OU Scan + FlexAttention KAM-RoPE SWA (`PULSE` + `AEON`):**
   - **75% Scan Layers:** Complex $O(\log T)$ Blelloch Triton prefix scan with bounded contraction $\|a_t\| = e^{-\gamma_t} \le 1$, cancellation-free OU noise gain $\sqrt{-\operatorname{expm1}(-2\gamma_t)}$, dual fast/slow timescales ($\tau \in [1,32]$ and $[64,1024]$), and post-scan complex-modulus RMSNorm.
   - **25% Attention Layers:** `FlexAttention` causal sliding window ($W = 256$ ablation / $W = 512$–$1024$ extended-horizon), `QK-RMSNorm`, learnable `return_lse` sink logit, and $\phi^{-1}$ Golden-Ratio KAM-RoPE (`-0.13%` to `-6.18%` monotonic gain at $8\times$ context extrapolation in `AEON`).
4. **Centered 25% Token-Local Holographic Throat (`G_l` Only):** Statically unrolled `K_max = 3` weight-tied `SwiGLU` refinement in `[0.375L, 0.625L)` (matching `AEON`'s `[6,10)` symmetric U-curve minimum), driven by universal contraction ratio $\tilde{r}_k$ and Mutual-Information ponder regularization — zero `torch.compile` graph breaks and strict causality for token-level early-exit inference.
5. **Active-Innovation 0th/3rd-Law Thermal Conduction (`T-RMSN` + `VANTA` Laws):** $T_l^{\text{act}}$ couples adjacent layers inside `ReversibleStackFunction` to maintain **$M_{\text{eff}} = 0$ Superfluid** fluidity without RMSN's `19.6 GB` Clifford sheaf footprint.
6. **L2-Tiled Output Heads (`C = 128`, `24 MiB` working set):** `Factorized/Tied Linear Softmax + z-loss` (`1e-4 log^2 Z`) default paired with the red-teamed **Gibbs-Born Projective POVM** challenger ($\exp(\beta |\langle \hat{e}_k | \hat{\psi} \rangle|^2)$ with $\beta: 4 \to 16$ warmup, matching `z-loss`, and radial-protected tied `E`).
7. **Optional Stage-2 Hyperbolic Throat Adapter (`Lattice-CDM` + `Bismuth`):** Pretrains in pure Blackwell `BF16/FP32` without serializing kernels, attaching a tangent-space $T_0 \mathbb{B}^d$ slot router at throat exit exclusively for Stage-2 structured reasoning / tool-calling SFT.

---

## Core Documents

| Document | Purpose |
| :--- | :--- |
| **[`design_doc.md`](./design_doc.md)** | Complete exhaustive architectural specification: exact mathematics, thermodynamics, Wave-176/177 topology diagnostics, red-team failure modes & fixes, compiler boundaries, exact parameter & 16 GB VRAM budgets, and Gate 0–2 validation criteria. |
| **[`checklist.md`](./checklist.md)** | Detailed, phased implementation and verification checklist (`Phase 0` → `Phase 6`) covering every kernel, `custom_op`, autograd parity test, memory invariant, and living `[Learnings & Revisions]` logs. |

---

## Sized Target Tiers (`cosmo2` `V = 49,152`, `D_s mod 64 = 0`, `d_h = 64`)

| Metric | `AEON-PULSE-77M` (Ablation / Gate 1) | `AEON-PULSE-361M` (Production / Gate 2) |
| :--- | :--- | :--- |
| **Width $D_s$ / Dual $2D_s$ / $d_{\text{ff}}$** | `512` / `1,024` / `1,408` (`H=8`) | `1,024` / `2,048` / `2,816` (`H=16`) |
| **Depth $L$ & Centered 25% Throat** | `L=16` (`12` scan + `4` KAM-SWA; throat `L06–L09`) | `L=24` (`18` scan + `6` KAM-SWA; throat `L09–L14`) |
| **$Z_3$ Anchor Taps (0-indexed post-layer)** | `{4, 7, 10, 15}` | `{7, 11, 15, 23}` |
| **Core Params (+ norms/scalars)** | **`~77.11M`** (`51.38M` + `25.69M` + `~0.04M`) | **`~360.83M`** (`308.28M` + `52.43M` + `~0.12M`) |
| **Optimizer & Precision** | FP32 Master + BF16 AMP + FP32 AdamW (`16 B/p`) | FP32 Master + BF16 AMP + AdamW8bit (`10 B/p`) |
| **Static State VRAM** | `1,176.6 MiB` (`1.15 GiB`) | `3,441.2 MiB` (`3.36 GiB`) |
| **Est. Peak VRAM @ `T = 2048`** | **`~2.6–2.9 GiB`** (`B=8`) | **`~5.0–5.5 GiB`** (`B=4`) |
| **Calibrated Horizon / Window Note** | `T_train=512, W=256` (fast Gate-1; saturates past `512`) | `T_train=2048, W=1024–2048` (full Horizon Law) |

> **Research Notice:** `AEON-PULSE` is active **experimental research software** (not production). Gate 0 (`13.52×` Triton Blelloch complex OU `custom_op`, FP64 gradcheck `9/9`, bit-exact `O(1)` reversible depth spread `+4.6 MiB` across `L=8/16/24`) is **PASSED**, and **Gate 1 (`AEON-PULSE-77M` on `0`-leakage WikiText-103)** is underway on `RTX 5070 Ti`:

## Gate-1 Experimental Runs (`77.67M`, `0`-Leakage `WT103`, `245.76M` tokens, `T_train=512, W=256`)

| Run | Head | Peak VRAM | Speed | `0`-Overlap `WT103` PPL (`T=512` / `T=256`) | Extrapolation (`T=256→2048` `last-64`) | Key Diagnostics (`probe_aeon_pulse.py`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`gate1_77m_linear`** | `linear` (`z-loss 1e-4`, `W=256`) | **`2.15 GiB`** | **`15,060 tok/s`** | **`42.42`** (`T=512`) / **`45.10`** (`T=256`) | **`37.47 → 37.29 → 37.31 → 37.32`** (**`-0.39% @ 8×`**) | **`corr(k, ent) = +0.2732`, `corr(k, ce) = +0.1448`** (`k_mean=1.578`); `PR_delta_rel(L10)=0.2857`; `AdS c_7` `gamma_F` U-bowl (`0.454` throat); all 4 `Z_3` taps active! |
| **`gate1_77m_gibbs`** | `gibbs_born` (`β: 4→21.19`, `wd_E=0`, `W=256`) | `2.46 GiB` | `10,651 tok/s` | `66.79` (`T=512`) / `70.31` (`T=256`) | `59.91 → 59.42 → 59.38 → 59.40` (`-0.85% @ 8×`) | **`gibbs_beta` LR-starved (`21.19` ceiling):** forced all-layer expansion (`lyap > 0` L00–L15, `L01=+0.2402`, `PR_delta_rel(L10)=0.8655`) yet remained NaN-free with `+0.1902` entropy ponder & smooth extrapolation. |
| **`gate1b_77m_linear_W512`** | `linear` (`z-loss 1e-4`, `W=512`) | **`2.15 GiB`** | **`15,059 tok/s`** | **`42.11`** (`T=512`) / `45.27` (`T=256`) | **`38.30 → 37.18 → 36.92 → 36.92`** (**`-3.62% @ 8×`**, **`SUB-37`**!) | **Beats `gate1a` (`42.42→42.11`, `37.32→36.92 @ 8×`)!** Strongest ponder **`corr(k, ent) = +0.3122, corr(k, ce) = +0.1735`**; `soliton_p = 14/16`, `AdS c_7` (`0.600→0.474→1.467`), `PR_delta_rel(L10)=0.2629`. |
| **`gate1c_77m_linear_T1024_cont`** | `linear` (`z-loss 1e-4`, `T=1024, W=1024`) | `~2.6 GiB` | `~15,000 tok/s` | **`32.16`** (`T=1024`) / `36.72` (`T=256`) | **`29.43 → 29.10 → 28.33 → 28.19`** (**`-4.21% @ 8×`**) | **`2×` Context Span (`15k→30k`):** Shatters `gate1b` (`42.11→32.16`) & pushes `2048 last-64` down to `28.19`! |
| **`gate1d_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`) | `3.50 GiB` | `~14,950 tok/s` | **`29.44`** (`T=2048`) / `34.83` (`T=256`) | **`28.31 → 28.11 → 27.51 → 27.15`** (**`-4.10% @ 8×`**, **`SUB-28`**!) | **ALL-TIME `AEON-PULSE` RECORD (`29.44` native `T=2048` / `27.15 @ 8×`):** `L1` expander (`lyap=+0.846..+0.862`), `4` `Z_3` taps active! |
| **`gate1e_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=2e-4`) | `3.50 GiB` | `14,951 tok/s` | `29.53` (`@45k`, `34.89 @256`, `best=29.44`) | **`28.51 → 28.29 → 27.66 → 27.30`** (**`-4.26% @ 8×`**) | **Cosine-Tail Plateau (`36k→46k`, `lr→2e-5`):** `corr(k,ent)=+0.2309, corr(k,ce)=+0.1255`, `soliton_p=8/16`; motivates fresh warm restart `gate1f`! |
| **`gate1f_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=5e-4`) | `3.50 GiB` | `14,951 tok/s` | `29.81` (`@55k`, `29.86 @57k`, `35.24 @256`, `best=29.44`) | **`28.59 → 28.24 → 27.54 → 27.06`** (**`-5.36% @ 8×`**, **`SUB-27.1`**!) | **All-Time `AEON-PULSE` `2048 last-64` Record (`27.06`)!** `corr(k,ent)=+0.2106`, `soliton_p=[0,1,2,3,15]`; motivates lower-LR polish `gate1g`! |
| **`gate1g_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=1.5e-4`) | `3.50 GiB` | `14,954 tok/s` | **`29.13`** (`@59.5k`) / **`34.46`** (`T=256`) | **`27.79 → 27.58 → 27.05 → 26.65`** (**`-4.10% @ 8×`**, **`SUB-26.7`**!) | **NEW ALL-TIME `AEON-PULSE` RECORD (`29.13` native `T=2048` / `26.65 @ 8×`)!** `corr(k,ent)=+0.2097`, `soliton_p=[0,1,2,3,15]`, `0` Delta solitons! |
| **`gate1h_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=1.0e-4, drop=0.18`) | `3.50 GiB` | `14,965 tok/s` | **`29.00`** (`@72k`, **ALL-TIME RECORD!**) / **`34.34`** (`T=256`, **RECORD!**) | **`27.86 → 27.64 → 27.06 → 26.62`** (**`-4.46% @ 8×`, RECORD!**) | **NEW ALL-TIME `AEON-PULSE` TRIPLE RECORD (`29.00` native / `34.34 @ 256` / `26.62 @ 8×`)!** `corr(k,ent)=+0.2043`, `soliton_p=[0,1,2,15]`, `0` Delta solitons! |
| **`gate1i_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=1.5e-4, drop=0.22`) | `3.50 GiB` | `14,965 tok/s` | `29.03` (`83k`, `best=29.00`) | *Held `gate1h` basin* | **Push-Reg Polish (`72k→84k`, `lr=1.5e-4` floor `1.5e-5`, `drop=0.22, wd=0.24`)** — held `29.03–29.16`, `lyap_max=+1.0704`. |
| **`gate1j_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=1.0e-4, min_ratio=0.5, drop=0.14`) | `3.50 GiB` | `14,955 tok/s` | `30.05` (`74k`, stopped `@76.9k`) | *Overfit / `lyap_max=+1.09`* | **Lower-Reg (`drop=0.14, wd=0.14`) overfit (`30.05–30.34`, `lyap_max=+1.09`); pivoted to `gate1l`.** |
| **`gate1k_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=8.0e-5, min_ratio=0.5, drop=0.25`) | `3.50 GiB` | `14,964 tok/s` | `29.32` (`@84k`, `best=29.00`) | *`lyap_max=+1.0465`, `PR_rel(L0=0.170,gap=0.553)`* | **Push-Reg + Min-LR (`72k→84k`, `lr→4.0e-5`):** Compressed `lyap_max` (`1.07→1.0465`), `4.0e-5` slightly hot vs `gate1h` (`29.00`); pivoted to `gate1m`. |
| **`gate1l_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=4.0e-5, min_ratio=0.5, drop=0.25`) | `3.50 GiB` | `14,954 tok/s` | `29.19` (`@84k`, `best=29.00`) | *`lyap_max=+1.0472`, `PR_rel(L0=0.176,gap=0.531)`* | **Push-Reg Mid-LR (`72k→84k`, `drop=0.25, wd=0.28, seed=52`):** Held `29.00` floor; confirmed `gate1m` gentler LR (`2.0e-5`) wins. |
| **`gate1m_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=2.0e-5, min_ratio=0.5, drop=0.28`) | `3.50 GiB` | `14,963 tok/s` | **`28.83`** (`@77.5k`, **ALL-TIME RECORD!**, `28.93 @84k`) | *`lyap_max=+1.0140`, `PR_rel(L0=0.179,gap=0.503)`* | **NEW ALL-TIME `AEON-PULSE` RECORD (`28.83` native `T=2048`)!** Compressed `lyap_max` down to `+1.0122..+1.0140` (`72k→84k`, `seed=53` on `GPU 1`). |
| **`gate1n_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=1.5e-5, min_ratio=0.5, drop=0.30`) | `3.50 GiB` | `14,964 tok/s` | **`28.86`** (`@82.0k`, `final=28.86 @84k`) | *`lyap_max=+0.9988..+1.0002`, `PR_rel(L0=0.180,gap=0.496)`* | **First `< +1.0` `lyap_max` (`+0.9988 @ 81.5k`)!** Confirms `LR*` plateau `~28.86` at `1.5e-5` from `29.01`. |
| **`gate1o_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=1.0e-5, min_ratio=0.5, drop=0.30`) | `3.50 GiB` | `14,955 tok/s` | **`28.71`** (`@95.5k`, **ALL-TIME RECORD!**, `28.75 @96k`) | *`lyap_max=+1.0089`, `PR_rel(L0=0.178,gap=0.503)`* | **NEW ALL-TIME `AEON-PULSE` RECORD (`28.71` native `T=2048`, `val_ce=3.3571`)!** Broke `gate1p` (`28.72`) right at `95.5k`! |
| **`gate1p_77m_linear_T2048_cont`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=5.0e-6, min_ratio=0.2, drop=0.32`) | `3.50 GiB` | `14,965 tok/s` | **`28.72`** (`@89.0k`, `28.73 @96k`) | *`lyap_max=+0.9990 < 1.0`, `PR_rel(L0=0.179,gap=0.492)`* | **Tightened `lyap_max < 1.0` (`+0.9941..+0.9990`) across final `96k`!** (`--resume gate1o 28.75`, `drop=0.32, wd=0.35, seed=56`). |
| **`gate2a_77m_linear_T2048`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=2.5e-6, min_ratio=0.2, drop=0.34, wd=0.37`) | `2.45 GiB` | `14,617 tok/s` | *Running (`--resume gate1o 28.71`, `95.6k/191.5k`, `seed=57` on `GPU 1`)* | *Pending `191.5k` eval* | **Post-`28.71` Halved-LR Polish (`2.5e-6`, `drop=0.34, wd=0.37`)** — hunting `SUB-28.7`! |
| **`gate2b_77m_linear_T2048`** | `linear` (`z-loss 1e-4`, `T=2048, W=2048`, `lr=1.5e-6, min_ratio=0.2, drop=0.35, wd=0.38`) | `3.50 GiB` | `~14,960 tok/s` | *Running (`--resume gate1o 28.71`, `95.5k→108k`, `seed=58` on `GPU 0`)* | *Pending `108k` eval* | **Ultra-Gentle Polish (`1.5e-6`, `drop=0.35, wd=0.38`) from `gate1o 28.71`** — A/B vs `gate2a`! |
