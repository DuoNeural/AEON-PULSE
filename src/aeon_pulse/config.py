"""Configuration profiles for AEON-PULSE v2.1."""

from dataclasses import dataclass, field
import math
from typing import Literal, Tuple


@dataclass
class AEONPulseConfig:
    """Validated AEON-PULSE v2.1 architectural configuration."""

    d_s: int = 64
    n_layers: int = 6
    n_heads: int = 2
    d_ff: int = 176
    attn_every: int = 4  # 3:1 rhythm -> attention at l % attn_every == attn_every - 1
    throat_start: int = 2
    throat_end: int = 4
    anchor_taps: Tuple[int, ...] = (1, 3, 4)
    window_size: int = 32
    dropout: float = 0.0
    head_type: Literal["linear", "gibbs_born"] = "linear"
    vocab_size: int = 256
    throat_inner_steps: int = 3
    rho_min: float = 0.05
    dhp_floor: float = 0.20
    theta_init_rad: float = math.pi / 4.0
    rope_base: float = 10000.0
    kam_detune: float = 0.05
    gibbs_beta_init: float = 4.0
    z_loss_weight: float = 1e-4
    loss_tile_size: int = 128
    shadow_throat_gap: bool = False
    norm_input_embed: bool = False
    compile_subblocks: bool = False

    def __post_init__(self) -> None:
        if self.d_s % 2 != 0:
            raise ValueError(f"d_s must be even (2*D_c), got {self.d_s}")
        if self.d_s >= 64 and self.d_s % 64 != 0:
            raise ValueError(f"d_s >= 64 must satisfy d_s % 64 == 0, got {self.d_s}")
        if self.d_s % self.n_heads != 0:
            raise ValueError(f"d_s={self.d_s} must be divisible by n_heads={self.n_heads}")
        if self.n_layers < 2:
            raise ValueError(f"n_layers must be >= 2, got {self.n_layers}")
        if not (0 <= self.throat_start <= self.throat_end <= self.n_layers):
            raise ValueError("Invalid throat bounds")
        self.anchor_taps = tuple(sorted({t for t in self.anchor_taps if 0 <= t < self.n_layers}))

    @property
    def d_c(self) -> int:
        return self.d_s // 2

    @property
    def head_dim(self) -> int:
        return self.d_s // self.n_heads

    @property
    def complex_head_dim(self) -> int:
        return self.d_c // self.n_heads

    @property
    def gap_layer(self) -> int:
        """Wave-177 structural weak point: L - n_terminal - 2 (n_terminal=4 for L>=16)."""
        n_term = 4 if self.n_layers >= 16 else max(1, self.n_layers // 4)
        return max(0, self.n_layers - n_term - 2)


def config_77m(head_type: Literal["linear", "gibbs_born"] = "linear") -> AEONPulseConfig:
    """Gate-1 Ablation Tier (~77.11M params, L=16, D_s=512, W=256)."""
    return AEONPulseConfig(
        d_s=512,
        n_layers=16,
        n_heads=8,
        d_ff=1408,
        attn_every=4,
        throat_start=6,
        throat_end=10,
        anchor_taps=(4, 7, 10, 15),
        window_size=256,
        dropout=0.15,
        head_type=head_type,
        vocab_size=49152,
    )


def config_361m(head_type: Literal["linear", "gibbs_born"] = "linear") -> AEONPulseConfig:
    """Gate-2 Production Tier (~360.83M params, L=24, D_s=1024, W=1024)."""
    return AEONPulseConfig(
        d_s=1024,
        n_layers=24,
        n_heads=16,
        d_ff=2816,
        attn_every=4,
        throat_start=9,
        throat_end=14,
        anchor_taps=(7, 11, 15, 23),
        window_size=1024,
        dropout=0.0,
        head_type=head_type,
        vocab_size=49152,
    )
