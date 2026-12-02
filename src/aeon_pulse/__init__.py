"""AEON-PULSE v2.1 core package (Pre-Launch Research Architecture)."""

from .config import AEONPulseConfig, config_77m, config_361m
from .philox import philox_dropout
from .ou_scan import complex_ul_scan
from .model import AEONPulse, compute_thermo_loss, l2_tiled_head_loss

__all__ = [
    "AEONPulse",
    "AEONPulseConfig",
    "config_77m",
    "config_361m",
    "philox_dropout",
    "complex_ul_scan",
    "compute_thermo_loss",
    "l2_tiled_head_loss",
]
