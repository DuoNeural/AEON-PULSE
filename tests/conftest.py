"""
pytest fixtures for AEON-PULSE Gate-0 test suite.
Replace stub imports with actual src/ imports once model code exists.
"""

import pytest
import torch


# ---------------------------------------------------------------------------
# Stub config until src/aeon_pulse/config.py exists
# ---------------------------------------------------------------------------
class AEONPulseConfig:
    """Minimal config dataclass matching Aura's Gate-0 spec."""
    def __init__(self, **kwargs):
        self.d_s         = kwargs.get("d_s", 64)
        self.n_layers    = kwargs.get("n_layers", 6)
        self.n_heads     = kwargs.get("n_heads", 2)
        self.d_ff        = kwargs.get("d_ff", 176)
        self.attn_every  = kwargs.get("attn_every", 3)
        self.throat_start = kwargs.get("throat_start", 2)
        self.throat_end  = kwargs.get("throat_end", 4)
        self.anchor_taps = kwargs.get("anchor_taps", (1, 3, 4))
        self.window_size = kwargs.get("window_size", 32)
        self.dropout     = kwargs.get("dropout", 0.0)
        self.head_type   = kwargs.get("head_type", "linear")
        self.vocab_size  = kwargs.get("vocab_size", 256)   # tiny for tests


TINY_CFG = AEONPulseConfig()
TINY_CFG_DROP = AEONPulseConfig(dropout=0.15)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def model_fixture():
    """Tiny AEON-PULSE (d_s=64, L=6) for gradcheck and reversibility tests."""
    # TODO: replace with real model once src/ exists
    # from src.aeon_pulse.model import AEONPulse
    # return AEONPulse(TINY_CFG)
    pytest.skip("src/aeon_pulse/ not yet implemented — stub fixture")


@pytest.fixture
def model_fixture_drop():
    """Tiny AEON-PULSE with dropout=0.15 for Philox RNG parity tests."""
    pytest.skip("src/aeon_pulse/ not yet implemented — stub fixture")


@pytest.fixture
def model_factory():
    """Factory that returns a tiny model with variable n_layers for VRAM scaling tests."""
    def _factory(n_layers, d_s=64):
        cfg = AEONPulseConfig(n_layers=n_layers, d_s=d_s)
        # from src.aeon_pulse.model import AEONPulse
        # return AEONPulse(cfg)
        pytest.skip("src/aeon_pulse/ not yet implemented — stub fixture")
    return _factory


@pytest.fixture
def model_77m_fixture():
    """77M-tier model (D_s=512, L=16) for VRAM budget spot-check."""
    cfg = AEONPulseConfig(
        d_s=512, n_layers=16, n_heads=8, d_ff=1408,
        attn_every=3, throat_start=6, throat_end=10,
        anchor_taps=(4, 7, 10, 15), window_size=256,
        dropout=0.0, vocab_size=49152,
    )
    # from src.aeon_pulse.model import AEONPulse
    # return AEONPulse(cfg)
    pytest.skip("src/aeon_pulse/ not yet implemented — stub fixture")
