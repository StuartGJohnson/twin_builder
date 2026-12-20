"""Synthetic recordings with exact ground truth (spec Chapter 12)."""

from twinlidar.synthetic.config import SyntheticConfig, load_synthetic_config
from twinlidar.synthetic.generate import SyntheticResult, run_synthetic
from twinlidar.synthetic.scenes import SCENES

__all__ = ["SCENES", "SyntheticConfig", "SyntheticResult", "load_synthetic_config", "run_synthetic"]
