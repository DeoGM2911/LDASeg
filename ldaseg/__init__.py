"""LDASeg: latent diffusion for ambiguous medical image segmentation."""

from .ldaseg import LDASeg, build_ldaseg_from_config

__all__ = ["LDASeg", "build_ldaseg_from_config"]
