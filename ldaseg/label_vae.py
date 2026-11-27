# Author: Dung Dinh Tran - dung20042911@gmail.com


"""
Label VAE module for LDASeg.

Contains:
  - LabelEncoder: compress a binary mask into a latent code
  - LabelDecoder: reconstruct a segmentation from the denoised latent
  - Utility functions for weight initialisation
  - Config builder: ``build_label_vae_from_config``

All hyperparameters are loaded from ``vae_config.ini``.
"""

import configparser
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .model import (
    LabelEncoder,
    LabelDecoder,
)


# ========================================================================== #
#  Utility functions                                                          #
# ========================================================================== #

def truncated_normal_(tensor: torch.Tensor, mean: float = 0, std: float = 1):
    """Fill *tensor* with values drawn from a truncated normal (±2σ)."""
    size = tensor.shape
    tmp = tensor.new_empty(size + (4,)).normal_()
    valid = (tmp < 2) & (tmp > -2)
    ind = valid.max(-1, keepdim=True)[1]
    tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
    tensor.data.mul_(std).add_(mean)


def init_weights(m: nn.Module):
    """Kaiming-normal init for Conv2d / ConvTranspose2d layers."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        truncated_normal_(m.bias, mean=0, std=0.001)


def init_weights_orthogonal_normal(m: nn.Module):
    """Orthogonal init for Conv2d / ConvTranspose2d layers."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.orthogonal_(m.weight)
        truncated_normal_(m.bias, mean=0, std=0.001)


def l2_regularisation(m: nn.Module) -> torch.Tensor:
    """Compute the L2 norm of all parameters in *m*."""
    l2_reg = None
    for W in m.parameters():
        if l2_reg is None:
            l2_reg = W.norm(2)
        else:
            l2_reg = l2_reg + W.norm(2)
    return l2_reg


# ========================================================================== #
#  Config helpers                                                             #
# ========================================================================== #

def _int(cfg, section, key):
    return cfg.getint(section, key)

def _float(cfg, section, key):
    return cfg.getfloat(section, key)

def _bool(cfg, section, key):
    return cfg.getboolean(section, key)

def _str(cfg, section, key):
    return cfg.get(section, key).strip()

def _int_list(cfg, section, key):
    return [int(x.strip()) for x in cfg.get(section, key).split(",")]

def _bool_list(cfg, section, key):
    return [x.strip().lower() in ("true", "1", "yes") for x in cfg.get(section, key).split(",")]


# ========================================================================== #
#  Builder                                                                    #
# ========================================================================== #

def build_label_vae_from_config(config_path: str = "configs/vae_config.ini"):
    """Build the LabelEncoder and LabelDecoder from a VAE config file.

    Parameters
    ----------
    config_path : str
        Path to ``vae_config.ini`` (must contain ``[Latent]``,
        ``[LabelEncoder]``, and ``[LabelDecoder]`` sections).

    Returns
    -------
    (LabelEncoder, LabelDecoder)
        The encoder-decoder pair.
    """
    cfg = configparser.ConfigParser()
    cfg.read(config_path)

    # Handle LatentChannels, fallback to 1 if missing for backwards compatibility
    if cfg.has_option("Latent", "LatentChannels"):
        latent_channels = _int(cfg, "Latent", "LatentChannels")
    else:
        latent_channels = 1

    # ---- Label Encoder --------------------------------------------------- #
    label_encoder = LabelEncoder(
        in_channels=_int(cfg, "LabelEncoder", "InChannels"),
        latent_channels=latent_channels,
        elayers=_int_list(cfg, "LabelEncoder", "EncoderLayers"),
        filter_num=_int(cfg, "LabelEncoder", "FilterNum"),
        filter_size=_int(cfg, "LabelEncoder", "FilterSize"),
        dropout=_float(cfg, "LabelEncoder", "Dropout"),
        use_bn=_bool(cfg, "LabelEncoder", "UseBatchNorm"),
        activation=_str(cfg, "LabelEncoder", "Activation"),
        blocks_per_stage=_int_list(cfg, "LabelEncoder", "BlocksPerStage") if cfg.has_option("LabelEncoder", "BlocksPerStage") else None,
    )

    # ---- Label Decoder --------------------------------------------------- #
    label_decoder = LabelDecoder(
        in_channels=latent_channels,
        dlayers=_int_list(cfg, "LabelDecoder", "DecoderLayers"),
        filter_num=_int(cfg, "LabelDecoder", "FilterNum"),
        filter_size=_int(cfg, "LabelDecoder", "FilterSize"),
        dropout=_float(cfg, "LabelDecoder", "Dropout"),
        use_bn=_bool(cfg, "LabelDecoder", "UseBatchNorm"),
        num_classes=_int(cfg, "LabelDecoder", "NumClasses"),
        activation=_str(cfg, "LabelDecoder", "Activation"),
        blocks_per_stage=_int_list(cfg, "LabelDecoder", "BlocksPerStage") if cfg.has_option("LabelDecoder", "BlocksPerStage") else None,
    )

    return label_encoder, label_decoder
