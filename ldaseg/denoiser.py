# Author: Dung Dinh Tran - dung20042911@gmail.com


"""
Denoiser and prior/posterior distribution module for LDASeg.

Contains:
  - DistEncoder: CNN that progressively downsamples via AvgPool2d blocks
  - AxisAlignedConvGaussian: parametrises a diagonal Gaussian for prior/posterior
  - Config builder: ``build_denoiser_from_config``

All hyperparameters are loaded from ``denoiser_config.ini``.
"""

import configparser
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal, kl

from .model import (
    ImageEncoder,
    Denoiser as DenoiserModel,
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
#  Distribution modules                                                       #
# ========================================================================== #

class DistEncoder(nn.Module):
    """CNN that progressively downsamples via AvgPool2d blocks.

    Each block consists of ``no_convs_per_block`` Conv2d + ReLU layers.
    When ``posterior=True`` the input channel count is increased by 1 to
    accommodate a concatenated segmentation mask.
    """

    def __init__(
        self,
        input_channels: int,
        num_filters: Sequence[int],
        no_convs_per_block: int,
        padding: bool = True,
        posterior_channels: int = 0,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.num_filters = list(num_filters)

        self.input_channels += posterior_channels

        layers = []
        for i, out_dim in enumerate(self.num_filters):
            in_dim = self.input_channels if i == 0 else self.num_filters[i - 1]

            if i != 0:
                layers.append(nn.AvgPool2d(kernel_size=2, stride=2, padding=0, ceil_mode=True))

            layers.append(nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=int(padding)))
            layers.append(nn.BatchNorm2d(out_dim))
            layers.append(nn.ReLU(inplace=True))

            for _ in range(no_convs_per_block - 1):
                layers.append(nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=int(padding)))
                layers.append(nn.BatchNorm2d(out_dim))
                layers.append(nn.ReLU(inplace=True))

        self.layers = nn.Sequential(*layers)
        self.layers.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class AxisAlignedConvGaussian(nn.Module):
    """Convolutional network that parametrises a diagonal Gaussian.

    Returns a ``torch.distributions.Independent(Normal(...), 1)`` whose
    ``loc`` and ``scale`` have shape ``(B, latent_dim)``.

    Parameters
    ----------
    input_channels : int
        Image channels (before optional mask concatenation).
    num_filters : list[int]
        Filter widths per encoder block.
    no_convs_per_block : int
        Conv layers per block.
    latent_dim : int
        Dimensionality of mu and log sigma.
    posterior : bool
        If ``True`` the encoder expects ``(image, segm)`` concatenated along
        the channel axis and adds +1 to its input channels.
    """

    def __init__(
        self,
        input_channels: int,
        num_filters: Sequence[int],
        no_convs_per_block: int,
        latent_dim: int,
        posterior_channels: int = 0,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.num_filters = list(num_filters)
        self.no_convs_per_block = no_convs_per_block
        self.latent_dim = latent_dim
        self.posterior_channels = posterior_channels

        self.encoder = DistEncoder(
            self.input_channels,
            self.num_filters,
            self.no_convs_per_block,
            posterior_channels=self.posterior_channels,
        )
        self.conv_layer = nn.Conv2d(num_filters[-1], 2 * self.latent_dim, (1, 1), stride=1)

        nn.init.kaiming_normal_(self.conv_layer.weight, mode="fan_in", nonlinearity="relu")
        nn.init.normal_(self.conv_layer.bias)

    def forward(
        self,
        x: torch.Tensor,
        segm: Optional[torch.Tensor] = None,
    ) -> Independent:
        """
        Args:
            x:    (B, input_channels, H, W)  — image patch.
            segm: (B, 1, H, W) or ``None``  — segmentation mask (posterior only).

        Returns:
            A diagonal multivariate Normal distribution with ``event_shape = (latent_dim,)``.
        """
        if segm is not None:
            x = torch.cat((x, segm), dim=1)

        encoding = self.encoder(x)

        # Global average pool → (B, C, 1, 1)
        encoding = torch.mean(encoding, dim=2, keepdim=True)
        encoding = torch.mean(encoding, dim=3, keepdim=True)

        # Project to 2 × latent_dim → split into μ and log σ
        mu_log_sigma = self.conv_layer(encoding)
        mu_log_sigma = mu_log_sigma.squeeze(-1).squeeze(-1)  # (B, 2*latent_dim)

        mu = mu_log_sigma[:, : self.latent_dim]
        log_sigma = mu_log_sigma[:, self.latent_dim :]

        return Independent(Normal(loc=mu, scale=torch.exp(log_sigma)), 1)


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

def build_denoiser_from_config(config_path: str = "configs/denoiser_config.ini"):
    """Build the Denoiser and prior/posterior distributions from a config file.

    Parameters
    ----------
    config_path : str
        Path to ``denoiser_config.ini`` (must contain ``[Denoiser]``,
        ``[Distribution]`` sections).

    Returns
    -------
    (Denoiser, AxisAlignedConvGaussian, AxisAlignedConvGaussian)
        The denoiser, prior, and posterior networks.
    """
    cfg = configparser.ConfigParser()
    cfg.read(config_path)

    # ---- Denoiser -------------------------------------------------------- #
    latent_channels = _int(cfg, "Denoiser", "LatentChannels")
    learn_sigma = _bool(cfg, "Denoiser", "LearnSigma") if cfg.has_option("Denoiser", "LearnSigma") else False
    out_channels = latent_channels * 2 if learn_sigma else latent_channels

    denoiser = DenoiserModel(
        latent_channels=latent_channels,
        cond_channels=_int(cfg, "Denoiser", "CondChannels"),
        first_conv_channels=_int(cfg, "Denoiser", "FirstConvChannels"),
        widths=_int_list(cfg, "Denoiser", "Widths"),
        has_attention=_bool_list(cfg, "Denoiser", "HasAttention"),
        num_res_blocks=_int(cfg, "Denoiser", "NumResBlocks"),
        norm_groups=_int(cfg, "Denoiser", "NormGroups"),
        out_channels=out_channels,
        interpolation=_str(cfg, "Denoiser", "Interpolation"),
        activation=_str(cfg, "Denoiser", "Activation"),
        time_mlp_depth=cfg.getint("Denoiser", "TimeMlpDepth", fallback=2),
        cond_drop_prob=_float(cfg, "Denoiser", "CondDropProb") if cfg.has_option("Denoiser", "CondDropProb") else 0.0,
        num_heads=cfg.getint("Denoiser", "NumHeads", fallback=1),
    )

    # ---- Distribution (prior & posterior) -------------------------------- #
    dist_in_ch = _int(cfg, "Distribution", "InputChannels")
    dist_filters = _int_list(cfg, "Distribution", "NumFilters")
    dist_convs = _int(cfg, "Distribution", "NoConvsPerBlock")
    dist_latent = _int(cfg, "Distribution", "LatentDim")

    # NOTE: Both prior and posterior always receive two concatenated inputs
    # (img_embedding + something), so both need posterior_channels=latent_channels to account
    # for the extra channels from concatenation.
    prior = AxisAlignedConvGaussian(
        input_channels=dist_in_ch,
        num_filters=dist_filters,
        no_convs_per_block=dist_convs,
        latent_dim=dist_latent,
        posterior_channels=latent_channels,
    )

    posterior = AxisAlignedConvGaussian(
        input_channels=dist_in_ch,
        num_filters=dist_filters,
        no_convs_per_block=dist_convs,
        latent_dim=dist_latent,
        posterior_channels=latent_channels,
    )

    return denoiser, prior, posterior


def build_image_encoder_from_config(
    config_path: str = "configs/image_encoder_config.ini",
    encoder_only: bool = False,
):
    """Build the ImageEncoder from a config file.

    Parameters
    ----------
    config_path : str
        Path to ``image_encoder_config.ini`` (must contain ``[ImageEncoder]``,
        optionally ``[Decoder]`` for autoencoder mode).
    encoder_only : bool
        If ``True``, skip the ``[Decoder]`` section and build an encoder-only
        model (no decoder weights).  Use this for downstream stages
        (denoiser training, inference) where only ``encode()`` is needed.

    Returns
    -------
    ImageEncoder
        The image encoder network (with optional decoder for autoencoder training).
    """
    cfg = configparser.ConfigParser()
    cfg.read(config_path)

    # --- Decoder params (optional, skipped when encoder_only=True) --------- #
    decoder_kwargs = {}
    if not encoder_only and cfg.has_section("Decoder") and cfg.has_option("Decoder", "BlockMults"):
        raw = cfg.get("Decoder", "BlockMults").strip()
        if raw:
            decoder_kwargs["decoder_block_mults"] = _int_list(cfg, "Decoder", "BlockMults")
            if cfg.has_option("Decoder", "BlocksPerStage"):
                decoder_kwargs["decoder_blocks_per_stage"] = _int_list(cfg, "Decoder", "BlocksPerStage")
            if cfg.has_option("Decoder", "AttentionAfter"):
                raw_attn = cfg.get("Decoder", "AttentionAfter").strip()
                if raw_attn:
                    decoder_kwargs["decoder_attention_after"] = [int(x.strip()) for x in raw_attn.split(",")]
            if cfg.has_option("Decoder", "NoUpsampleAt"):
                raw_no_up = cfg.get("Decoder", "NoUpsampleAt").strip()
                if raw_no_up:
                    decoder_kwargs["decoder_no_upsample_at"] = [int(x.strip()) for x in raw_no_up.split(",")]

    image_encoder = ImageEncoder(
        in_channels=_int(cfg, "ImageEncoder", "InChannels"),
        filter_size=_int(cfg, "ImageEncoder", "FilterSize"),
        kernel_size=_int(cfg, "ImageEncoder", "KernelSize"),
        dropout=_float(cfg, "ImageEncoder", "Dropout"),
        groups=_int(cfg, "ImageEncoder", "Groups"),
        out_channels=_int(cfg, "ImageEncoder", "OutChannels"),
        block_mults=_int_list(cfg, "ImageEncoder", "BlockMults"),
        attention_after=_int_list(cfg, "ImageEncoder", "AttentionAfter"),
        activation=_str(cfg, "ImageEncoder", "Activation"),
        blocks_per_stage=_int_list(cfg, "ImageEncoder", "BlocksPerStage") if cfg.has_option("ImageEncoder", "BlocksPerStage") else None,
        no_downsample_at=_int_list(cfg, "ImageEncoder", "NoDownsampleAt") if cfg.has_option("ImageEncoder", "NoDownsampleAt") else None,
        num_heads=cfg.getint("ImageEncoder", "NumHeads", fallback=4),
        **decoder_kwargs,
    )

    return image_encoder

