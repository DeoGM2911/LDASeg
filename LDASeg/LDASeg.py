# Author: Dung Dinh Tran - dung20042911@gmail.com


"""
End-to-end LDASeg model (PyTorch).

Combines:
  - Label VAE (LabelEncoder, LabelDecoder) from ``label_vae.py``
  - ImageEncoder from ``model.py``
  - Denoiser + prior/posterior distributions from ``denoiser.py``

Supports two construction modes:
  1. ``LDASeg.from_full_config(model_config_path)`` — single config, backward-compatible
  2. ``LDASeg.from_configs(vae_cfg, img_enc_cfg, denoiser_cfg, ...)`` — staged training
     with optional checkpoint loading for pre-trained components
"""

import configparser
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.distributions import kl

from model import (
    LabelEncoder,
    LabelDecoder,
    ImageEncoder,
    Denoiser,
)
from label_vae import build_label_vae_from_config
from denoiser import (
    AxisAlignedConvGaussian,
    build_denoiser_from_config,
    build_image_encoder_from_config,
)


# ========================================================================== #
#  Config helpers (duplicated for standalone use)                              #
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
#  End-to-end LDASeg model                                                   #
# ========================================================================== #

class LDASeg(nn.Module):
    """End-to-end Latent Diffusion Segmentation model.

    Bundles the four LDASeg components (LabelEncoder, LabelDecoder,
    ImageEncoder, Denoiser) together with prior and posterior distribution
    networks (AxisAlignedConvGaussian).

    Parameters
    ----------
    label_encoder : LabelEncoder
    label_decoder : LabelDecoder
    image_encoder : ImageEncoder
    denoiser : Denoiser
    prior : AxisAlignedConvGaussian
    posterior : AxisAlignedConvGaussian
    """

    def __init__(
        self,
        label_encoder: LabelEncoder,
        label_decoder: LabelDecoder,
        image_encoder: ImageEncoder,
        denoiser: Denoiser,
        prior: AxisAlignedConvGaussian,
        posterior: AxisAlignedConvGaussian,
        learn_sigma: bool = False,
    ):
        super().__init__()
        self.label_encoder = label_encoder
        self.label_decoder = label_decoder
        self.image_encoder = image_encoder
        self.denoiser = denoiser
        self.prior = prior
        self.posterior = posterior
        self.learn_sigma = learn_sigma

    def forward(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        timestep: torch.Tensor,
        noisy_encoded: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Run the full forward pass.

        Args:
            image:         (B, C_img, H, W)      — input image.
            mask:          (B, 1, H, W)           — ground-truth binary segmentation mask.
            timestep:      (B,)                   — diffusion timestep for each sample.
            noisy_encoded: (B, 1, H_lat, W_lat)   — pre-noised latent from a diffusion
                           schedule (e.g. ``q_sample``).  If ``None``, simple additive
                           Gaussian noise is used as a fallback (useful for smoke tests
                           only — real training should supply this from the scheduler).

        Returns:
            dict with keys:
              - ``encoded``       : label encoder output (B, 1, H_lat, W_lat)
              - ``noisy_encoded`` : noisy latent fed to the denoiser
              - ``decoded``       : label decoder reconstruction (B, num_classes, H, W)
              - ``img_embedding`` : image encoder conditioning (B, 1, H_lat, W_lat)
              - ``denoiser_out``  : predicted noise (B, 1, H_lat, W_lat)
              - ``prior_dist``    : prior distribution (Independent Normal)
              - ``posterior_dist``: posterior distribution (Independent Normal)
              - ``kl_div``        : KL(posterior || prior), scalar per sample (B,)
              - ``vae_kl_div``    : VAE KL divergence vs N(0,I), scalar per sample (B,)
        """
        # 1. Encode the ground-truth mask into latent space (VAE)
        encoded, mu, logvar = self.label_encoder(mask)  # (B, 1, H_lat, W_lat)

        # VAE KL Divergence vs standard Normal prior N(0, I)
        # kl = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        vae_kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=[1, 2, 3]) # (B,)

        # 2. Obtain the noisy latent
        #    In a real training loop the caller should compute this via the
        #    diffusion schedule's q_sample(encoded, t, noise).  The fallback
        #    below is only for simple testing purposes.
        if noisy_encoded is None:
            noise = torch.randn_like(encoded)
            noisy_encoded = encoded + noise

        # 3. Encode the image into a conditioning embedding
        img_embedding = self.image_encoder.encode(image)  # (B, 1, H_lat, W_lat)

        # 4. Denoise: predict noise from *noisy* latent + image embedding
        denoiser_out = self.denoiser(noisy_encoded, img_embedding, timestep)

        # 5. Decode the clean encoded latent back to a segmentation mask
        decoded = self.label_decoder(encoded)  # (B, num_classes, H, W)

        # 6. Prior & Posterior distributions
        #    Both operate at latent resolution so that spatial dims match.
        #    Prior  sees (image_embedding, noisy_encoded)
        #    Posterior sees (image_embedding, denoiser_eps)
        prior_dist = self.prior(img_embedding, noisy_encoded)
        
        if self.learn_sigma:
            # When LearnSigma is enabled, denoiser_out has 2 channels (eps, var)
            # The posterior expects only the eps channel for calculating KL divergence.
            C = encoded.shape[1] 
            denoiser_eps, _ = torch.split(denoiser_out, C, dim=1)
        else:
            denoiser_eps = denoiser_out
            
        posterior_dist = self.posterior(img_embedding, denoiser_eps)

        # 7. KL divergence
        kl_div = kl.kl_divergence(posterior_dist, prior_dist)  # (B,)

        return {
            "encoded": encoded,
            "noisy_encoded": noisy_encoded,
            "decoded": decoded,
            "img_embedding": img_embedding,
            "denoiser_out": denoiser_out,
            "prior_dist": prior_dist,
            "posterior_dist": posterior_dist,
            "kl_div": kl_div,
            "vae_kl_div": vae_kl_div,
        }

    # ------------------------------------------------------------------ #
    #  Factory class methods                                               #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_full_config(cls, config_path: str = "config/model_config.ini") -> "LDASeg":
        """Build from a single monolithic config (backward-compatible).

        Parameters
        ----------
        config_path : str
            Path to ``model_config.ini`` containing all sections.

        Returns
        -------
        LDASeg
        """
        cfg = configparser.ConfigParser()
        cfg.read(config_path)

        # ---- Label Encoder ----------------------------------------------- #
        label_encoder = LabelEncoder(
            in_channels=_int(cfg, "LabelEncoder", "InChannels"),
            elayers=_int_list(cfg, "LabelEncoder", "EncoderLayers"),
            filter_num=_int(cfg, "LabelEncoder", "FilterNum"),
            filter_size=_int(cfg, "LabelEncoder", "FilterSize"),
            dropout=_float(cfg, "LabelEncoder", "Dropout"),
            use_bn=_bool(cfg, "LabelEncoder", "UseBatchNorm"),
            activation=_str(cfg, "LabelEncoder", "Activation"),
            blocks_per_stage=_int_list(cfg, "LabelEncoder", "BlocksPerStage") if cfg.has_option("LabelEncoder", "BlocksPerStage") else None,
        )

        # ---- Label Decoder ----------------------------------------------- #
        label_decoder = LabelDecoder(
            in_channels=_int(cfg, "LabelDecoder", "InChannels"),
            dlayers=_int_list(cfg, "LabelDecoder", "DecoderLayers"),
            filter_num=_int(cfg, "LabelDecoder", "FilterNum"),
            filter_size=_int(cfg, "LabelDecoder", "FilterSize"),
            dropout=_float(cfg, "LabelDecoder", "Dropout"),
            use_bn=_bool(cfg, "LabelDecoder", "UseBatchNorm"),
            num_classes=_int(cfg, "LabelDecoder", "NumClasses"),
            activation=_str(cfg, "LabelDecoder", "Activation"),
            blocks_per_stage=_int_list(cfg, "LabelDecoder", "BlocksPerStage") if cfg.has_option("LabelDecoder", "BlocksPerStage") else None,
        )

        # ---- Image Encoder (encoder-only — no decoder needed) ------------ #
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
        )

        # ---- Denoiser ---------------------------------------------------- #
        denoiser = _build_denoiser_from_cfg(cfg)
        learn_sigma = _bool(cfg, "Denoiser", "LearnSigma") if cfg.has_option("Denoiser", "LearnSigma") else False

        # ---- Distribution (prior & posterior) ---------------------------- #
        prior, posterior = _build_distributions_from_cfg(cfg)

        model = cls(
            label_encoder=label_encoder,
            label_decoder=label_decoder,
            image_encoder=image_encoder,
            denoiser=denoiser,
            prior=prior,
            posterior=posterior,
            learn_sigma=learn_sigma,
        )

        # Store latent size on the model for use by sampling code
        if cfg.has_section("Latent") and cfg.has_option("Latent", "LatentSize"):
            model.latent_size = cfg.getint("Latent", "LatentSize")
        else:
            model.latent_size = None

        return model

    @classmethod
    def from_configs(
        cls,
        vae_config: str,
        img_enc_config: str,
        denoiser_config: str,
        vae_checkpoint: Optional[str] = None,
        img_enc_checkpoint: Optional[str] = None,
    ) -> "LDASeg":
        """Build from separate component configs for staged training.

        Parameters
        ----------
        vae_config : str
            Path to ``vae_config.ini``.
        img_enc_config : str
            Path to ``image_encoder_config.ini``.
        denoiser_config : str
            Path to ``denoiser_config.ini``.
        vae_checkpoint : str, optional
            Path to a checkpoint containing pre-trained VAE
            (``label_encoder_state_dict`` and ``label_decoder_state_dict`` keys).
        img_enc_checkpoint : str, optional
            Path to a checkpoint containing pre-trained ImageEncoder
            (``image_encoder_state_dict`` key).

        Returns
        -------
        LDASeg
        """
        # Build components from their individual configs
        label_encoder, label_decoder = build_label_vae_from_config(vae_config)
        image_encoder = build_image_encoder_from_config(img_enc_config, encoder_only=True)
        denoiser, prior, posterior = build_denoiser_from_config(denoiser_config)

        # Load pre-trained weights if checkpoints are provided
        if vae_checkpoint is not None:
            ckpt = torch.load(vae_checkpoint, map_location="cpu", weights_only=True)
            if "label_encoder_state_dict" in ckpt:
                label_encoder.load_state_dict(ckpt["label_encoder_state_dict"])
            if "label_decoder_state_dict" in ckpt:
                label_decoder.load_state_dict(ckpt["label_decoder_state_dict"])

        if img_enc_checkpoint is not None:
            ckpt = torch.load(img_enc_checkpoint, map_location="cpu", weights_only=True)
            # Prefer encoder-only state dict; fall back to full dict for older checkpoints
            if "encoder_only_state_dict" in ckpt:
                image_encoder.load_state_dict(ckpt["encoder_only_state_dict"])
            elif "image_encoder_state_dict" in ckpt:
                image_encoder.load_state_dict(ckpt["image_encoder_state_dict"], strict=False)

        # Deduce learn_sigma from config
        denoiser_cfg_parser = configparser.ConfigParser()
        denoiser_cfg_parser.read(denoiser_config)
        learn_sigma = _bool(denoiser_cfg_parser, "Denoiser", "LearnSigma") if denoiser_cfg_parser.has_option("Denoiser", "LearnSigma") else False

        model = cls(
            label_encoder=label_encoder,
            label_decoder=label_decoder,
            image_encoder=image_encoder,
            denoiser=denoiser,
            prior=prior,
            posterior=posterior,
            learn_sigma=learn_sigma,
        )

        # Store latent size from VAE config
        vae_cfg = configparser.ConfigParser()
        vae_cfg.read(vae_config)
        if vae_cfg.has_section("Latent") and vae_cfg.has_option("Latent", "LatentSize"):
            model.latent_size = vae_cfg.getint("Latent", "LatentSize")
        else:
            model.latent_size = None

        if vae_cfg.has_section("Latent") and vae_cfg.has_option("Latent", "LatentChannels"):
            model.latent_channels = vae_cfg.getint("Latent", "LatentChannels")
        else:
            model.latent_channels = 1

        return model


# ========================================================================== #
#  Internal helpers for from_full_config                                      #
# ========================================================================== #

def _build_denoiser_from_cfg(cfg):
    """Build Denoiser from a pre-loaded ConfigParser (full config)."""
    return Denoiser(
        latent_channels=_int(cfg, "Denoiser", "LatentChannels"),
        cond_channels=_int(cfg, "Denoiser", "CondChannels"),
        first_conv_channels=_int(cfg, "Denoiser", "FirstConvChannels"),
        widths=_int_list(cfg, "Denoiser", "Widths"),
        has_attention=_bool_list(cfg, "Denoiser", "HasAttention"),
        num_res_blocks=_int(cfg, "Denoiser", "NumResBlocks"),
        norm_groups=_int(cfg, "Denoiser", "NormGroups"),
        interpolation=_str(cfg, "Denoiser", "Interpolation"),
        activation=_str(cfg, "Denoiser", "Activation"),
        time_mlp_depth=cfg.getint("Denoiser", "TimeMlpDepth", fallback=2),
        cond_drop_prob=_float(cfg, "Denoiser", "CondDropProb") if cfg.has_option("Denoiser", "CondDropProb") else 0.0,
        num_heads=cfg.getint("Denoiser", "NumHeads", fallback=1),
    )


def _build_distributions_from_cfg(cfg):
    """Build prior and posterior from a pre-loaded ConfigParser (full config)."""
    dist_in_ch = _int(cfg, "Distribution", "InputChannels")
    dist_filters = _int_list(cfg, "Distribution", "NumFilters")
    dist_convs = _int(cfg, "Distribution", "NoConvsPerBlock")
    dist_latent = _int(cfg, "Distribution", "LatentDim")

    prior = AxisAlignedConvGaussian(
        input_channels=dist_in_ch,
        num_filters=dist_filters,
        no_convs_per_block=dist_convs,
        latent_dim=dist_latent,
        posterior=True,
    )

    posterior = AxisAlignedConvGaussian(
        input_channels=dist_in_ch,
        num_filters=dist_filters,
        no_convs_per_block=dist_convs,
        latent_dim=dist_latent,
        posterior=True,
    )

    return prior, posterior


# ========================================================================== #
#  Backward-compatible convenience function                                   #
# ========================================================================== #

def build_ldaseg_from_config(config_path: str = "config/model_config.ini") -> LDASeg:
    """Build the complete LDASeg model from an INI config file.

    This is the backward-compatible entry point equivalent to the old
    ``build_ldseg_from_config`` from ``LDSeg_mod.py``.

    Parameters
    ----------
    config_path : str
        Path to ``model_config.ini``.

    Returns
    -------
    LDASeg
        The end-to-end model with all six sub-modules.
    """
    return LDASeg.from_full_config(config_path)
