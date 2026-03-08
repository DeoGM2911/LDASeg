"""
Helpers for various likelihood-based losses. These are ported from the original
Ho et al. diffusion models codebase:
https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/utils.py
"""

import numpy as np

import torch as th


def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    Compute the KL divergence between two gaussians.

    Shapes are automatically broadcasted, so batches can be compared to
    scalars, among other use cases.
    """
    tensor = None
    for obj in (mean1, logvar1, mean2, logvar2):
        if isinstance(obj, th.Tensor):
            tensor = obj
            break
    assert tensor is not None, "at least one argument must be a Tensor"

    # Force variances to be Tensors. Broadcasting helps convert scalars to
    # Tensors, but it does not work for th.exp().
    logvar1, logvar2 = [
        x if isinstance(x, th.Tensor) else th.tensor(x).to(tensor)
        for x in (logvar1, logvar2)
    ]

    return 0.5 * (
        -1.0
        + logvar2
        - logvar1
        + th.exp(logvar1 - logvar2)
        + ((mean1 - mean2) ** 2) * th.exp(-logvar2)
    )


def approx_standard_normal_cdf(x):
    """
    A fast approximation of the cumulative distribution function of the
    standard normal.
    """
    return 0.5 * (1.0 + th.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * th.pow(x, 3))))


def discretized_gaussian_log_likelihood(x, *, means, log_scales):
    """
    Compute the log-likelihood of a Gaussian distribution discretizing to a
    given image.

    :param x: the target images. It is assumed that this was uint8 values,
              rescaled to the range [-1, 1].
    :param means: the Gaussian mean Tensor.
    :param log_scales: the Gaussian log stddev Tensor.
    :return: a tensor like x of log probabilities (in nats).
    """
    assert x.shape == means.shape == log_scales.shape
    centered_x = x - means
    inv_stdv = th.exp(-log_scales)
    plus_in = inv_stdv * (centered_x + 1.0 / 255.0)
    cdf_plus = approx_standard_normal_cdf(plus_in)
    min_in = inv_stdv * (centered_x - 1.0 / 255.0)
    cdf_min = approx_standard_normal_cdf(min_in)
    log_cdf_plus = th.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = th.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    log_probs = th.where(
        x < -0.999,
        log_cdf_plus,
        th.where(x > 0.999, log_one_minus_cdf_min, th.log(cdf_delta.clamp(min=1e-12))),
    )
    assert log_probs.shape == x.shape
    return log_probs


# ========================================================================== #
#  SSIM + L1 combined reconstruction loss                                     #
# ========================================================================== #

def _gaussian_window(window_size: int, sigma: float = 1.5) -> th.Tensor:
    """Create a 1D Gaussian kernel, then form a 2D window via outer product."""
    coords = th.arange(window_size, dtype=th.float32) - window_size // 2
    g = th.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g.unsqueeze(1) @ g.unsqueeze(0)  # (window_size, window_size)


def _ssim(
    x: th.Tensor,
    y: th.Tensor,
    window: th.Tensor,
    window_size: int,
    num_channels: int,
) -> th.Tensor:
    """Compute mean SSIM between x and y.

    Args:
        x, y: (B, C, H, W) tensors in the same value range.
        window: (1, 1, ws, ws) Gaussian kernel.
        window_size: spatial size of the window.
        num_channels: number of channels C.

    Returns:
        Scalar mean SSIM value.
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    # Expand window to all channels: (C, 1, ws, ws)
    win = window.expand(num_channels, -1, -1, -1)
    pad = window_size // 2

    mu_x = th.nn.functional.conv2d(x, win, padding=pad, groups=num_channels)
    mu_y = th.nn.functional.conv2d(y, win, padding=pad, groups=num_channels)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = th.nn.functional.conv2d(x * x, win, padding=pad, groups=num_channels) - mu_x_sq
    sigma_y_sq = th.nn.functional.conv2d(y * y, win, padding=pad, groups=num_channels) - mu_y_sq
    sigma_xy = th.nn.functional.conv2d(x * y, win, padding=pad, groups=num_channels) - mu_xy

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))

    return ssim_map.mean()


class CombinedL1SSIMLoss(th.nn.Module):
    """Combined L1 + SSIM reconstruction loss.

    L = lambda_l1 * L1(pred, target) + lambda_ssim * (1 - SSIM(pred, target))

    Parameters
    ----------
    lambda_l1 : float
        Weight for L1 (mean absolute error) term.
    lambda_ssim : float
        Weight for SSIM term (applied as ``1 - SSIM``).
    window_size : int
        Spatial size of the Gaussian SSIM window (must be odd).
    num_channels : int
        Number of image channels for the SSIM computation.
    """

    def __init__(
        self,
        lambda_l1: float = 1.0,
        lambda_ssim: float = 0.1,
        window_size: int = 11,
        num_channels: int = 4,
    ):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_ssim = lambda_ssim
        self.window_size = window_size
        self.num_channels = num_channels

        # Pre-compute Gaussian window (registered as buffer so it moves with .to())
        window = _gaussian_window(window_size)
        # Shape: (1, 1, window_size, window_size)
        self.register_buffer("window", window.unsqueeze(0).unsqueeze(0))

    def forward(self, pred: th.Tensor, target: th.Tensor) -> th.Tensor:
        """Compute combined loss.

        Args:
            pred: (B, C, H, W) predicted (reconstructed) image.
            target: (B, C, H, W) ground-truth image.

        Returns:
            Scalar loss value.
        """
        loss_l1 = th.nn.functional.l1_loss(pred, target)
        ssim_val = _ssim(pred, target, self.window, self.window_size, self.num_channels)
        loss_ssim = 1.0 - ssim_val
        return self.lambda_l1 * loss_l1 + self.lambda_ssim * loss_ssim
