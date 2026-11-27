"""
Sampling utilities for LDASeg.

Functions:
1. sample_segmentation: end-to-end sampling from an input image to a segmentation mask
   (DDPM with optional learned variance, or DDIM; both support step skipping).
2. get_distribution_params: forward pass to retrieve the prior/posterior distributions.
3. compute_metrics_for_dataloader: sample several masks per image and compute GED, MaxDice, CI.
"""

import math

import numpy as np
import torch
from tqdm import tqdm


def sampling_timesteps(num_timesteps, sampling_steps=None):
    """Return the (descending) diffusion timesteps visited during sampling.

    ``sampling_steps`` of ``None``/``0`` (or >= ``num_timesteps``) visits every
    timestep; otherwise ``sampling_steps`` evenly spaced timesteps from
    ``num_timesteps - 1`` down to ``0`` are used.
    """
    if not sampling_steps or sampling_steps >= num_timesteps:
        return list(range(num_timesteps - 1, -1, -1))
    steps = np.linspace(0, num_timesteps - 1, sampling_steps).round().astype(int)
    return sorted(set(steps.tolist()), reverse=True)


def sample_segmentation(model, diffusion, image, num_samples=1, device='cuda', use_ddim=False,
                        latent_size=None, cfg_scale=1.0, sampling_steps=None, eta=0.0):
    """
    Sample segmentation mask(s) for a given input image.

    Args:
        model (LDASeg): The trained LDASeg model.
        diffusion (GaussianDiffusion): Diffusion process providing the noise schedule
            (``alphas_cumprod``). Create it without timestep respacing and use
            ``sampling_steps`` to skip steps instead.
        image (torch.Tensor): Input image tensor (B, C, H, W).
        num_samples (int): Number of samples when B == 1 (the image is replicated).
        device (str/torch.device): Device to run on.
        use_ddim (bool): Use the DDIM update instead of the ancestral DDPM update.
        latent_size (int or None): Spatial size of the latent. If None, reads
            from model.latent_size or defaults to H // 8.
        cfg_scale (float): Classifier-free guidance scale (> 1 enables CFG).
        sampling_steps (int or None): Number of denoising steps. None/0 = all
            ``diffusion.num_timesteps`` steps.
        eta (float): DDIM stochasticity (0 = deterministic DDIM, 1 ~ DDPM). Ignored for DDPM.

    With DDPM, if the denoiser predicts a variance (``LearnSigma = True``) the
    learned variance is used (interpolation between the posterior variance and
    beta, as in Improved DDPM); otherwise the fixed posterior variance is used.

    Returns:
        torch.Tensor: Predicted segmentation mask (B, 1, H, W) integer labels.
    """
    model.eval()
    image = image.to(device)
    B, C, H, W = image.shape

    # Determine latent spatial dimensions
    if latent_size is not None:
        H_lat = W_lat = latent_size
    elif hasattr(model, 'latent_size') and model.latent_size is not None:
        H_lat = W_lat = model.latent_size
    else:
        H_lat, W_lat = H // 8, W // 8  # default fallback

    latent_channels = getattr(model, 'latent_channels', 1)

    alphas_cumprod = np.asarray(diffusion.alphas_cumprod, dtype=np.float64)
    # A SpacedDiffusion maps its own step indices to the timesteps the model was trained on.
    timestep_map = getattr(diffusion, 'timestep_map', None)

    with torch.no_grad():
        # 1. Encode image to get the conditioning embedding
        img_embedding = model.image_encoder.encode(image)

        def model_fn(x, t, context):
            if cfg_scale > 1.0:
                # Classifier-free guidance: guide eps only, keep the conditional variance
                cond_pred = model.denoiser(x, context, t)
                uncond_pred = model.denoiser(x, None, t)
                L = x.shape[1]
                if cond_pred.shape[1] == 2 * L:
                    cond_eps, cond_var = torch.split(cond_pred, L, dim=1)
                    uncond_eps, _ = torch.split(uncond_pred, L, dim=1)
                    cfg_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
                    return torch.cat([cfg_eps, cond_var], dim=1)
                return uncond_pred + cfg_scale * (cond_pred - uncond_pred)
            return model.denoiser(x, context, t)

        if num_samples > 1 and B == 1:
            img_embedding = img_embedding.repeat(num_samples, 1, 1, 1)
            B = num_samples

        # 2. Reverse diffusion in latent space
        x_t = torch.randn(B, latent_channels, H_lat, W_lat, device=device)
        steps = sampling_timesteps(len(alphas_cumprod), sampling_steps)

        for k, i in enumerate(steps):
            i_prev = steps[k + 1] if k + 1 < len(steps) else -1
            a_t = alphas_cumprod[i]
            a_prev = alphas_cumprod[i_prev] if i_prev >= 0 else 1.0

            t_model = int(timestep_map[i]) if timestep_map is not None else i
            t = torch.full((B,), t_model, device=device, dtype=torch.long)
            model_out = model_fn(x_t, t, img_embedding)

            if model_out.shape[1] == 2 * latent_channels:
                eps, var_values = torch.split(model_out, latent_channels, dim=1)
            else:
                eps, var_values = model_out, None

            pred_x0 = (x_t - math.sqrt(1.0 - a_t) * eps) / math.sqrt(a_t)
            noise = torch.randn_like(x_t) if i_prev >= 0 else torch.zeros_like(x_t)

            if use_ddim:
                sigma = eta * math.sqrt((1.0 - a_prev) / (1.0 - a_t)) * math.sqrt(1.0 - a_t / a_prev)
                mean = math.sqrt(a_prev) * pred_x0 + math.sqrt(max(1.0 - a_prev - sigma ** 2, 0.0)) * eps
                x_t = mean + sigma * noise
            else:
                # Posterior q(x_prev | x_t, x_0) for an arbitrary (possibly skipped) step
                beta = 1.0 - a_t / a_prev
                post_var = beta * (1.0 - a_prev) / (1.0 - a_t)
                mean = (beta * math.sqrt(a_prev) / (1.0 - a_t)) * pred_x0 \
                    + ((1.0 - a_prev) * math.sqrt(1.0 - beta) / (1.0 - a_t)) * x_t
                min_log = math.log(max(post_var, 1e-20))
                if var_values is not None:
                    # LEARNED_RANGE: model output in [-1, 1] interpolates the log variance
                    frac = (var_values + 1.0) / 2.0
                    log_var = frac * math.log(beta) + (1.0 - frac) * min_log
                    x_t = mean + torch.exp(0.5 * log_var) * noise
                else:
                    x_t = mean + math.exp(0.5 * min_log) * noise

        # 3. Decode latent to segmentation logits and take the argmax
        decoded_logits = model.label_decoder(x_t)  # (B, NumClasses, H, W)
        return torch.argmax(decoded_logits, dim=1, keepdim=True)  # (B, 1, H, W)


def get_distribution_params(model, image, mask, t, device='cuda'):
    """
    Run a full forward pass to get distribution parameters (Prior/Posterior).
    
    Args:
        model (LDASeg): Trained model.
        image (torch.Tensor): Input image (B, C, H, W).
        mask (torch.Tensor): Ground truth mask (B, 1, H, W).
        t (torch.Tensor): Timesteps (B,).
        device: Device.
        
    Returns:
        dict: Model output dictionary containing 'prior_dist', 'posterior_dist', etc.
    """
    model.eval()
    image = image.to(device)
    mask = mask.to(device)
    t = t.to(device)
    
    with torch.no_grad():
        output = model(image, mask, t)
        
    return output

def compute_metrics_for_dataloader(model, diffusion, dataloader, num_samples=4, device='cuda', use_ddim=False,
                                   latent_size=None, cfg_scale=1.0, sampling_steps=None, eta=0.0):
    """
    Compute GED, Max Dice, and Collective Insight for a given dataloader.
    
    Args:
        model (LDASeg): Trained model.
        diffusion (GaussianDiffusion): Diffusion process.
        dataloader (DataLoader): Validation dataloader.
        num_samples (int): Number of samples per image to generate for metrics. Usually matches number of annotators.
        device: Device.
        use_ddim, latent_size, cfg_scale, sampling_steps, eta: see ``sample_segmentation``.
        
    Returns:
        dict: Aggregated metrics.
    """
    from .metrics import generalized_energy_distance, max_dice, collective_insight

    
    model.eval()
    
    all_ged = []
    all_max_dice = []
    all_ci = []
    all_sc = []
    all_da = []
    all_old_ci = []
    
    for images, all_masks, _paths in tqdm(dataloader, desc="Computing Metrics"):
        # images: (B, C, H, W)
        # all_masks: (B, 4, 1, H, W) - All 4 annotator ground truth masks
        # _paths: list of str (not used here)
        
        images = images.to(device)
        all_masks = all_masks.to(device)
        B = images.shape[0]
        
        # Generate M samples for each image in batch
        # shape: (M, B, 1, H, W)
        preds = []
        for _ in range(num_samples):
            # sample_segmentation returns (B, 1, H, W)
            pred = sample_segmentation(model, diffusion, images, num_samples=1, device=device,
                                       use_ddim=use_ddim, latent_size=latent_size, cfg_scale=cfg_scale,
                                       sampling_steps=sampling_steps, eta=eta)
            preds.append(pred)
        
        preds = torch.stack(preds, dim=0) # (M, B, 1, H, W)
        
        # Ground truths: (B, 4, 1, H, W) -> (N, B, 1, H, W)  where N=4
        gts = all_masks.permute(1, 0, 2, 3, 4)  # (4, B, 1, H, W)
        
        # Binarize inputs for metrics
        preds_bin = (preds > 0).float()
        gts_bin = (gts > 0).float()
        
        # Compute metrics for this batch
        ged = generalized_energy_distance(preds_bin, gts_bin)
        md = max_dice(preds_bin, gts_bin)
        ci, sc, _, da, old_ci = collective_insight(preds_bin, gts_bin)
        
        # ged shape is (B,) so we convert to a python list of B items and extend the global lists
        all_ged.extend(ged.tolist())
        all_max_dice.extend(md.tolist())
        all_ci.extend(ci.tolist())
        all_sc.extend(sc.tolist())
        all_da.extend(da.tolist())
        all_old_ci.extend(old_ci.tolist())
        
    return {
        'GED': sum(all_ged) / len(all_ged),
        'MaxDice': sum(all_max_dice) / len(all_max_dice),
        'CI': sum(all_ci) / len(all_ci),
        'Sensitivity': sum(all_sc) / len(all_sc),
        'Agreement': sum(all_da) / len(all_da),
        'OldCI': sum(all_old_ci) / len(all_old_ci)
    }

