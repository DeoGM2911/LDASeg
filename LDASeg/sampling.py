"""
Sampling utilities for LDSeg_mod.

Functions:
1. sample_segmentation: End-to-end sampling from input image to segmentation mask.
2. get_distribution_params: Forward pass to retrieve Prior/Posterior distributions.
3. segmentation_sample_loop: Wraps sampling loop for easy import.
"""

import torch
import torch.nn.functional as F
from tqdm import tqdm

def sample_segmentation(model, diffusion, image, num_samples=1, device='cuda', use_ddim=False, latent_size=None, cfg_scale=1.0):
    """
    Sample segmentation mask(s) for a given input image.

    Args:
        model (LDSeg): The trained LDSeg_mod model.
        diffusion (GaussianDiffusion): The diffusion process object.
        image (torch.Tensor): Input image tensor (B, C, H, W).
        num_samples (int): Number of samples per image in batch.
        device (str/torch.device): Device to run on.
        use_ddim (bool): Whether to use DDIM sampling (faster) or DDPM (default).
        latent_size (int or None): Spatial size of the latent. If None, reads
            from model.latent_size or defaults to H // 8.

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
    
    # Determine latent channels
    latent_channels = getattr(model, 'latent_channels', 1)

    with torch.no_grad():
        # 1. Encode Image to get conditioning embedding
        # Result: (B, LatentChannels, H_lat, W_lat)
        img_embedding = model.image_encoder.encode(image)
        
        # 2. Define the denoising loop function
        # The diffusion loop expects a model function: (x_t, t, **kwargs) -> output
        # We pass img_embedding as context via model_kwargs.
        def model_fn(x, t, context=None, **kwargs):
            # x: (B, 1, H_lat, W_lat) noisy latent
            # context: (B, ..., H_lat, W_lat) image embedding
            # t: (B,) timesteps
            if cfg_scale > 1.0:
                # Classifier-Free Guidance dual-pass
                cond_pred = model.denoiser(x, context, t)
                uncond_pred = model.denoiser(x, None, t)
                
                L = x.shape[1]
                if cond_pred.shape[1] == 2 * L:
                    cond_eps, cond_var = torch.split(cond_pred, L, dim=1)
                    uncond_eps, _ = torch.split(uncond_pred, L, dim=1)
                    
                    cfg_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
                    return torch.cat([cfg_eps, cond_var], dim=1)
                else:
                    return uncond_pred + cfg_scale * (cond_pred - uncond_pred)
            else:
                return model.denoiser(x, context, t)
        
        # 3. Create noise and sample
        # If batch size > 1, we might want to sample multiple times per image?
        # For now, assume 1-to-1 mapping or broadcast img_embedding if num_samples > 1.
        # If num_samples > 1 and B=1, we replicate img_embedding.
        
        if num_samples > 1 and B == 1:
            img_embedding = img_embedding.repeat(num_samples, 1, 1, 1)
            B = num_samples
        
        shape = (B, latent_channels, H_lat, W_lat) # Latent shape (latent_channels)
        
        # --- Custom reverse diffusion loop ---
        # We avoid using diffusion.p_sample_loop_progressive because it
        # contains legacy channel-slicing logic (org_MRI concatenation,
        # C=1 hardcoding) that breaks when latent_channels > 1.
        x_t = torch.randn(*shape, device=device)
        
        timesteps = list(range(diffusion.num_timesteps))[::-1]
        for i in timesteps:
            t = torch.tensor([i] * B, device=device).long()
            model_out = model_fn(x_t, diffusion._scale_timesteps(t), context=img_embedding)
            
            # Extract eps prediction (handle learn_sigma)
            if model_out.shape[1] == 2 * latent_channels:
                eps_pred, model_var_values = torch.split(model_out, latent_channels, dim=1)
            else:
                eps_pred = model_out
            
            # Predict x_0 from eps
            alpha_cumprod_t = _extract(diffusion.alphas_cumprod, t, x_t.shape)
            sqrt_recip = _extract(diffusion.sqrt_recip_alphas_cumprod, t, x_t.shape)
            sqrt_recipm1 = _extract(diffusion.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
            pred_x0 = sqrt_recip * x_t - sqrt_recipm1 * eps_pred
            
            # Compute posterior mean and variance
            post_mean_coef1 = _extract(diffusion.posterior_mean_coef1, t, x_t.shape)
            post_mean_coef2 = _extract(diffusion.posterior_mean_coef2, t, x_t.shape)
            model_mean = post_mean_coef1 * pred_x0 + post_mean_coef2 * x_t
            
            post_log_var = _extract(diffusion.posterior_log_variance_clipped, t, x_t.shape)
            
            noise = torch.randn_like(x_t) if i > 0 else torch.zeros_like(x_t)
            x_t = model_mean + noise * torch.exp(0.5 * post_log_var)
        
        final_latent = x_t
        
        # 4. Decode latent to segmentation logits
        decoded_logits = model.label_decoder(final_latent) # (B, NumClasses, H, W)
        
        # 5. Argmax to get integer mask
        pred_mask = torch.argmax(decoded_logits, dim=1, keepdim=True) # (B, 1, H, W)
        
        return pred_mask


def _extract(arr, timesteps, broadcast_shape):
    """Extract values from a 1-D numpy array for a batch of indices."""
    res = torch.from_numpy(arr).float().to(device=timesteps.device)[timesteps]
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


def get_distribution_params(model, image, mask, t, device='cuda'):
    """
    Run a full forward pass to get distribution parameters (Prior/Posterior).
    
    Args:
        model (LDSeg): Trained model.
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

def compute_metrics_for_dataloader(model, diffusion, dataloader, num_samples=4, device='cuda', use_ddim=False, latent_size=None, cfg_scale=1.0):
    """
    Compute GED, Max Dice, and Collective Insight for a given dataloader.
    
    Args:
        model (LDSeg): Trained model.
        diffusion (GaussianDiffusion): Diffusion process.
        dataloader (DataLoader): Validation dataloader.
        num_samples (int): Number of samples per image to generate for metrics. Usually matches number of annotators.
        device: Device.
        use_ddim (bool): Whether to use DDIM sampling (faster) or DDPM (default).
        
    Returns:
        dict: Aggregated metrics.
    """
    try:
        from .metrics import generalized_energy_distance, max_dice, collective_insight
    except ImportError:
        from metrics import generalized_energy_distance, max_dice, collective_insight

    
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
            pred = sample_segmentation(model, diffusion, images, num_samples=1, device=device, use_ddim=use_ddim, latent_size=latent_size, cfg_scale=cfg_scale)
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

