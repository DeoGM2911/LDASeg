"""
Training script for Denoiser + Prior/Posterior.

Usage:
    python train_denoiser.py --config configs/train_denoiser_config.ini

Prerequisites:
    - Pre-trained VAE checkpoint (from train_vae.py)
    - Pre-trained Image Encoder checkpoint (from train_img_enc.py)
    Set paths in [Pretrained] section of the config file.

Loss:
    L_total = Lambda_Diffusion * L_MSE + Lambda_KL * L_KL
    where L_MSE = MSE(predicted_noise, noise)
          L_KL  = KL(posterior || prior)

Checkpoint saves:
    - denoiser_state_dict, prior_state_dict, posterior_state_dict
    - ema_denoiser_params (if EMA enabled)
    - optimizer_state_dict, scheduler_state_dict, epoch, loss, val_loss
"""

import os
import argparse
import configparser
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm
import numpy as np
import copy

# Local imports
from ldaseg.dataloader import LIDCDataset, parse_augmentation_config
from ldaseg.label_vae import build_label_vae_from_config
from ldaseg.denoiser import build_denoiser_from_config, build_image_encoder_from_config
from ldaseg.nn import update_ema
from ldaseg.script_util import create_gaussian_diffusion

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))


# --- Configuration Parsing ---
def parse_args():
    parser = argparse.ArgumentParser(description="Train Denoiser + Prior/Posterior")
    parser.add_argument('--config', type=str, default='configs/train_denoiser_config.ini',
                        help='Path to Denoiser training config file')
    return parser.parse_args()


def resolve_path(path, base_dir):
    if os.path.isabs(path):
        return path
    if os.path.exists(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(base_dir, path))


def load_config(config_path):
    config = configparser.ConfigParser()
    config.read(config_path)
    return config


# --- LR Scheduler ---
def get_lr_scheduler(optimizer, config, steps_per_epoch):
    """Returns (scheduler, is_plateau). Plateau steps per-epoch with a metric; others step per-batch."""
    scheduler_type = config.get('Optimizer', 'LRScheduler')
    epochs = config.getint('Training', 'Epochs')
    warmup_epochs = config.getint('Optimizer', 'WarmupEpochs')
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    if scheduler_type == 'constant':
        return optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0), False
    elif scheduler_type == 'linear':
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), False
    elif scheduler_type == 'cosine':
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
            return 0.1 + 0.9 * cosine_decay
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), False
    elif scheduler_type == 'plateau':
        sched = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.getfloat('Optimizer', 'ReduceFactor', fallback=0.5),
            patience=config.getint('Optimizer', 'ReducePatience', fallback=8),
            min_lr=config.getfloat('Optimizer', 'MinLR', fallback=1e-7)
        )
        return sched, True
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


# --- Validation ---
def validate(denoiser, prior, posterior, label_encoder, image_encoder, 
             val_loader, diffusion, timesteps, criterion_mse, losses_cfg, device,
             learn_sigma=False):
    """Validation loop for Denoiser. Returns average validation losses."""
    denoiser.eval()
    prior.eval()
    posterior.eval()

    val_loss_total = 0.0
    val_diff_total = 0.0
    val_kl_total = 0.0
    val_vb_total = 0.0

    lambda_diff = losses_cfg.getfloat('Lambda_Diffusion')
    lambda_kl = losses_cfg.getfloat('Lambda_KL')
    beta_vb = losses_cfg.getfloat('Beta_VB', fallback=0.001)

    from torch.distributions import kl as kl_mod

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            # Sample timesteps
            t = torch.randint(0, timesteps, (images.shape[0],), device=device).long()

            # Frozen VAE: encode mask to latent (use mu for validation)
            _, clean_encoded, _ = label_encoder(masks)
            noise = torch.randn_like(clean_encoded)
            noisy_encoded = diffusion.q_sample(clean_encoded, t, noise=noise)

            # Frozen Image Encoder
            img_embedding = image_encoder.encode(images)

            # Denoiser forward
            denoiser_out = denoiser(noisy_encoded, img_embedding, t)

            # --- Learn Sigma: split output and compute VB loss ---
            if learn_sigma:
                C = clean_encoded.shape[1]  # latent channels (1)
                denoiser_eps, denoiser_var = torch.split(denoiser_out, C, dim=1)

                # VB loss via diffusion._vb_terms_bpd with detached mean
                frozen_out = torch.cat([denoiser_eps.detach(), denoiser_var], dim=1)
                vb_terms = diffusion._vb_terms_bpd(
                    model=lambda *args, r=frozen_out: r,
                    x_start=clean_encoded,
                    x_t=noisy_encoded,
                    t=t,
                    clip_denoised=False,
                )
                loss_vb = vb_terms["output"].mean() * (timesteps / 1000.0)
            else:
                denoiser_eps = denoiser_out
                loss_vb = torch.tensor(0.0, device=device)

            # Prior & Posterior (use eps only, not var channels)
            prior_dist = prior(img_embedding, noisy_encoded)
            posterior_dist = posterior(img_embedding, denoiser_eps)

            # Losses
            loss_diff = criterion_mse(denoiser_eps, noise)
            loss_kl = kl_mod.kl_divergence(posterior_dist, prior_dist).mean()

            loss_total = lambda_diff * loss_diff + lambda_kl * loss_kl + beta_vb * loss_vb

            val_loss_total += loss_total.item()
            val_diff_total += loss_diff.item()
            val_kl_total += loss_kl.item()
            val_vb_total += loss_vb.item()

    num_batches = len(val_loader)
    return {
        'loss': val_loss_total / num_batches,
        'diff': val_diff_total / num_batches,
        'kl': val_kl_total / num_batches,
        'vb': val_vb_total / num_batches,
    }


# --- Training ---
def train(args):
    # 1. Load Config
    config_path = resolve_path(args.config, SCRIPT_DIR)
    train_cfg = load_config(config_path)
    config_dir = os.path.dirname(config_path)

    # 2. Setup Logging
    log_dir = resolve_path(train_cfg.get('Logging', 'LogDir'), config_dir)
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        filename=os.path.join(log_dir, 'train_denoiser.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filemode='w'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)

    logging.info("Starting Denoiser training...")
    logging.info(f"Loaded config from {config_path}")

    # 3. Setup Device & Seed
    device_name = train_cfg.get('Device', 'Device', fallback=None)
    if device_name:
        device = torch.device(device_name)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    seed = train_cfg.getint('Training', 'Seed')
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        if device.type == 'cuda' and device.index is not None:
            torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)

    # 4. Data Loaders
    dataset_dir = resolve_path(train_cfg.get('Data', 'DatasetDir'), config_dir)
    val_dir = resolve_path(train_cfg.get('Data', 'ValidationDir'), config_dir)
    batch_size = train_cfg.getint('Training', 'BatchSize')
    num_workers = train_cfg.getint('Data', 'NumWorkers')

    if not os.path.exists(dataset_dir):
        logging.error(f"Dataset directory not found: {dataset_dir}")
        return

    aug_cfg = parse_augmentation_config(config_path)
    if aug_cfg:
        logging.info(f"Data augmentation ENABLED (p={aug_cfg['probability']:.1f})")
    else:
        logging.info("Data augmentation DISABLED")

    train_dataset = LIDCDataset(dataset_dir, test_flag=False, augmentation_cfg=aug_cfg)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    logging.info(f"Train Dataset loaded with {len(train_dataset)} samples.")

    val_loader = None
    if os.path.exists(val_dir):
        val_dataset = LIDCDataset(val_dir, test_flag=False)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, drop_last=False)
        logging.info(f"Validation Dataset loaded with {len(val_dataset)} samples.")
    else:
        logging.warning(f"Validation directory not found: {val_dir}. Skipping validation.")

    # 5. Load Pre-trained Frozen Components
    # --- VAE (frozen) ---
    vae_config_path = os.path.join(SCRIPT_DIR, 'configs', 'vae_config.ini')
    label_encoder, label_decoder = build_label_vae_from_config(vae_config_path)

    vae_ckpt_path = train_cfg.get('Pretrained', 'VAECheckpoint', fallback='').strip()
    if vae_ckpt_path:
        vae_ckpt_path = resolve_path(vae_ckpt_path, config_dir)
        logging.info(f"Loading pre-trained VAE from {vae_ckpt_path}")
        vae_ckpt = torch.load(vae_ckpt_path, map_location='cpu', weights_only=True)
        label_encoder.load_state_dict(vae_ckpt['label_encoder_state_dict'])
        label_decoder.load_state_dict(vae_ckpt['label_decoder_state_dict'])
    else:
        logging.warning("No VAE checkpoint specified. Using randomly initialized VAE (not recommended).")

    label_encoder = label_encoder.to(device)
    label_decoder = label_decoder.to(device)
    label_encoder.eval()
    label_decoder.eval()
    for p in label_encoder.parameters():
        p.requires_grad = False
    for p in label_decoder.parameters():
        p.requires_grad = False
    logging.info("VAE loaded and frozen.")

    # --- Image Encoder (frozen, encoder-only — no decoder needed) ---
    img_enc_config_path = os.path.join(SCRIPT_DIR, 'configs', 'image_encoder_config.ini')
    image_encoder = build_image_encoder_from_config(img_enc_config_path, encoder_only=True)

    img_enc_ckpt_path = train_cfg.get('Pretrained', 'ImageEncoderCheckpoint', fallback='').strip()
    if img_enc_ckpt_path:
        img_enc_ckpt_path = resolve_path(img_enc_ckpt_path, config_dir)
        logging.info(f"Loading pre-trained Image Encoder from {img_enc_ckpt_path}")
        img_enc_ckpt = torch.load(img_enc_ckpt_path, map_location='cpu', weights_only=True)
        # Prefer encoder-only state dict (no decoder weights); fall back to full dict
        if 'encoder_only_state_dict' in img_enc_ckpt:
            image_encoder.load_state_dict(img_enc_ckpt['encoder_only_state_dict'])
        else:
            image_encoder.load_state_dict(img_enc_ckpt['image_encoder_state_dict'], strict=False)
    else:
        logging.warning("No Image Encoder checkpoint specified. Using randomly initialized encoder (not recommended).")

    image_encoder = image_encoder.to(device)
    image_encoder.eval()
    for p in image_encoder.parameters():
        p.requires_grad = False
    logging.info("Image Encoder loaded and frozen.")

    # 6. Trainable Components: Denoiser + Prior + Posterior
    denoiser_config_path = os.path.join(SCRIPT_DIR, 'configs', 'denoiser_config.ini')
    denoiser, prior, posterior = build_denoiser_from_config(denoiser_config_path)
    denoiser = denoiser.to(device)
    prior = prior.to(device)
    posterior = posterior.to(device)

    trainable_params = (sum(p.numel() for p in denoiser.parameters()) +
                        sum(p.numel() for p in prior.parameters()) +
                        sum(p.numel() for p in posterior.parameters()))
    logging.info(f"Denoiser + Prior/Posterior trainable parameters: {trainable_params:,}")

    # 7. Noise Scheduler
    denoiser_cfg = load_config(denoiser_config_path)
    schedule_type = denoiser_cfg.get('NoiseScheduler', 'Scheduler')
    timesteps = denoiser_cfg.getint('NoiseScheduler', 'Timesteps')
    learn_sigma = denoiser_cfg.getboolean('Denoiser', 'LearnSigma', fallback=False)
    diffusion = create_gaussian_diffusion(
        steps=timesteps,
        noise_schedule=schedule_type,
        learn_sigma=learn_sigma,
        rescale_learned_sigmas=learn_sigma,
    )
    logging.info(f"Noise scheduler: {schedule_type}, steps: {timesteps}, learn_sigma: {learn_sigma}")

    # 8. Optimizer & Scheduler
    all_trainable = (list(denoiser.parameters()) +
                     list(prior.parameters()) +
                     list(posterior.parameters()))
    optimizer = optim.AdamW(
        all_trainable,
        lr=train_cfg.getfloat('Optimizer', 'LearningRate'),
        weight_decay=train_cfg.getfloat('Optimizer', 'WeightDecay'),
    )
    scheduler, is_plateau = get_lr_scheduler(optimizer, train_cfg, len(train_loader))

    use_amp = train_cfg.getboolean('Training', 'MixedPrecision')
    grad_clip_norm = train_cfg.getfloat('Training', 'GradClipNorm', fallback=1.0)

    # 9. Losses
    criterion_mse = nn.MSELoss()
    lambda_diff = train_cfg.getfloat('Losses', 'Lambda_Diffusion')
    lambda_kl = train_cfg.getfloat('Losses', 'Lambda_KL')
    beta_vb = train_cfg.getfloat('Losses', 'Beta_VB', fallback=0.001)

    from torch.distributions import kl as kl_mod

    # 10. EMA Setup
    ema_enable = train_cfg.getboolean('EMA', 'Enable', fallback=False)
    ema_decay = train_cfg.getfloat('EMA', 'Decay', fallback=0.9999)
    if ema_enable:
        logging.info(f"Denoiser EMA enabled with decay {ema_decay}")
        ema_denoiser_params = [copy.deepcopy(p).detach() for p in denoiser.parameters()]
    else:
        ema_denoiser_params = None

    # 11. Training Loop
    epochs = train_cfg.getint('Training', 'Epochs')
    save_interval = train_cfg.getint('Logging', 'SaveInterval')

    # Early Stopping
    early_stop_enable = train_cfg.getboolean('EarlyStopping', 'Enable')
    monitor_metric = train_cfg.get('EarlyStopping', 'Monitor')
    patience = train_cfg.getint('EarlyStopping', 'Patience')
    min_delta = train_cfg.getfloat('EarlyStopping', 'MinDelta')
    best_metric = float('inf')
    patience_counter = 0

    num_train_batches = len(train_loader)

    for epoch in range(epochs):
        denoiser.train()
        prior.train()
        posterior.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for i, (images, masks) in enumerate(pbar):
            images = images.to(device)  # (B, 4, H, W)
            masks = masks.to(device)    # (B, 1, H, W)

            optimizer.zero_grad()

            # Sample timesteps
            t = torch.randint(0, timesteps, (images.shape[0],), device=device).long()

            with autocast(enabled=use_amp, dtype=torch.bfloat16):
                # Frozen forward passes
                with torch.no_grad():
                    # VAE: encode mask to latent (use sampled z)
                    clean_encoded, _, _ = label_encoder(masks)
                    noise = torch.randn_like(clean_encoded)
                    noisy_encoded = diffusion.q_sample(clean_encoded, t, noise=noise)

                    # Image Encoder: image to conditioning embedding
                    img_embedding = image_encoder.encode(images)

                # Trainable forward passes
                denoiser_out = denoiser(noisy_encoded, img_embedding, t)

                # --- Learn Sigma: split output and compute VB loss ---
                if learn_sigma:
                    C = clean_encoded.shape[1]  # latent channels (1)
                    denoiser_eps, denoiser_var = torch.split(denoiser_out, C, dim=1)

                    # VB loss: use detached mean so variance gradients don't
                    # interfere with the mean (noise) prediction.
                    frozen_out = torch.cat([denoiser_eps.detach(), denoiser_var], dim=1)
                    vb_terms = diffusion._vb_terms_bpd(
                        model=lambda *args, r=frozen_out: r,
                        x_start=clean_encoded.detach(),
                        x_t=noisy_encoded.detach(),
                        t=t,
                        clip_denoised=False,
                    )
                    loss_vb = vb_terms["output"].mean() * (timesteps / 1000.0)
                else:
                    denoiser_eps = denoiser_out
                    loss_vb = torch.tensor(0.0, device=device)

                # Prior & Posterior (use eps only, not var channels)
                prior_dist = prior(img_embedding, noisy_encoded)
                posterior_dist = posterior(img_embedding, denoiser_eps)

                # Losses
                loss_diff = criterion_mse(denoiser_eps, noise)
                loss_kl = kl_mod.kl_divergence(posterior_dist, prior_dist).mean()

                loss_total = lambda_diff * loss_diff + lambda_kl * loss_kl + beta_vb * loss_vb

            # Backward
            loss_total.backward()

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=grad_clip_norm)

            optimizer.step()
            if not is_plateau:
                scheduler.step()

            # Update EMA
            if ema_enable:
                update_ema(ema_denoiser_params, list(denoiser.parameters()), rate=ema_decay)

            epoch_loss += loss_total.item()

            postfix = {
                'Loss': f"{loss_total.item():.4f}",
                'Diff': f"{loss_diff.item():.4f}",
                'KL': f"{loss_kl.item():.4f}",
            }
            if learn_sigma:
                postfix['VB'] = f"{loss_vb.item():.4f}"
            pbar.set_postfix(postfix)

            log_msg = (
                "Epoch %d/%d Batch %d/%d - Loss: %.6f (Diff: %.6f, KL: %.6f"
            )
            log_args = [epoch + 1, epochs, i + 1, num_train_batches,
                        loss_total.item(), loss_diff.item(), loss_kl.item()]
            if learn_sigma:
                log_msg += ", VB: %.6f"
                log_args.append(loss_vb.item())
            log_msg += ")"
            logging.info(log_msg, *log_args)

        avg_train_loss = epoch_loss / len(train_loader)
        logging.info(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.6f}")

        # Validation
        avg_val_loss = float('inf')
        if val_loader:
            if ema_enable:
                # Swap to EMA params for validation
                orig_denoiser_params = [copy.deepcopy(p).detach() for p in denoiser.parameters()]
                for p, ema_p in zip(denoiser.parameters(), ema_denoiser_params):
                    p.data.copy_(ema_p.data)

            val_metrics = validate(denoiser, prior, posterior, label_encoder, image_encoder,
                                   val_loader, diffusion, timesteps, criterion_mse,
                                   train_cfg['Losses'], device,
                                   learn_sigma=learn_sigma)
            avg_val_loss = val_metrics['loss']
            val_log = (
                f"Epoch {epoch+1} Val Loss: {avg_val_loss:.6f} "
                f"(Diff: {val_metrics['diff']:.4f}, KL: {val_metrics['kl']:.4f}"
            )
            if learn_sigma:
                val_log += f", VB: {val_metrics['vb']:.4f}"
            val_log += ")"
            logging.info(val_log)
            print(f"Epoch {epoch+1} Val Loss: {avg_val_loss:.6f}")

            if ema_enable:
                # Swap back to training params
                for p, orig_p in zip(denoiser.parameters(), orig_denoiser_params):
                    p.data.copy_(orig_p.data)

        # Plateau scheduler steps per-epoch with the monitored metric
        if is_plateau:
            plateau_metric = avg_val_loss if val_loader else avg_train_loss
            scheduler.step(plateau_metric)

        # Checkpointing
        if (epoch + 1) % save_interval == 0:
            ckpt_suffix = "_ddim" if learn_sigma else ""
            checkpoint_path = os.path.join(log_dir, f"denoiser_checkpoint_epoch_{epoch+1}{ckpt_suffix}.pth")
            state_dict = {
                'epoch': epoch + 1,
                'denoiser_state_dict': denoiser.state_dict(),
                'prior_state_dict': prior.state_dict(),
                'posterior_state_dict': posterior.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'vae_ckpt_path': vae_ckpt_path if 'vae_ckpt_path' in locals() else '',
                'img_enc_ckpt_path': img_enc_ckpt_path if 'img_enc_ckpt_path' in locals() else '',
            }
            state_dict['learn_sigma'] = learn_sigma
            if ema_enable:
                state_dict['ema_denoiser_params'] = [p.data.cpu() for p in ema_denoiser_params]
            torch.save(state_dict, checkpoint_path)
            logging.info(f"Saved checkpoint to {checkpoint_path}")

        # Early Stopping
        if early_stop_enable:
            current_metric = avg_val_loss if monitor_metric == 'val_loss' else avg_train_loss

            if current_metric < best_metric - min_delta:
                best_metric = current_metric
                patience_counter = 0
                state_dict = {
                    'epoch': epoch + 1,
                    'denoiser_state_dict': denoiser.state_dict(),
                    'prior_state_dict': prior.state_dict(),
                    'posterior_state_dict': posterior.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'vae_ckpt_path': vae_ckpt_path if 'vae_ckpt_path' in locals() else '',
                    'img_enc_ckpt_path': img_enc_ckpt_path if 'img_enc_ckpt_path' in locals() else '',
                }
                state_dict['learn_sigma'] = learn_sigma
                if ema_enable:
                    state_dict['ema_denoiser_params'] = [p.data.cpu() for p in ema_denoiser_params]
                best_ckpt_name = f"best_denoiser{'_ddim' if learn_sigma else ''}.pth"
                torch.save(state_dict, os.path.join(log_dir, best_ckpt_name))
                logging.info(f"New best Denoiser saved with {monitor_metric}: {best_metric:.6f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logging.info(f"Early stopping triggered after {epoch+1} epochs.")
                    print(f"Early stopping triggered. Best {monitor_metric}: {best_metric:.6f}")
                    break


if __name__ == "__main__":
    args = parse_args()
    train(args)
