"""
Training script for Image Encoder (convolutional autoencoder).

Usage:
    python train_img_enc.py --config configs/train_img_enc_config.ini

Loss:
    Combined L1 + SSIM reconstruction loss:
    L = lambda_l1 * L1(reconstruction, image) + lambda_ssim * (1 - SSIM(reconstruction, image))

Checkpoint saves:
    - image_encoder_state_dict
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

# Local imports
from ldaseg.dataloader import LIDCDataset, parse_augmentation_config
from ldaseg.denoiser import build_image_encoder_from_config
from ldaseg.losses import CombinedL1SSIMLoss

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))


# --- Configuration Parsing ---
def parse_args():
    parser = argparse.ArgumentParser(description="Train Image Encoder")
    parser.add_argument('--config', type=str, default='configs/train_img_enc_config.ini',
                        help='Path to Image Encoder training config file')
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
            patience=config.getint('Optimizer', 'ReducePatience', fallback=10),
            min_lr=config.getfloat('Optimizer', 'MinLR', fallback=1e-6)
        )
        return sched, True
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


# --- Validation ---
def validate(image_encoder, val_loader, criterion, device):
    """Validation loop for Image Encoder autoencoder. Returns average validation loss."""
    image_encoder.eval()
    val_loss_total = 0.0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)

            embedding, reconstruction = image_encoder(images)
            loss = criterion(reconstruction, images)

            val_loss_total += loss.item()

    num_batches = len(val_loader)
    return {
        'loss': val_loss_total / num_batches,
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
        filename=os.path.join(log_dir, 'train_img_enc.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filemode='w'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)

    logging.info("Starting Image Encoder training...")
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

    # 5. Model
    img_enc_config_path = os.path.join(SCRIPT_DIR, 'configs', 'image_encoder_config.ini')
    image_encoder = build_image_encoder_from_config(img_enc_config_path)
    image_encoder = image_encoder.to(device)

    total_params = sum(p.numel() for p in image_encoder.parameters())
    logging.info(f"Image Encoder total parameters: {total_params:,}")

    # 6. Optimizer & Scheduler
    optimizer = optim.AdamW(
        image_encoder.parameters(),
        lr=train_cfg.getfloat('Optimizer', 'LearningRate'),
        weight_decay=train_cfg.getfloat('Optimizer', 'WeightDecay'),
    )
    scheduler, is_plateau = get_lr_scheduler(optimizer, train_cfg, len(train_loader))

    use_amp = train_cfg.getboolean('Training', 'MixedPrecision')
    grad_clip_norm = train_cfg.getfloat('Training', 'GradClipNorm', fallback=1.0)

    # 7. Loss — Combined L1 + SSIM reconstruction loss
    lambda_l1 = train_cfg.getfloat('Losses', 'Lambda_L1')
    lambda_ssim = train_cfg.getfloat('Losses', 'Lambda_SSIM')
    ssim_window = train_cfg.getint('Losses', 'SSIMWindowSize')
    in_channels = load_config(img_enc_config_path).getint('ImageEncoder', 'InChannels')
    criterion = CombinedL1SSIMLoss(
        lambda_l1=lambda_l1,
        lambda_ssim=lambda_ssim,
        window_size=ssim_window,
        num_channels=in_channels,
    ).to(device)
    logging.info(f"Loss: CombinedL1SSIMLoss (lambda_l1={lambda_l1}, lambda_ssim={lambda_ssim}, window={ssim_window})")

    # Verify model has decoder
    assert image_encoder.has_decoder, (
        "ImageEncoder must have a decoder for autoencoder training. "
        "Add a [Decoder] section to image_encoder_config.ini."
    )

    # 8. Training Loop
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
        image_encoder.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for i, (images, masks) in enumerate(pbar):
            images = images.to(device)  # (B, 4, H, W)

            optimizer.zero_grad()

            with autocast(enabled=use_amp, dtype=torch.bfloat16):
                # Forward: autoencoder returns (embedding, reconstruction)
                embedding, reconstruction = image_encoder(images)

                # Reconstruction loss: L1 + SSIM
                loss_total = criterion(reconstruction, images)

            # Backward
            loss_total.backward()

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(image_encoder.parameters(), max_norm=grad_clip_norm)

            optimizer.step()
            if not is_plateau:
                scheduler.step()

            epoch_loss += loss_total.item()

            pbar.set_postfix({
                'Loss': f"{loss_total.item():.4f}",
            })

            logging.info(
                "Epoch %d/%d Batch %d/%d - Loss: %.6f",
                epoch + 1, epochs, i + 1, num_train_batches,
                loss_total.item(),
            )

        avg_train_loss = epoch_loss / len(train_loader)
        logging.info(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.6f}")

        # Validation
        avg_val_loss = float('inf')
        if val_loader:
            val_metrics = validate(image_encoder, val_loader, criterion, device)
            avg_val_loss = val_metrics['loss']
            logging.info(f"Epoch {epoch+1} Val Loss: {avg_val_loss:.6f}")
            print(f"Epoch {epoch+1} Val Loss: {avg_val_loss:.6f}")

        # Plateau scheduler steps per-epoch with the monitored metric
        if is_plateau:
            plateau_metric = avg_val_loss if val_loader else avg_train_loss
            scheduler.step(plateau_metric)

        # Checkpointing
        if (epoch + 1) % save_interval == 0:
            checkpoint_path = os.path.join(log_dir, f"img_enc_checkpoint_epoch_{epoch+1}.pth")
            # Encoder-only state dict: filter out decoder parameters (dec_*)
            enc_only_sd = {k: v for k, v in image_encoder.state_dict().items()
                          if not k.startswith('dec_')}
            state_dict = {
                'epoch': epoch + 1,
                'image_encoder_state_dict': image_encoder.state_dict(),
                'encoder_only_state_dict': enc_only_sd,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_train_loss,
                'val_loss': avg_val_loss,
            }
            torch.save(state_dict, checkpoint_path)
            logging.info(f"Saved checkpoint to {checkpoint_path}")

        # Early Stopping
        if early_stop_enable:
            current_metric = avg_val_loss if monitor_metric == 'val_loss' else avg_train_loss

            if current_metric < best_metric - min_delta:
                best_metric = current_metric
                patience_counter = 0
                enc_only_sd = {k: v for k, v in image_encoder.state_dict().items()
                               if not k.startswith('dec_')}
                state_dict = {
                    'epoch': epoch + 1,
                    'image_encoder_state_dict': image_encoder.state_dict(),
                    'encoder_only_state_dict': enc_only_sd,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                }
                torch.save(state_dict, os.path.join(log_dir, "best_img_enc.pth"))
                logging.info(f"New best Image Encoder saved with {monitor_metric}: {best_metric:.6f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logging.info(f"Early stopping triggered after {epoch+1} epochs.")
                    print(f"Early stopping triggered. Best {monitor_metric}: {best_metric:.6f}")
                    break


if __name__ == "__main__":
    args = parse_args()
    train(args)
