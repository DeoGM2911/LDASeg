"""
Training script for Label VAE (LabelEncoder + LabelDecoder).

Usage:
    python train_vae.py --config configs/train_vae_config.ini

Loss:
    L_total = Lambda_CE * L_CE + Gamma_Dice * L_Dice + Lambda_VAE_KL * L_VAE_KL

Checkpoint saves:
    - label_encoder_state_dict
    - label_decoder_state_dict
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
from ldaseg.label_vae import build_label_vae_from_config

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))


# --- Configuration Parsing ---
def parse_args():
    parser = argparse.ArgumentParser(description="Train Label VAE (Encoder + Decoder)")
    parser.add_argument('--config', type=str, default='configs/train_vae_config.ini',
                        help='Path to VAE training config file')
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


# --- Loss Functions ---
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, input, target):
        # input: (B, C, H, W) logits
        # target: (B, 1, H, W) integer labels
        input = torch.softmax(input, dim=1)

        num_classes = input.shape[1]
        target_one_hot = torch.eye(num_classes, device=input.device)[target.squeeze(1).long()]
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()

        intersection = (input * target_one_hot).sum(dim=(2, 3))
        union = input.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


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
def validate(label_encoder, label_decoder, val_loader, criterion_ce, criterion_dice, losses_cfg, device):
    """Validation loop for VAE. Returns average validation losses."""
    label_encoder.eval()
    label_decoder.eval()

    val_loss_total = 0.0
    val_recon_total = 0.0
    val_vae_kl_total = 0.0

    lambda_ce = losses_cfg.getfloat('Lambda_CE')
    gamma_dice = losses_cfg.getfloat('Gamma_Dice')
    lambda_vae_kl = losses_cfg.getfloat('Lambda_VAE_KL')

    with torch.no_grad():
        for images, masks in val_loader:
            masks = masks.to(device)

            # Forward: encode → decode
            encoded, mu, logvar = label_encoder(masks)
            decoded = label_decoder(encoded)

            # Losses
            loss_ce = criterion_ce(decoded, masks.squeeze(1).long())
            loss_dice = criterion_dice(decoded, masks)
            loss_recon = lambda_ce * loss_ce + gamma_dice * loss_dice

            vae_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=[1, 2, 3])
            loss_vae_kl = vae_kl.mean()

            loss_total = loss_recon + lambda_vae_kl * loss_vae_kl

            val_loss_total += loss_total.item()
            val_recon_total += loss_recon.item()
            val_vae_kl_total += loss_vae_kl.item()

    num_batches = len(val_loader)
    return {
        'loss': val_loss_total / num_batches,
        'recon': val_recon_total / num_batches,
        'vae_kl': val_vae_kl_total / num_batches,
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
        filename=os.path.join(log_dir, 'train_vae.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filemode='w'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)

    logging.info("Starting VAE training...")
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
    vae_config_path = os.path.join(SCRIPT_DIR, 'configs', 'vae_config.ini')
    label_encoder, label_decoder = build_label_vae_from_config(vae_config_path)
    label_encoder = label_encoder.to(device)
    label_decoder = label_decoder.to(device)

    total_params = sum(p.numel() for p in label_encoder.parameters()) + \
                   sum(p.numel() for p in label_decoder.parameters())
    logging.info(f"VAE total parameters: {total_params:,}")

    # 6. Optimizer & Scheduler
    vae_params = list(label_encoder.parameters()) + list(label_decoder.parameters())
    optimizer = optim.AdamW(
        vae_params,
        lr=train_cfg.getfloat('Optimizer', 'LearningRate'),
        weight_decay=train_cfg.getfloat('Optimizer', 'WeightDecay'),
    )
    scheduler, is_plateau = get_lr_scheduler(optimizer, train_cfg, len(train_loader))

    use_amp = train_cfg.getboolean('Training', 'MixedPrecision')
    grad_clip_norm = train_cfg.getfloat('Training', 'GradClipNorm', fallback=1.0)

    # 7. Losses
    criterion_ce = nn.CrossEntropyLoss()
    criterion_dice = DiceLoss()

    lambda_ce = train_cfg.getfloat('Losses', 'Lambda_CE')
    gamma_dice = train_cfg.getfloat('Losses', 'Gamma_Dice')
    lambda_vae_kl = train_cfg.getfloat('Losses', 'Lambda_VAE_KL')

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
        label_encoder.train()
        label_decoder.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for i, (images, masks) in enumerate(pbar):
            masks = masks.to(device)  # (B, 1, H, W)

            optimizer.zero_grad()

            with autocast(enabled=use_amp, dtype=torch.bfloat16):
                # Forward: encode → decode
                encoded, mu, logvar = label_encoder(masks)
                decoded = label_decoder(encoded)

                # Losses
                loss_ce = criterion_ce(decoded, masks.squeeze(1).long())
                loss_dice = criterion_dice(decoded, masks)
                loss_recon = lambda_ce * loss_ce + gamma_dice * loss_dice

                vae_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=[1, 2, 3])
                loss_vae_kl = vae_kl.mean()

                loss_total = loss_recon + lambda_vae_kl * loss_vae_kl

            # Backward
            loss_total.backward()

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(vae_params, max_norm=grad_clip_norm)

            optimizer.step()
            if not is_plateau:
                scheduler.step()

            epoch_loss += loss_total.item()

            pbar.set_postfix({
                'Loss': f"{loss_total.item():.4f}",
                'Recon': f"{loss_recon.item():.4f}",
                'VaeKL': f"{loss_vae_kl.item():.4f}",
            })

            logging.info(
                "Epoch %d/%d Batch %d/%d - Loss: %.6f (Recon: %.6f, CE: %.6f, Dice: %.6f, VaeKL: %.6f)",
                epoch + 1, epochs, i + 1, num_train_batches,
                loss_total.item(), loss_recon.item(), loss_ce.item(), loss_dice.item(),
                loss_vae_kl.item(),
            )

        avg_train_loss = epoch_loss / len(train_loader)
        logging.info(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.6f}")

        # Validation
        avg_val_loss = float('inf')
        if val_loader:
            val_metrics = validate(label_encoder, label_decoder, val_loader,
                                   criterion_ce, criterion_dice, train_cfg['Losses'], device)
            avg_val_loss = val_metrics['loss']
            logging.info(
                f"Epoch {epoch+1} Val Loss: {avg_val_loss:.6f} "
                f"(Recon: {val_metrics['recon']:.4f}, VaeKL: {val_metrics['vae_kl']:.4f})"
            )
            print(f"Epoch {epoch+1} Val Loss: {avg_val_loss:.6f}")

        # Plateau scheduler steps per-epoch with the monitored metric
        if is_plateau:
            plateau_metric = avg_val_loss if val_loader else avg_train_loss
            scheduler.step(plateau_metric)

        # Checkpointing
        if (epoch + 1) % save_interval == 0:
            checkpoint_path = os.path.join(log_dir, f"vae_checkpoint_epoch_{epoch+1}.pth")
            state_dict = {
                'epoch': epoch + 1,
                'label_encoder_state_dict': label_encoder.state_dict(),
                'label_decoder_state_dict': label_decoder.state_dict(),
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
                # Save best model
                state_dict = {
                    'epoch': epoch + 1,
                    'label_encoder_state_dict': label_encoder.state_dict(),
                    'label_decoder_state_dict': label_decoder.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                }
                torch.save(state_dict, os.path.join(log_dir, "best_vae.pth"))
                logging.info(f"New best VAE saved with {monitor_metric}: {best_metric:.6f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logging.info(f"Early stopping triggered after {epoch+1} epochs.")
                    print(f"Early stopping triggered. Best {monitor_metric}: {best_metric:.6f}")
                    break


if __name__ == "__main__":
    args = parse_args()
    train(args)
