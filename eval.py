# Author: Dung Dinh Tran - dung20042911@gmail.com

"""
Evaluate a trained LDASeg model on the LIDC test split (GED, MaxDice, CI, ...).

Usage:
    python eval.py --config configs/eval_config.ini

Relative paths in the config are resolved against the config file's directory.
"""

import os
import argparse
import configparser
import torch
from torch.utils.data import DataLoader
import time

from ldaseg.dataloader import LIDCDataset
from ldaseg.ldaseg import LDASeg
from ldaseg.sampling import compute_metrics_for_dataloader
from ldaseg.script_util import create_gaussian_diffusion

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LDASeg model")
    parser.add_argument('--config', type=str, default='configs/eval_config.ini', help='Path to evaluation config file')
    return parser.parse_args()

def load_config(config_path):
    config = configparser.ConfigParser()
    config.read(config_path)
    return config

def resolve_path(path, base_dir):
    """Resolve ``path`` relative to ``base_dir`` unless it is empty or absolute."""
    if not path or os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(base_dir, path))

def main():
    args = parse_args()
    eval_cfg = load_config(args.config)
    config_dir = os.path.dirname(os.path.abspath(args.config))
    
    # 1. Setup Device
    device_name = eval_cfg.get('Device', 'Device', fallback='cpu')
    device = torch.device(device_name)
    print(f"Using device: {device}")
    
    # 2. Setup Checkpoints & Configs
    def cfg_path(section, key, fallback=None):
        return resolve_path(eval_cfg.get(section, key, fallback=fallback).strip(), config_dir)

    denoiser_ckpt_path = cfg_path('Model', 'CheckpointPath')
    vae_ckpt_path = cfg_path('Model', 'VAECheckpointPath', fallback='')
    img_enc_ckpt_path = cfg_path('Model', 'ImageEncoderCheckpointPath', fallback='')

    vae_cfg_path = cfg_path('Model', 'VAEConfigPath')
    img_enc_cfg_path = cfg_path('Model', 'ImageEncoderConfigPath')
    den_cfg_path = cfg_path('Model', 'DenoiserConfigPath')
    
    # Try to load denoiser checkpoint to check for embedded paths
    denoiser_ckpt = None
    if os.path.exists(denoiser_ckpt_path):
        print(f"Loading denoiser checkpoint from {denoiser_ckpt_path}...")
        denoiser_ckpt = torch.load(denoiser_ckpt_path, map_location=device, weights_only=True)
        if not vae_ckpt_path and 'vae_ckpt_path' in denoiser_ckpt and denoiser_ckpt['vae_ckpt_path']:
            vae_ckpt_path = denoiser_ckpt['vae_ckpt_path']
        if not img_enc_ckpt_path and 'img_enc_ckpt_path' in denoiser_ckpt and denoiser_ckpt['img_enc_ckpt_path']:
            img_enc_ckpt_path = denoiser_ckpt['img_enc_ckpt_path']
    else:
        print(f"Warning: Denoiser checkpoint not found at {denoiser_ckpt_path}. Evaluating untrained model.")
        
    # 3. Build Model
    print("Building LDASeg model from component configurations...")
    try:
        model = LDASeg.from_configs(
            vae_config=vae_cfg_path,
            img_enc_config=img_enc_cfg_path,
            denoiser_config=den_cfg_path,
            vae_checkpoint=vae_ckpt_path if vae_ckpt_path else None,
            img_enc_checkpoint=img_enc_ckpt_path if img_enc_ckpt_path else None,
        )
    except Exception as e:
        print(f"Error building model: {e}")
        return

    # Load Denoiser + Prior + Posterior explicit weights
    if denoiser_ckpt is not None:
        if 'denoiser_state_dict' in denoiser_ckpt:
            model.denoiser.load_state_dict(denoiser_ckpt['denoiser_state_dict'])
        if 'prior_state_dict' in denoiser_ckpt:
            model.prior.load_state_dict(denoiser_ckpt['prior_state_dict'])
        if 'posterior_state_dict' in denoiser_ckpt:
            model.posterior.load_state_dict(denoiser_ckpt['posterior_state_dict'])
        
    model = model.to(device)
    model.eval()
    
    # 4. Setup Diffusion
    denoiser_cfg = load_config(den_cfg_path)
    diffusion_steps = denoiser_cfg.getint('NoiseScheduler', 'Timesteps', fallback=1000)
    noise_schedule = denoiser_cfg.get('NoiseScheduler', 'Scheduler', fallback='linear')
    
    print(f"Creating diffusion process (Steps: {diffusion_steps}, Schedule: {noise_schedule})...")
    diffusion = create_gaussian_diffusion(steps=diffusion_steps, noise_schedule=noise_schedule)
    
    # 5. Setup DataLoader
    data_dir = cfg_path('Data', 'DatasetDir')
    img_size = eval_cfg.getint('Data', 'ImageSize')
    batch_size = eval_cfg.getint('Data', 'BatchSize')
    num_workers = eval_cfg.getint('Data', 'NumWorkers')
    
    print(f"Loading dataset from {data_dir}...")
    dataset = LIDCDataset(data_dir, test_flag=True)  # Returns (image, all_labels, path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    # 6. Compute Metrics
    num_samples = eval_cfg.getint('Evaluation', 'NumSamples')
    sampler = eval_cfg.get('Evaluation', 'Sampler', fallback='DDIM').strip().upper()
    if sampler not in ('DDPM', 'DDIM'):
        raise ValueError(f"Unknown Sampler '{sampler}' (expected DDPM or DDIM)")
    use_ddim = sampler == 'DDIM'
    sampling_steps = eval_cfg.getint('Evaluation', 'SamplingSteps', fallback=0)
    eta = eval_cfg.getfloat('Evaluation', 'Eta', fallback=0.0)
    cfg_scale = eval_cfg.getfloat('Evaluation', 'CFGScale', fallback=1.0)
    steps_str = sampling_steps if sampling_steps else diffusion.num_timesteps
    print(f"Starting evaluation (Samples per image: {num_samples}, Sampler: {sampler}, "
          f"Steps: {steps_str}, CFG scale: {cfg_scale})...")
    
    start_time = time.perf_counter()
    metrics = compute_metrics_for_dataloader(
        model, 
        diffusion, 
        dataloader, 
        num_samples=num_samples, 
        device=device,
        use_ddim=use_ddim,
        cfg_scale=cfg_scale,
        sampling_steps=sampling_steps,
        eta=eta,
    )
    
    end_time = time.perf_counter()
    
    # 7. Print Results
    print("\n--- Evaluation Results ---")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    
    # Optional: Save results to a file
    output_dir = cfg_path('Evaluation', 'OutputDir', fallback=os.path.dirname(denoiser_ckpt_path) or '.')
    os.makedirs(output_dir, exist_ok=True)
    results_filename = f'eval_results_{sampler.lower()}_{steps_str}steps.txt'
    results_path = os.path.join(output_dir, results_filename)
    with open(results_path, 'w') as f:
        f.write("Evaluation Results:\n")
        for name, value in metrics.items():
            f.write(f"{name}: {value:.4f}\n")
        f.write(f"Time taken: {end_time - start_time:.2f} seconds")
    print(f"Results saved to {results_path}")

if __name__ == "__main__":
    main()
