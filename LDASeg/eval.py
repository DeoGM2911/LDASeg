# Author: Dung Dinh Tran - dung20042911@gmail.com

"""
Evaluation script for LDSeg.

Usage:
    python eval.py --config eval.ini
"""

import os
import argparse
import configparser
import torch
from torch.utils.data import DataLoader
import sys
import time

from dataloader import LIDCDataset
from LDASeg import LDASeg
from sampling import compute_metrics_for_dataloader
from script_util import create_gaussian_diffusion

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LDSeg model")
    parser.add_argument('--config', type=str, default='config/eval.ini', help='Path to evaluation config file')
    return parser.parse_args()

def load_config(config_path):
    config = configparser.ConfigParser()
    config.read(config_path)
    return config

def main():
    args = parse_args()
    eval_cfg = load_config(args.config)
    
    # 1. Setup Device
    device_name = eval_cfg.get('Device', 'Device', fallback='cpu')
    device = torch.device(device_name)
    print(f"Using device: {device}")
    
    # 2. Setup Checkpoints & Configs
    denoiser_ckpt_path = eval_cfg.get('Model', 'CheckpointPath')
    vae_ckpt_path = eval_cfg.get('Model', 'VAECheckpointPath', fallback='').strip()
    img_enc_ckpt_path = eval_cfg.get('Model', 'ImageEncoderCheckpointPath', fallback='').strip()

    vae_cfg_path = eval_cfg.get('Model', 'VAEConfigPath')
    img_enc_cfg_path = eval_cfg.get('Model', 'ImageEncoderConfigPath')
    den_cfg_path = eval_cfg.get('Model', 'DenoiserConfigPath')
    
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
    data_dir = eval_cfg.get('Data', 'DatasetDir')
    img_size = eval_cfg.getint('Data', 'ImageSize')
    batch_size = eval_cfg.getint('Data', 'BatchSize')
    num_workers = eval_cfg.getint('Data', 'NumWorkers')
    
    print(f"Loading dataset from {data_dir}...")
    dataset = LIDCDataset(data_dir, test_flag=True)  # Returns (image, all_labels, path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    # 6. Compute Metrics
    num_samples = eval_cfg.getint('Evaluation', 'NumSamples')
    sampler = eval_cfg.get('Evaluation', 'Sampler', fallback='DDIM').strip().upper()
    use_ddim = sampler == 'DDIM'
    print(f"Starting evaluation (Samples per image: {num_samples}, Sampler: {sampler})...")
    
    start_time = time.perf_counter()
    metrics = compute_metrics_for_dataloader(
        model, 
        diffusion, 
        dataloader, 
        num_samples=num_samples, 
        device=device,
        use_ddim=use_ddim
    )
    
    end_time = time.perf_counter()
    
    # 7. Print Results
    print("\n--- Evaluation Results ---")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
        print(f"Time taken: {end_time - start_time:.2f} seconds")
    
    # Optional: Save results to a file
    output_dir = eval_cfg.get('Evaluation', 'OutputDir', fallback=os.path.dirname(denoiser_ckpt_path) or '.')
    os.makedirs(output_dir, exist_ok=True)
    results_filename = f'eval_results_{sampler.lower()}.txt'
    results_path = os.path.join(output_dir, results_filename)
    with open(results_path, 'w') as f:
        f.write("Evaluation Results:\n")
        for name, value in metrics.items():
            f.write(f"{name}: {value:.4f}\n")
        f.write(f"Time taken: {end_time - start_time:.2f} seconds")
    print(f"Results saved to {results_path}")

if __name__ == "__main__":
    main()
