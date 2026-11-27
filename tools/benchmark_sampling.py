"""
Smoke test and wall-clock benchmark for LDASeg sampling.

Builds LDASeg from the configs in ``configs/`` (random weights unless a
denoiser checkpoint is given), then times ``sample_segmentation`` on a random
batch.

Usage:
    python tools/benchmark_sampling.py --device cuda --batch-size 4 --repeats 3
    python tools/benchmark_sampling.py --device cuda --sampler DDIM --steps 50
"""

import argparse
import configparser
import os
import sys
import time

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from ldaseg.ldaseg import LDASeg
from ldaseg.sampling import sample_segmentation
from ldaseg.script_util import create_gaussian_diffusion

CONFIG_DIR = os.path.join(REPO_ROOT, "configs")


def main():
    parser = argparse.ArgumentParser(description="Benchmark LDASeg sampling speed.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--sampler", choices=["DDPM", "DDIM"], default="DDPM")
    parser.add_argument("--steps", type=int, default=0, help="Denoising steps (0 = all timesteps)")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM eta")
    parser.add_argument("--checkpoint", default=None, help="Optional denoiser checkpoint (.pth)")
    args = parser.parse_args()

    den_cfg_path = os.path.join(CONFIG_DIR, "denoiser_config.ini")
    model = LDASeg.from_configs(
        os.path.join(CONFIG_DIR, "vae_config.ini"),
        os.path.join(CONFIG_DIR, "image_encoder_config.ini"),
        den_cfg_path,
    )
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.denoiser.load_state_dict(ckpt["denoiser_state_dict"])
    model = model.to(args.device).eval()

    den_cfg = configparser.ConfigParser()
    den_cfg.read(den_cfg_path)
    steps = den_cfg.getint("NoiseScheduler", "Timesteps", fallback=1000)
    schedule = den_cfg.get("NoiseScheduler", "Scheduler", fallback="linear")
    diffusion = create_gaussian_diffusion(steps=steps, noise_schedule=schedule)

    image = torch.randn(args.batch_size, 4, args.image_size, args.image_size)
    steps = args.steps or diffusion.num_timesteps
    print(f"Device: {args.device} | batch: {args.batch_size} | sampler: {args.sampler} | steps: {steps}")

    for r in range(args.repeats):
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        pred = sample_segmentation(model, diffusion, image, num_samples=1, device=args.device,
                                   cfg_scale=args.cfg_scale, use_ddim=args.sampler == "DDIM",
                                   sampling_steps=args.steps, eta=args.eta)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(f"[{r + 1}/{args.repeats}] {elapsed:.2f}s total, "
              f"{elapsed / args.batch_size:.3f}s per image, output {tuple(pred.shape)}")


if __name__ == "__main__":
    main()
