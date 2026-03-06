"""
Test suite for the combined LDASeg pipeline.

Tests:
1. Build LDASeg from full model_config.ini (backward-compatible)
2. Build LDASeg from split configs (from_configs)
3. Full forward pass through LDASeg
4. Output shapes and keys verification
5. Training step (forward + backward + optimizer step)
6. Sampling compatibility (if sampling module available)
"""
import unittest
import os
import sys
import shutil
import tempfile
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from LDASeg import LDASeg, build_ldaseg_from_config
from script_util import create_gaussian_diffusion


class DummyDataset(Dataset):
    """Dummy dataset mimicking LIDC format with 4 annotator masks."""

    def __init__(self, length=4):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        image = torch.randn(4, 128, 128)
        all_masks = torch.randint(0, 2, (4, 1, 128, 128)).float()
        return image, all_masks, f"dummy_sample_{idx}"


class TestLDASeg(unittest.TestCase):
    """Test the combined LDASeg pipeline."""

    def setUp(self):
        self.config_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'config')
        )
        self.full_config = os.path.join(self.config_dir, 'model_config.ini')
        self.vae_config = os.path.join(self.config_dir, 'vae_config.ini')
        self.img_enc_config = os.path.join(self.config_dir, 'image_encoder_config.ini')
        self.denoiser_config = os.path.join(self.config_dir, 'denoiser_config.ini')

        for p in [self.full_config, self.vae_config, self.img_enc_config, self.denoiser_config]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing config at {p}")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_build_from_full_config(self):
        """LDASeg.from_full_config builds successfully."""
        model = LDASeg.from_full_config(self.full_config)
        self.assertIsInstance(model, LDASeg)
        self.assertIsNotNone(model.latent_size)
        print(f"Built from full config. latent_size={model.latent_size}")

    def test_build_ldaseg_from_config_alias(self):
        """build_ldaseg_from_config is a working alias."""
        model = build_ldaseg_from_config(self.full_config)
        self.assertIsInstance(model, LDASeg)

    def test_build_from_split_configs(self):
        """LDASeg.from_configs builds from 3 separate config files."""
        model = LDASeg.from_configs(
            vae_config=self.vae_config,
            img_enc_config=self.img_enc_config,
            denoiser_config=self.denoiser_config,
        )
        self.assertIsInstance(model, LDASeg)
        self.assertIsNotNone(model.latent_size)
        print(f"Built from split configs. latent_size={model.latent_size}")

    def test_forward_pass(self):
        """Full forward pass produces all expected output keys and shapes."""
        model = LDASeg.from_full_config(self.full_config).to(self.device)
        model.eval()

        B = 2
        image = torch.randn(B, 4, 128, 128, device=self.device)
        mask = torch.randint(0, 2, (B, 1, 128, 128), dtype=torch.float32, device=self.device)
        t = torch.randint(0, 1000, (B,), device=self.device).long()

        with torch.no_grad():
            output = model(image, mask, t)

        expected_keys = [
            'encoded', 'noisy_encoded', 'decoded', 'img_embedding',
            'denoiser_out', 'prior_dist', 'posterior_dist', 'kl_div', 'vae_kl_div',
        ]
        for key in expected_keys:
            self.assertIn(key, output, f"Missing output key: {key}")

        self.assertEqual(output['encoded'].shape, (B, 1, 16, 16))
        self.assertEqual(output['noisy_encoded'].shape, (B, 1, 16, 16))
        self.assertEqual(output['decoded'].shape, (B, 2, 128, 128))
        self.assertEqual(output['img_embedding'].shape, (B, 1, 16, 16))
        self.assertEqual(output['denoiser_out'].shape, (B, 1, 16, 16))
        self.assertEqual(output['kl_div'].shape, (B,))
        self.assertEqual(output['vae_kl_div'].shape, (B,))
        print("Forward pass shapes all correct")

    def test_forward_with_diffusion_noise(self):
        """Forward pass with explicit diffusion-scheduled noise."""
        model = LDASeg.from_full_config(self.full_config).to(self.device)
        diffusion = create_gaussian_diffusion(steps=100, noise_schedule='linear')
        model.eval()

        B = 1
        image = torch.randn(B, 4, 128, 128, device=self.device)
        mask = torch.randint(0, 2, (B, 1, 128, 128), dtype=torch.float32, device=self.device)
        t = torch.tensor([10], device=self.device).long()

        with torch.no_grad():
            clean_encoded, _, _ = model.label_encoder(mask)
            noise = torch.randn_like(clean_encoded)
            noisy_encoded = diffusion.q_sample(clean_encoded, t, noise=noise)
            output = model(image, mask, t, noisy_encoded=noisy_encoded)

        self.assertEqual(output['denoiser_out'].shape, (B, 1, 16, 16))
        print("Forward with diffusion noise PASSED")

    def test_training_step(self):
        """One training step: forward → loss → backward → optimizer.step()."""
        model = LDASeg.from_full_config(self.full_config).to(self.device)
        diffusion = create_gaussian_diffusion(steps=100, noise_schedule='linear')

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion_mse = torch.nn.MSELoss()

        dataset = DummyDataset(length=2)
        dataloader = DataLoader(dataset, batch_size=2)

        model.train()
        for images, all_masks, _paths in dataloader:
            images = images.to(self.device)
            masks = all_masks[:, 0].to(self.device)  # First annotator

            optimizer.zero_grad()
            t = torch.randint(0, 100, (images.shape[0],), device=self.device).long()

            clean_encoded, _, _ = model.label_encoder(masks)
            noise = torch.randn_like(clean_encoded)
            noisy_encoded = diffusion.q_sample(clean_encoded, t, noise=noise)

            output = model(images, masks, t, noisy_encoded=noisy_encoded)

            loss = (criterion_mse(output['denoiser_out'], noise)
                    + output['kl_div'].mean()
                    + output['vae_kl_div'].mean())
            loss.backward()
            optimizer.step()
            print(f"Training step loss: {loss.item():.4f}")
            break  # Only 1 step

    def test_split_vs_full_config_equivalence(self):
        """Models built from split configs should have same architecture as full config."""
        model_full = LDASeg.from_full_config(self.full_config)
        model_split = LDASeg.from_configs(
            vae_config=self.vae_config,
            img_enc_config=self.img_enc_config,
            denoiser_config=self.denoiser_config,
        )

        # Compare parameter counts
        full_params = sum(p.numel() for p in model_full.parameters())
        split_params = sum(p.numel() for p in model_split.parameters())

        self.assertEqual(full_params, split_params,
                         f"Parameter counts differ: full={full_params}, split={split_params}")
        print(f"Both models have {full_params} parameters")

    def test_metrics_computation(self):
        """Metrics computation from sampling module should work with LDASeg."""
        try:
            from sampling import compute_metrics_for_dataloader
        except ImportError:
            self.skipTest("sampling module not available")

        model = LDASeg.from_full_config(self.full_config).to(self.device)
        diffusion = create_gaussian_diffusion(steps=100, noise_schedule='linear')

        dataset = DummyDataset(length=4)
        dataloader = DataLoader(dataset, batch_size=2)

        metrics = compute_metrics_for_dataloader(
            model, diffusion, dataloader, num_samples=2,
            device=self.device, cfg_scale=3.0,
        )

        for key in ['GED', 'MaxDice', 'CI', 'Sensitivity', 'Agreement']:
            self.assertIn(key, metrics, f"Missing metric: {key}")
        print(f"Metrics: {metrics}")


if __name__ == '__main__':
    unittest.main()
