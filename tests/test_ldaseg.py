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

from ldaseg.ldaseg import LDASeg, build_ldaseg_from_config
from ldaseg.script_util import create_gaussian_diffusion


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
            os.path.join(os.path.dirname(__file__), '..', 'configs')
        )
        self.vae_config = os.path.join(self.config_dir, 'vae_config.ini')
        self.img_enc_config = os.path.join(self.config_dir, 'image_encoder_config.ini')
        self.orig_denoiser_config = os.path.join(self.config_dir, 'denoiser_config.ini')

        for p in [self.vae_config, self.img_enc_config, self.orig_denoiser_config]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing config at {p}")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create temp configs for LearnSigma=True/False and LatentChannels=1/4
        import configparser
        import tempfile
        self.temp_configs = {}  # {(learn_sigma, latent_channels): (denoiser_path, vae_path)}
        img_cfg = configparser.ConfigParser()
        img_cfg.read(self.img_enc_config)
        cond_channels = img_cfg.getint("ImageEncoder", "OutChannels")
        for ls_val in [True, False]:
            for lc_val in [1, 4]:
                # Denoiser config
                d_cfg = configparser.ConfigParser()
                d_cfg.read(self.orig_denoiser_config)
                d_cfg.set("Denoiser", "LearnSigma", str(ls_val))
                d_cfg.set("Denoiser", "LatentChannels", str(lc_val))
                
                # Prior/posterior and denoiser conditioning take the image embedding
                d_cfg.set("Denoiser", "CondChannels", str(cond_channels))
                d_cfg.set("Distribution", "InputChannels", str(cond_channels))
                
                fd, d_path = tempfile.mkstemp(suffix=".ini")
                with os.fdopen(fd, 'w') as f:
                    d_cfg.write(f)
                    
                # VAE config
                v_cfg = configparser.ConfigParser()
                v_cfg.read(self.vae_config)
                v_cfg.set("Latent", "LatentChannels", str(lc_val))
                fv, v_path = tempfile.mkstemp(suffix=".ini")
                with os.fdopen(fv, 'w') as f:
                    v_cfg.write(f)
                    
                self.temp_configs[(ls_val, lc_val)] = (d_path, v_path)

    def tearDown(self):
        for d_path, v_path in self.temp_configs.values():
            if os.path.exists(d_path):
                os.remove(d_path)
            if os.path.exists(v_path):
                os.remove(v_path)



    def test_build_from_split_configs(self):
        """LDASeg.from_configs builds from 3 separate config files."""
        for (learn_sigma, latent_channels), (d_cfg_path, v_cfg_path) in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                model = LDASeg.from_configs(
                    vae_config=v_cfg_path,
                    img_enc_config=self.img_enc_config,
                    denoiser_config=d_cfg_path,
                )
                self.assertIsInstance(model, LDASeg)
                self.assertIsNotNone(model.latent_size)
                self.assertEqual(model.latent_channels, latent_channels)
                print(f"Built from split configs. latent_size={model.latent_size} (LearnSigma={learn_sigma}, LatentChannels={latent_channels})")

    def test_forward_pass(self):
        """Full forward pass produces all expected output keys and shapes."""
        for (learn_sigma, latent_channels), (d_cfg_path, v_cfg_path) in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                model = LDASeg.from_configs(
                    vae_config=v_cfg_path,
                    img_enc_config=self.img_enc_config,
                    denoiser_config=d_cfg_path,
                ).to(self.device)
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
        
                out_c = model.image_encoder.final_conv.out_channels
                self.assertEqual(output['encoded'].shape, (B, latent_channels, 16, 16))
                self.assertEqual(output['noisy_encoded'].shape, (B, latent_channels, 16, 16))
                self.assertEqual(output['decoded'].shape, (B, 2, 128, 128))
                self.assertEqual(output['img_embedding'].shape, (B, out_c, 16, 16))
                
                expected_C = (model.denoiser.latent_channels * 2) if learn_sigma else model.denoiser.latent_channels
                self.assertEqual(output['denoiser_out'].shape, (B, expected_C, 16, 16))
                self.assertEqual(output['kl_div'].shape, (B,))
                self.assertEqual(output['vae_kl_div'].shape, (B,))
                print(f"Forward pass shapes all correct (LearnSigma={learn_sigma}, LatentChannels={latent_channels})")

    def test_forward_with_diffusion_noise(self):
        """Forward pass with explicit diffusion-scheduled noise."""
        for (learn_sigma, latent_channels), (d_cfg_path, v_cfg_path) in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                model = LDASeg.from_configs(
                    vae_config=v_cfg_path,
                    img_enc_config=self.img_enc_config,
                    denoiser_config=d_cfg_path,
                ).to(self.device)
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
        
                expected_C = (model.denoiser.latent_channels * 2) if learn_sigma else model.denoiser.latent_channels
                self.assertEqual(output['denoiser_out'].shape, (B, expected_C, 16, 16))
                print(f"Forward with diffusion noise PASSED (LearnSigma={learn_sigma}, LatentChannels={latent_channels})")

    def test_training_step(self):
        """One training step: forward → loss → backward → optimizer.step()."""
        for (learn_sigma, latent_channels), (d_cfg_path, v_cfg_path) in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                model = LDASeg.from_configs(
                    vae_config=v_cfg_path,
                    img_enc_config=self.img_enc_config,
                    denoiser_config=d_cfg_path,
                ).to(self.device)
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
        
                    eps = output['denoiser_out'][:, :latent_channels, :, :] if learn_sigma else output['denoiser_out']
                    loss = (criterion_mse(eps, noise)
                            + output['kl_div'].mean()
                            + output['vae_kl_div'].mean())
                    loss.backward()
                    optimizer.step()
                    print(f"Training step loss: {loss.item():.4f} (LearnSigma={learn_sigma}, LatentChannels={latent_channels})")
                    break  # Only 1 step



    def test_metrics_computation(self):
        """Metrics computation from sampling module should work with LDASeg."""
        try:
            from ldaseg.sampling import compute_metrics_for_dataloader
        except ImportError:
            self.skipTest("sampling module not available")

        for (learn_sigma, latent_channels), (d_cfg_path, v_cfg_path) in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                model = LDASeg.from_configs(
                    vae_config=v_cfg_path,
                    img_enc_config=self.img_enc_config,
                    denoiser_config=d_cfg_path,
                ).to(self.device)
                diffusion = create_gaussian_diffusion(
                    steps=100, noise_schedule='linear', learn_sigma=learn_sigma
                )
        
                dataset = DummyDataset(length=4)
                dataloader = DataLoader(dataset, batch_size=2)
        
                metrics = compute_metrics_for_dataloader(
                    model, diffusion, dataloader, num_samples=2,
                    device=self.device, cfg_scale=3.0,
                )
        
                for key in ['GED', 'MaxDice', 'CI', 'Sensitivity', 'Agreement']:
                    self.assertIn(key, metrics, f"Missing metric: {key}")
                print(f"Metrics (LearnSigma={learn_sigma}, LatentChannels={latent_channels}): {metrics}")


if __name__ == '__main__':
    unittest.main()
