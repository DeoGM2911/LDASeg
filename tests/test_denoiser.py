"""
Test suite for denoiser module.

Tests:
1. Build Denoiser + prior/posterior from denoiser_config.ini
2. Build ImageEncoder from image_encoder_config.ini
3. Denoiser forward pass (noisy latent + conditioning → predicted noise)
4. AxisAlignedConvGaussian prior/posterior forward pass → distribution
5. ImageEncoder forward pass (image → conditioning embedding)
6. Gradient flow through denoiser
"""
import unittest
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ldaseg.denoiser import (
    build_denoiser_from_config,
    build_image_encoder_from_config,
    AxisAlignedConvGaussian,
    DistEncoder,
)
from ldaseg.model import Denoiser, ImageEncoder


class TestDenoiser(unittest.TestCase):
    """Test the Denoiser, prior/posterior, and ImageEncoder from split configs."""

    def setUp(self):
        self.config_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'configs')
        )
        self.orig_denoiser_config = os.path.join(self.config_dir, 'denoiser_config.ini')
        self.img_enc_config = os.path.join(self.config_dir, 'image_encoder_config.ini')
        
        for p in [self.orig_denoiser_config, self.img_enc_config]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing config at {p}")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create temp configs for LearnSigma=True/False and LatentChannels=1/4
        import configparser
        import tempfile
        self.temp_configs = {} # (listen_sigma, latent_channels) -> path
        for ls_val in [True, False]:
            for lc_val in [1, 4]:
                cfg = configparser.ConfigParser()
                cfg.read(self.orig_denoiser_config)
                cfg.set("Denoiser", "LearnSigma", str(ls_val))
                cfg.set("Denoiser", "LatentChannels", str(lc_val))
                cfg.set("Distribution", "InputChannels", str(16)) # Image encoder output
                fd, path = tempfile.mkstemp(suffix=".ini")
                with os.fdopen(fd, 'w') as f:
                    cfg.write(f)
                self.temp_configs[(ls_val, lc_val)] = path

    def tearDown(self):
        for path in self.temp_configs.values():
            if os.path.exists(path):
                os.remove(path)

    def test_build_denoiser_from_config(self):
        """build_denoiser_from_config returns (Denoiser, prior, posterior)."""
        for (learn_sigma, latent_channels), cfg_path in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                denoiser, prior, posterior = build_denoiser_from_config(cfg_path)
        
                self.assertIsInstance(denoiser, Denoiser)
                self.assertIsInstance(prior, AxisAlignedConvGaussian)
                self.assertIsInstance(posterior, AxisAlignedConvGaussian)
                print(f"build_denoiser_from_config types OK (LearnSigma={learn_sigma}, LatentChannels={latent_channels})")

    def test_build_image_encoder_from_config(self):
        """build_image_encoder_from_config returns an ImageEncoder."""
        image_encoder = build_image_encoder_from_config(self.img_enc_config)
        self.assertIsInstance(image_encoder, ImageEncoder)
        print("build_image_encoder_from_config type OK")

    def test_denoiser_forward(self):
        """Denoiser: (B, latent_channels, 16, 16) + cond + timestep → (B, C, 16, 16)."""
        for (learn_sigma, latent_channels), cfg_path in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                denoiser, _, _ = build_denoiser_from_config(cfg_path)
                denoiser = denoiser.to(self.device)
        
                B = 2
                z = torch.randn(B, latent_channels, 16, 16, device=self.device)
                cond = torch.randn(B, denoiser.cond_channels, 16, 16, device=self.device)
                t = torch.randint(0, 1000, (B,), device=self.device).long()
        
                with torch.no_grad():
                    out = denoiser(z, cond, t)
        
                expected_C = (denoiser.latent_channels * 2) if learn_sigma else denoiser.latent_channels
                self.assertEqual(out.shape, (B, expected_C, 16, 16))
                print(f"Denoiser output shape: {out.shape} (LearnSigma={learn_sigma}, LatentChannels={latent_channels})")

    def test_image_encoder_forward(self):
        """ImageEncoder: (B, 4, 128, 128) → encode → (B, 1, 16, 16)."""
        image_encoder = build_image_encoder_from_config(self.img_enc_config)
        image_encoder = image_encoder.to(self.device)

        B = 2
        image = torch.randn(B, 4, 128, 128, device=self.device)

        with torch.no_grad():
            embedding = image_encoder.encode(image)

        out_c = image_encoder.final_conv.out_channels
        self.assertEqual(embedding.shape, (B, out_c, 16, 16))
        print(f"ImageEncoder encode() output shape: {embedding.shape}")

        # If the config includes a decoder, also test the full autoencoder forward
        if image_encoder.has_decoder:
            with torch.no_grad():
                emb, recon = image_encoder(image)
            self.assertEqual(emb.shape, (B, out_c, 16, 16))
            self.assertEqual(recon.shape, (B, 4, 128, 128))
            print(f"ImageEncoder autoencoder: embedding={emb.shape}, reconstruction={recon.shape}")

    def test_prior_posterior_forward(self):
        """AxisAlignedConvGaussian returns a distribution with correct shapes."""
        for (learn_sigma, latent_channels), cfg_path in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                _, prior, posterior = build_denoiser_from_config(cfg_path)
                prior = prior.to(self.device)
                posterior = posterior.to(self.device)
        
                B = 2
                in_c = prior.input_channels
                img_emb = torch.randn(B, in_c, 16, 16, device=self.device)
                # noisy_encoded is from the LabelEncoder, which now matches latent_channels
                noisy_encoded = torch.randn(B, latent_channels, 16, 16, device=self.device)
        
                with torch.no_grad():
                    prior_dist = prior(img_emb, noisy_encoded)
                    posterior_dist = posterior(img_emb, noisy_encoded)
        
                self.assertEqual(prior_dist.batch_shape, torch.Size([B]))
                self.assertEqual(posterior_dist.batch_shape, torch.Size([B]))
                print(f"Prior batch_shape={prior_dist.batch_shape}, event_shape={prior_dist.event_shape}")
                print(f"Posterior batch_shape={posterior_dist.batch_shape}, event_shape={posterior_dist.event_shape}")

    def test_kl_divergence(self):
        """KL(posterior || prior) should be computable and non-negative."""
        from torch.distributions import kl as kl_mod

        for (learn_sigma, latent_channels), cfg_path in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                _, prior, posterior = build_denoiser_from_config(cfg_path)
                prior = prior.to(self.device)
                posterior = posterior.to(self.device)
        
                B = 2
                in_c = prior.input_channels
                x1 = torch.randn(B, in_c, 16, 16, device=self.device) # img_emb
                x2 = torch.randn(B, latent_channels, 16, 16, device=self.device)   # noisy_encoded
        
                with torch.no_grad():
                    prior_dist = prior(x1, x2)
                    posterior_dist = posterior(x1, x2)
                    kl_val = kl_mod.kl_divergence(posterior_dist, prior_dist)
        
                self.assertEqual(kl_val.shape, torch.Size([B]))
                self.assertTrue((kl_val >= 0).all(), "KL divergence should be non-negative")
                print(f"KL divergence (LearnSigma={learn_sigma}, LatentChannels={latent_channels}): {kl_val.tolist()}")

    def test_denoiser_gradient_flow(self):
        """Gradients should flow through the denoiser."""
        for (learn_sigma, latent_channels), cfg_path in self.temp_configs.items():
            with self.subTest(learn_sigma=learn_sigma, latent_channels=latent_channels):
                denoiser, _, _ = build_denoiser_from_config(cfg_path)
                denoiser = denoiser.to(self.device)
        
                z = torch.randn(1, latent_channels, 16, 16, device=self.device, requires_grad=True)
                cond = torch.randn(1, denoiser.cond_channels, 16, 16, device=self.device)
                t = torch.tensor([50], device=self.device).long()
        
                out = denoiser(z, cond, t)
                loss = out.sum()
                loss.backward()
        
                self.assertIsNotNone(z.grad, "Input should receive gradients")
                print(f"Denoiser gradient flow PASSED (LearnSigma={learn_sigma}, LatentChannels={latent_channels})")


if __name__ == '__main__':
    unittest.main()
