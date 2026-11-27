"""
Test suite for label_vae module.

Tests:
1. Build LabelEncoder + LabelDecoder from vae_config.ini
2. Forward pass through encoder (mask → latent)
3. Forward pass through decoder (latent → segmentation)
4. Round-trip encode → decode shape consistency
5. VAE KL divergence computation
"""
import configparser
import unittest
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ldaseg.label_vae import build_label_vae_from_config


class TestLabelVAE(unittest.TestCase):
    """Test the Label VAE (encoder + decoder) built from vae_config.ini."""

    def setUp(self):
        self.config_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'configs', 'vae_config.ini')
        )
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Missing config at {self.config_path}")

        cfg = configparser.ConfigParser()
        cfg.read(self.config_path)
        self.lat_c = cfg.getint('Latent', 'LatentChannels')
        self.lat_hw = cfg.getint('Latent', 'LatentSize')

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder, self.label_decoder = build_label_vae_from_config(self.config_path)
        self.label_encoder = self.label_encoder.to(self.device)
        self.label_decoder = self.label_decoder.to(self.device)

    def test_build_from_config(self):
        """Ensure build_label_vae_from_config returns the correct types."""
        from ldaseg.model import LabelEncoder, LabelDecoder
        self.assertIsInstance(self.label_encoder, LabelEncoder)
        self.assertIsInstance(self.label_decoder, LabelDecoder)

    def test_encoder_forward(self):
        """LabelEncoder: (B, 1, 128, 128) -> z, mu, logvar each (B, C_lat, H_lat, W_lat)."""
        mask = torch.randint(0, 2, (2, 1, 128, 128), dtype=torch.float32, device=self.device)
        z, mu, logvar = self.label_encoder(mask)

        expected = (2, self.lat_c, self.lat_hw, self.lat_hw)
        self.assertEqual(z.shape, expected)
        self.assertEqual(mu.shape, expected)
        self.assertEqual(logvar.shape, expected)
        print(f"Encoder output shapes: z={z.shape}, mu={mu.shape}, logvar={logvar.shape}")

    def test_decoder_forward(self):
        """LabelDecoder: (B, C_lat, H_lat, W_lat) -> (B, 2, 128, 128)."""
        latent = torch.randn(2, self.lat_c, self.lat_hw, self.lat_hw, device=self.device)
        decoded = self.label_decoder(latent)

        self.assertEqual(decoded.shape, (2, 2, 128, 128))
        print(f"Decoder output shape: {decoded.shape}")

    def test_roundtrip_shapes(self):
        """Encode → Decode produces correct spatial resolution."""
        mask = torch.randint(0, 2, (1, 1, 128, 128), dtype=torch.float32, device=self.device)

        with torch.no_grad():
            z, _, _ = self.label_encoder(mask)
            decoded = self.label_decoder(z)

        self.assertEqual(decoded.shape[2:], mask.shape[2:],
                         "Decoded spatial dims should match input")
        print(f"Round-trip: {tuple(mask.shape)} -> {tuple(z.shape)} -> {tuple(decoded.shape)}")

    def test_vae_kl_divergence(self):
        """VAE KL divergence vs N(0,I) should be non-negative."""
        mask = torch.randint(0, 2, (2, 1, 128, 128), dtype=torch.float32, device=self.device)

        with torch.no_grad():
            _, mu, logvar = self.label_encoder(mask)
            vae_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=[1, 2, 3])

        self.assertTrue((vae_kl >= 0).all(), "KL divergence should be non-negative")
        print(f"VAE KL values: {vae_kl.tolist()}")

    def test_gradient_flow(self):
        """Gradients should flow through encoder → decoder."""
        mask = torch.randint(0, 2, (1, 1, 128, 128), dtype=torch.float32, device=self.device)

        z, mu, logvar = self.label_encoder(mask)
        decoded = self.label_decoder(z)

        loss = decoded.sum()
        loss.backward()

        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in self.label_encoder.parameters())
        self.assertTrue(has_grad, "Encoder should receive gradients through decoder")
        print("Gradient flow test PASSED")


if __name__ == '__main__':
    unittest.main()
