import torch
from LDASeg import LDASeg
from sampling import sample_segmentation, get_distribution_params
from script_util import create_gaussian_diffusion

# 1. Setup minimal configs
vae_cfg = "config/vae_config.ini"
img_cfg = "config/image_encoder_config.ini"
den_cfg = "config/denoiser_config.ini"

# 2. Build model
print("Building LDASeg...")
model = LDASeg.from_configs(vae_cfg, img_cfg, den_cfg).cpu()
model.eval()

# 3. Dummy inputs
image = torch.randn(2, 4, 128, 128)
mask = torch.randint(0, 2, (2, 1, 128, 128)).float()
t = torch.randint(0, 1000, (2,))
diffusion = create_gaussian_diffusion(steps=1000, noise_schedule="cosine")

# 4. Test get_distribution_params
print("Testing get_distribution_params...")
out = get_distribution_params(model, image, mask, t, device='cpu')
print("Prior loc shape:", out['prior_dist'].mean.shape)

# 5. Test sample_segmentation
print("Testing sample_segmentation...")
pred = sample_segmentation(model, diffusion, image, num_samples=1, device='cpu', use_ddim=True, latent_size=16, cfg_scale=1.5)
print("Predicted mask shape:", pred.shape)
print("SUCCESS")
