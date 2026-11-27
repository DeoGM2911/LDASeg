# Author: Dung Dinh Tran - dung20042911@gmail.com


"""
Parameter count and data-path shape report for the full LDASeg model.

Builds the model from split configs (the same configs used for training),
traces a dummy input through each component to record per-stage output
shapes, and prints a Markdown report (optionally saved to a file).

Usage
-----
    python tools/count_params.py [output.md]
"""
import os
import sys
import io

import torch
import torch.nn as nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from ldaseg.model import (
    ResConvBlock, ConvBlock, DenoiserResBlock,
    MultiHeadAttentionBlock, Downsample, Upsample,
)
from ldaseg.ldaseg import LDASeg
from ldaseg.denoiser import build_image_encoder_from_config

CONFIG_DIR = os.path.join(REPO_ROOT, "configs")

# ── Build model ──────────────────────────────────────────────────────────── #
# Build the full LDASeg model from split configs (encoder-only image encoder)
model = LDASeg.from_configs(
    vae_config=os.path.join(CONFIG_DIR, "vae_config.ini"),
    img_enc_config=os.path.join(CONFIG_DIR, "image_encoder_config.ini"),
    denoiser_config=os.path.join(CONFIG_DIR, "denoiser_config.ini"),
)

# Also build the autoencoder version to report decoder params/shapes
img_enc_ae = build_image_encoder_from_config(
    os.path.join(CONFIG_DIR, "image_encoder_config.ini"),
    encoder_only=False,
)


# ── Helpers ──────────────────────────────────────────────────────────────── #
def nparams(m):
    return sum(p.numel() for p in m.parameters())


def fmt(n):
    """Format integer with commas."""
    return f"{n:,}"


def shape_str(t):
    """Tensor shape as a concise string like (B, 1, 16, 16)."""
    dims = list(t.shape)
    return "(" + ", ".join(str(d) for d in dims) + ")"


# ── Shape tracing ────────────────────────────────────────────────────────── #
B = 1
H, W = 128, 128
device = "cpu"

# 1. Label Encoder shapes
label_enc = model.label_encoder
mask_in = torch.randn(B, 1, H, W)
le_shapes = [("Input mask", mask_in.shape)]
with torch.no_grad():
    h = mask_in
    for i, block in enumerate(label_enc.blocks):
        h = block(h)
        if isinstance(block, ResConvBlock):
            le_shapes.append((f"ResConvBlock [{i}]", h.shape))
        elif isinstance(block, nn.MaxPool2d):
            le_shapes.append((f"MaxPool2d [{i}]", h.shape))
    h_proj = label_enc.proj(h)
    h_proj = label_enc.norm(h_proj)
    mu, logvar = h_proj.chunk(2, dim=1)
    le_shapes.append(("Proj 1×1 → mu", mu.shape))
    le_shapes.append(("Proj 1×1 → logvar", logvar.shape))
    z_label = mu  # deterministic for shape tracing

# 2. Label Decoder shapes
label_dec = model.label_decoder
ld_shapes = [("Input latent z", z_label.shape)]
with torch.no_grad():
    h = z_label
    for i, (up, stage_blocks) in enumerate(zip(label_dec.upblocks, label_dec.resblocks)):
        h = up(h)
        ld_shapes.append((f"ConvTranspose2d [{i}]", h.shape))
        for j, res in enumerate(stage_blocks):
            h = res(h)
            ld_shapes.append((f"  ResConvBlock [{i}.{j}]", h.shape))
    h = torch.nn.functional.silu(h)
    h = label_dec.head_conv(h)
    h = label_dec.head_bn(h)
    ld_shapes.append(("Head (Conv1×1 + BN + Softmax)", h.shape))

# 3. Image Encoder shapes (encoder path only)
img_enc = model.image_encoder
img_in = torch.randn(B, 4, H, W)
ie_shapes = [("Input image", img_in.shape)]
with torch.no_grad():
    h = img_enc.init_conv(img_in)
    ie_shapes.append(("Stem Conv2d", h.shape))
    for i, stage in enumerate(img_enc.stages):
        if "extra_blocks" in stage:
            for j, blk in enumerate(stage["extra_blocks"]):
                h = blk(h)
                ie_shapes.append((f"  ResConvBlock [{i}.extra.{j}]", h.shape))
        h = stage["conv_block"](h)
        ie_shapes.append((f"ConvBlock [{i}]", h.shape))
        if "attn" in stage:
            h = stage["attn"](h)
            ie_shapes.append((f"  MHAttention [{i}]", h.shape))
    h = img_enc.final_conv(h)
    ie_shapes.append(("Final Conv 1×1", h.shape))
    h = img_enc.final_attn(h)
    ie_shapes.append(("Final MHAttention", h.shape))
    h = img_enc.act_fn(h)
    h = img_enc.final_bn(h)
    ie_shapes.append(("BatchNorm → embedding", h.shape))
    img_embedding = h

# 4. Image Encoder Decoder shapes (autoencoder path)
ie_dec_shapes = [("Bottleneck embedding", img_embedding.shape)]
if img_enc_ae.has_decoder:
    with torch.no_grad():
        h = img_enc_ae.dec_init_conv(img_embedding)
        ie_dec_shapes.append(("Dec Init Conv 1×1", h.shape))
        for i, stage in enumerate(img_enc_ae.dec_stages):
            if "upsample" in stage:
                h = stage["upsample"](h)
                ie_dec_shapes.append((f"Upsample [{i}]", h.shape))
            for j, blk in enumerate(stage["res_blocks"]):
                h = blk(h)
                ie_dec_shapes.append((f"  ResConvBlock [{i}.{j}]", h.shape))
            if "attn" in stage:
                h = stage["attn"](h)
                ie_dec_shapes.append((f"  MHAttention [{i}]", h.shape))
        h = img_enc_ae.dec_final_conv(h)
        ie_dec_shapes.append(("Dec Final Conv 1×1 → reconstruction", h.shape))

# 5. Denoiser shapes (U-Net)
den = model.denoiser
noisy_latent = torch.randn(B, z_label.shape[1], 16, 16)
t = torch.tensor([0])
den_shapes = [("Input noisy latent", noisy_latent.shape),
              ("Conditioning embedding", img_embedding.shape)]
with torch.no_grad():
    # Concatenate
    x = torch.cat([noisy_latent, img_embedding], dim=1)
    x = den.init_conv(x)
    den_shapes.append(("Stem Conv (latent + cond)", x.shape))

    temb = den.time_emb(t)
    temb = den.time_mlp(temb)
    den_shapes.append(("Time embedding", temb.shape))

    # Down path
    for lvl_idx, (level_blocks, ds) in enumerate(zip(den.down_blocks, den.down_samples)):
        idx = 0
        while idx < len(level_blocks):
            block = level_blocks[idx]
            if isinstance(block, DenoiserResBlock):
                x = block(x, temb)
                den_shapes.append((f"Down L{lvl_idx} ResBlock", x.shape))
            elif isinstance(block, MultiHeadAttentionBlock):
                x = block(x)
                den_shapes.append((f"Down L{lvl_idx} MHAttn", x.shape))
            idx += 1
        if ds is not None:
            x = ds(x)
            den_shapes.append((f"Downsample L{lvl_idx}", x.shape))

    # Middle
    x = den.mid_res1(x, temb)
    den_shapes.append(("Mid ResBlock 1", x.shape))
    x = den.mid_attn(x)
    den_shapes.append(("Mid MHAttn", x.shape))
    x = den.mid_res2(x, temb)
    den_shapes.append(("Mid ResBlock 2", x.shape))

    # For up path we need skip connections — just report the output shape
    den_shapes.append(("... (skip connections in up path) ...", None))

    # Run the full forward to get output shape
    den.eval()
    full_out = den(noisy_latent, img_embedding, t)
    den_shapes.append(("Output (predicted noise)", full_out.shape))

# 6. Prior / Posterior shapes
prior = model.prior
posterior = model.posterior
noisy_latent_for_dist = torch.randn(B, z_label.shape[1], 16, 16)  # noisy encoded latent
denoiser_eps = torch.randn(B, z_label.shape[1], 16, 16)            # predicted noise
with torch.no_grad():
    prior_dist = prior(img_embedding, noisy_latent_for_dist)
    posterior_dist = posterior(img_embedding, denoiser_eps)
    prior_mu = prior_dist.base_dist.loc
    posterior_mu = posterior_dist.base_dist.loc

prior_post_info = [
    ("Prior input: img_embedding", img_embedding.shape),
    ("Prior input: noisy_encoded", noisy_latent_for_dist.shape),
    ("Prior output μ,σ", prior_mu.shape),
    ("Posterior input: img_embedding", img_embedding.shape),
    ("Posterior input: denoiser_eps", denoiser_eps.shape),
    ("Posterior output μ,σ", posterior_mu.shape),
]


# ── Build markdown report ────────────────────────────────────────────────── #
out = io.StringIO()
p = lambda *a, **kw: print(*a, file=out, **kw)

p("# LDASeg Data Path & Parameter Report\n")
p(f"> Auto-generated by `count_params.py` — input size `({B}, 4, {H}, {W})`\n")

# ── Summary Table ────────────────────────────────────────────────────────── #
components = {
    "LabelEncoder":  model.label_encoder,
    "LabelDecoder":  model.label_decoder,
    "ImageEncoder (encoder-only)":  model.image_encoder,
    "ImageEncoder Decoder (AE training only)": img_enc_ae,
    "Denoiser":      model.denoiser,
    "Prior":         model.prior,
    "Posterior":     model.posterior,
}

# For the AE, subtract encoder params to get decoder-only params
ae_total = nparams(img_enc_ae)
enc_total = nparams(model.image_encoder)
dec_only = ae_total - enc_total

# Compute grand total (without AE decoder, since it's not used at inference)
grand_total = sum(nparams(m) for m in [
    model.label_encoder, model.label_decoder, model.image_encoder,
    model.denoiser, model.prior, model.posterior,
])

p("## Parameter Summary\n")
p("| Component | Parameters | % of Total |")
p("|:---|---:|---:|")
rows = [
    ("LabelEncoder", nparams(model.label_encoder)),
    ("LabelDecoder", nparams(model.label_decoder)),
    ("ImageEncoder (encoder-only)", enc_total),
    ("ImageEncoder Decoder *(AE training only)*", dec_only),
    ("Denoiser", nparams(model.denoiser)),
    ("Prior", nparams(model.prior)),
    ("Posterior", nparams(model.posterior)),
]
for name, n in rows:
    pct = 100 * n / grand_total if grand_total > 0 else 0
    p(f"| {name} | {fmt(n)} | {pct:.1f}% |")
p(f"| **Grand Total (inference)** | **{fmt(grand_total)}** | **100.0%** |")
p()


def shape_table(title, shapes):
    """Write a shape table section."""
    p(f"### {title}\n")
    p("| Stage | Output Shape |")
    p("|:---|:---|")
    for label, s in shapes:
        if s is None:
            p(f"| {label} | — |")
        elif isinstance(s, str):
            p(f"| {label} | `{s}` |")
        else:
            p(f"| {label} | `{shape_str(torch.empty(s))}` |")
    p()


p("## Data Path — Output Shapes Across Stages\n")
shape_table("1. Label Encoder", le_shapes)
shape_table("2. Label Decoder", ld_shapes)
shape_table("3. Image Encoder (encoder path)", ie_shapes)
shape_table("4. Image Encoder Decoder (AE training only)", ie_dec_shapes)
shape_table("5. Denoiser (U-Net)", den_shapes)


# Prior/Posterior
p("### 6. Prior / Posterior\n")
p("| Stage | Shape |")
p("|:---|:---|")
for label, s in prior_post_info:
    if isinstance(s, str):
        p(f"| {label} | `{s}` |")
    else:
        p(f"| {label} | `{shape_str(torch.empty(s))}` |")
p()


# ── Detailed per-component breakdown ─────────────────────────────────────── #
p("## Detailed Parameter Breakdown\n")


def block_breakdown(title, named_blocks):
    """Write a param breakdown table."""
    p(f"### {title}\n")
    p("| Layer | Parameters |")
    p("|:---|---:|")
    for label, n in named_blocks:
        p(f"| {label} | {fmt(n)} |")
    total = sum(n for _, n in named_blocks)
    p(f"| **Total** | **{fmt(total)}** |")
    p()


# Label Encoder breakdown
enc = model.label_encoder
enc_rows = []
for i, block in enumerate(enc.blocks):
    if isinstance(block, ResConvBlock):
        enc_rows.append((f"ResConvBlock [{i}]", nparams(block)))
enc_rows.append(("Proj 1×1", nparams(enc.proj)))
enc_rows.append(("LayerNorm", nparams(enc.norm)))
block_breakdown("Label Encoder", enc_rows)

# Label Decoder breakdown
dec = model.label_decoder
dec_rows = []
for i, (up, stage_blocks) in enumerate(zip(dec.upblocks, dec.resblocks)):
    dec_rows.append((f"ConvTranspose2d [{i}]", nparams(up)))
    for j, res in enumerate(stage_blocks):
        dec_rows.append((f"ResConvBlock [{i}.{j}]", nparams(res)))
dec_rows.append(("Head Conv1×1", nparams(dec.head_conv)))
dec_rows.append(("Head BatchNorm", nparams(dec.head_bn)))
block_breakdown("Label Decoder", dec_rows)

# Image Encoder breakdown
img_enc = model.image_encoder
ie_rows = [("Stem Conv2d", nparams(img_enc.init_conv))]
for i, stage in enumerate(img_enc.stages):
    if "extra_blocks" in stage:
        for j, blk in enumerate(stage["extra_blocks"]):
            ie_rows.append((f"ResConvBlock [{i}.extra.{j}]", nparams(blk)))
    ie_rows.append((f"ConvBlock [{i}]", nparams(stage["conv_block"])))
    if "attn" in stage:
        ie_rows.append((f"MHAttention [{i}]", nparams(stage["attn"])))
ie_rows.append(("Final Conv 1×1", nparams(img_enc.final_conv)))
ie_rows.append(("Final MHAttention", nparams(img_enc.final_attn)))
ie_rows.append(("Final BatchNorm", nparams(img_enc.final_bn)))
block_breakdown("Image Encoder (encoder path)", ie_rows)

# Image Encoder Decoder breakdown (AE only)
if img_enc_ae.has_decoder:
    ae_dec_rows = [("Dec Init Conv 1×1", nparams(img_enc_ae.dec_init_conv))]
    for i, stage in enumerate(img_enc_ae.dec_stages):
        if "upsample" in stage:
            ae_dec_rows.append((f"Upsample [{i}]", nparams(stage["upsample"])))
        for j, blk in enumerate(stage["res_blocks"]):
            ae_dec_rows.append((f"ResConvBlock [{i}.{j}]", nparams(blk)))
        if "attn" in stage:
            ae_dec_rows.append((f"MHAttention [{i}]", nparams(stage["attn"])))
    ae_dec_rows.append(("Dec Final Conv 1×1", nparams(img_enc_ae.dec_final_conv)))
    block_breakdown("Image Encoder Decoder (AE training only)", ae_dec_rows)

# Denoiser breakdown
den = model.denoiser
den_rows = [
    ("Stem Conv2d", nparams(den.init_conv)),
    ("TimeMLP", nparams(den.time_mlp)),
]
for lvl_idx, (level_blocks, ds) in enumerate(zip(den.down_blocks, den.down_samples)):
    for blk in level_blocks:
        if isinstance(blk, DenoiserResBlock):
            den_rows.append((f"Down L{lvl_idx} ResBlock", nparams(blk)))
        elif isinstance(blk, MultiHeadAttentionBlock):
            den_rows.append((f"Down L{lvl_idx} MHAttn", nparams(blk)))
    if ds is not None:
        den_rows.append((f"Downsample L{lvl_idx}", nparams(ds)))
den_rows.append(("Mid ResBlock 1", nparams(den.mid_res1)))
den_rows.append(("Mid MHAttn", nparams(den.mid_attn)))
den_rows.append(("Mid ResBlock 2", nparams(den.mid_res2)))
for lvl_idx, (level_blocks, us) in enumerate(zip(den.up_blocks, den.up_samples)):
    for blk in level_blocks:
        if isinstance(blk, DenoiserResBlock):
            den_rows.append((f"Up L{lvl_idx} ResBlock", nparams(blk)))
        elif isinstance(blk, MultiHeadAttentionBlock):
            den_rows.append((f"Up L{lvl_idx} MHAttn", nparams(blk)))
    if us is not None:
        den_rows.append((f"Upsample L{lvl_idx}", nparams(us)))
den_rows.append(("Final GroupNorm", nparams(den.final_gn)))
den_rows.append(("Final Conv 3×3", nparams(den.final_conv)))
block_breakdown("Denoiser (U-Net)", den_rows)

# Prior / Posterior
block_breakdown("Prior", [("Total", nparams(model.prior))])
block_breakdown("Posterior", [("Total", nparams(model.posterior))])


# ── Write to file ────────────────────────────────────────────────────────── #
content = out.getvalue()
print(content)
if len(sys.argv) > 1:
    output_path = os.path.abspath(sys.argv[1])
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    print(f"Report written to {output_path}")
