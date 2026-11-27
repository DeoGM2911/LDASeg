# LDASeg: Latent Diffusion for Ambiguous Medical Image Segmentation

**Dung Dinh Tran, Grant Chau, Trung Nguyen**

🏆 *Best course project (1st of 8 groups) in* CS 89.31/189, Deep Learning Generalization and Robustness.

LDASeg produces several plausible segmentation masks for one image, the way
different expert annotators would. It builds on
[CIMD](https://github.com/aimansnigdha/Ambiguous-Medical-Image-Segmentation-using-Diffusion-Models)
(Rahman et al., CVPR 2023). CIMD runs diffusion in pixel space. LDASeg runs it
in the compact latent space of a mask autoencoder, which makes sampling
much cheaper.

![LDASeg overview](assets/LDASeg.png)

**Training.** A mask encoder/decoder (label VAE) maps each 128 × 128
annotator mask to a `1 × 16 × 16` latent (8× spatial compression). An image encoder turns the CT slice into a conditioning
embedding. A U-Net denoiser learns to denoise mask latents conditioned on that
embedding. As in CIMD, an ambiguity modelling network (AMN, prior) and an
ambiguity controlling network (ACN, posterior) are aligned with a KL term to
capture annotator variability.

**Inference.** Sample a latent from noise, denoise it iteratively under the
image condition, then decode it with the mask decoder. Each sample gives one
plausible segmentation.

## Repository layout

```
├── ldaseg/                 # library code
│   ├── ldaseg.py           # LDASeg model wrapper (builds all components from configs)
│   ├── model.py            # building blocks: label encoder/decoder, image encoder, denoiser U-Net
│   ├── label_vae.py        # label VAE builder
│   ├── denoiser.py         # denoiser, prior/posterior and image encoder builders
│   ├── sampling.py         # reverse diffusion sampling + metric evaluation loop
│   ├── metrics.py          # GED, MaxDice, CI, sensitivity, agreement
│   ├── dataloader.py       # LIDC-IDRI dataset + augmentation
│   ├── losses.py           # diffusion likelihood helpers, L1 + SSIM loss
│   └── gaussian_diffusion.py, respace.py, script_util.py, nn.py   # diffusion utilities
├── configs/                # model, training and evaluation configs (.ini)
├── train_vae.py            # stage 1: label VAE
├── train_img_enc.py        # stage 2: image encoder (autoencoder pre-training)
├── train_denoiser.py       # stage 3: latent denoiser + prior/posterior
├── eval.py                 # evaluation on the test split
├── tools/                  # parameter count, sampling benchmark, log plotting
├── tests/                  # unit and smoke tests
├── docs/                   # architecture report, learned-variance notes
└── scripts/slurm_train.sh  # example SLURM job for the full pipeline
```

## Installation

```bash
git clone <this-repo-url> && cd LDASeg
pip install -r requirements.txt   # install the PyTorch build that matches your CUDA version first
```

## Data

We use the pre-processed LIDC-IDRI lung-nodule dataset with 4 annotations per
image, as in CIMD. Put it under `data/` with this layout:

```
data/
├── training/    <sample folders>/  *image*.png, *label0*.png … *label3*.png
├── validation/
└── testing/
```

Each image comes with four PNG masks, one per annotator. Images are 128×128
grayscale. Paths are set in the `[Data]` section of each config. Relative
paths are resolved against the config file's folder.

## Training

The three stages are trained in order. Each stage freezes the components from
the previous stages.

```bash
python train_vae.py      --config configs/train_vae_config.ini       # -> training_logs/vae/best_vae.pth
python train_img_enc.py  --config configs/train_img_enc_config.ini   # -> training_logs/img_enc/best_img_enc.pth
python train_denoiser.py --config configs/train_denoiser_config.ini  # -> training_logs/denoiser/best_denoiser.pth
```

`configs/train_denoiser_config.ini` points to the stage 1 and 2 checkpoints
above by default. The configs reproduce the reported LDASeg architecture: a
`1 × 16 × 16` latent, a 1-channel image embedding and a fixed reverse-process
variance (`LearnSigma = False`). Architecture hyperparameters are in `vae_config.ini`,
`image_encoder_config.ini` and `denoiser_config.ini`. See
[docs/architecture.md](docs/architecture.md) for per-layer shapes and parameter
counts, and [docs/learned_variance.md](docs/learned_variance.md) for the
learned reverse-process variance.

To plot a training log:

```bash
python tools/analyze_log.py training_logs/denoiser/train_denoiser.log --out progress.png
```

## Evaluation

```bash
python eval.py --config configs/eval_config.ini
```

This draws `NumSamples` segmentations per test image and reports GED, MaxDice,
CI, sensitivity and agreement. Results are written to `eval_results/`.

The `[Evaluation]` section of the config selects the sampler:

| Option | Meaning |
|---|---|
| `Sampler` | `DDPM` (ancestral). Uses the learned variance when `LearnSigma = True`. `DDIM` is the alternative. |
| `SamplingSteps` | Number of denoising steps. `0` means all diffusion timesteps (1000). Fewer steps, e.g. `50` with DDIM, are much faster. |
| `Eta` | DDIM stochasticity (`0` = deterministic). |
| `CFGScale` | Classifier-free guidance scale (`1.0` = off). |

To measure sampling speed alone:

```bash
python tools/benchmark_sampling.py --device cuda --batch-size 4 --repeats 3
python tools/benchmark_sampling.py --device cuda --sampler DDIM --steps 50
```

## Results

LIDC-IDRI test split:

| Model | GED ↓ | $D_{max}$ ↑ | CI ↑ | Denoiser Size | Total Size |
|---|---:|---:|---:|---:|---:|
| [CIMD](https://github.com/aimansnigdha/Ambiguous-Medical-Image-Segmentation-using-Diffusion-Models) | 0.5790 | 0.5471 | 0.6365 | 80 M | 84 M |
| **LDASeg-mini** | 0.5399 | 0.5880 | 0.4795 | 1.5 M | 4.5 M |
| **LDASeg** | **0.4345** | **0.6920** | **0.6848** | 20 M | 40 M |

Inference on 1,500 LIDC-IDRI samples takes **5 hours with LDASeg** and 8 hours
with CIMD, that is, LDASeg boosts inference up to **37%**.

**Training budget.** This was a 5-week course project, so compute time was
limited. Every model in the table was trained for at most ~60k iterations,
far fewer than in the CIMD paper. The CIMD numbers here therefore come from
our own shorter training and are lower than those reported in the CIMD paper.

![Qualitative comparison](assets/qualitative.png)

## Tests

```bash
python -m unittest tests.test_label_vae tests.test_denoiser tests.test_ldaseg
python tests/test_train_vae.py   # end-to-end smoke tests on dummy data (CPU, 1 epoch)
python tests/test_train_img_enc.py
python tests/test_train_denoiser.py
```

## Acknowledgements

- The diffusion utilities (`gaussian_diffusion.py`, `respace.py`, `script_util.py`,
  `nn.py`, `losses.py`) are adapted from OpenAI's
  [guided-diffusion](https://github.com/openai/guided-diffusion) (MIT License),
  through the CIMD codebase.
- Problem setup, dataset preparation and evaluation metrics follow
  [CIMD](https://github.com/aimansnigdha/Ambiguous-Medical-Image-Segmentation-using-Diffusion-Models).

## Citation

```bibtex
@misc{tran2026ldaseg,
  title  = {LDASeg: Latent Diffusion for Ambiguous Medical Image Segmentation},
  author = {Tran, Dung Dinh and Chau, Grant and Nguyen, Trung},
  year   = {2026},
  note   = {Course project, CS 89.31/189: Deep Learning Generalization and Robustness}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
