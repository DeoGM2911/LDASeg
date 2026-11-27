# Learned reverse-process variance

By default a DDPM uses a fixed variance for each reverse step. With
`LearnSigma = True` the denoiser also predicts that variance, following
Nichol & Dhariwal (2021), *Improved Denoising Diffusion Probabilistic Models*.

## Where it is implemented

| Piece | Location |
|---|---|
| Toggle | `LearnSigma` in the `[Denoiser]` section of [`configs/denoiser_config.ini`](../configs/denoiser_config.ini) |
| Output head | [`ldaseg/denoiser.py`](../ldaseg/denoiser.py): when the flag is on, `out_channels` is doubled to predict both ε and the variance interpolation `v` |
| Training loss | [`train_denoiser.py`](../train_denoiser.py): the output is split into `(eps, var)`. The usual MSE is applied to `eps`, and the variational-bound term `L_vlb` comes from `diffusion._vb_terms_bpd`. The ε channel is detached there, so `L_vlb` only trains the variance. The term is weighted by `Beta_VB` in `[Losses]` of [`configs/train_denoiser_config.ini`](../configs/train_denoiser_config.ini). |
| Sampling | [`ldaseg/sampling.py`](../ldaseg/sampling.py): DDPM sampling uses the predicted variance, `log σ² = frac · log β_t + (1 − frac) · log β̃_t` with `frac = (v + 1) / 2`. It also works with skipped steps (`SamplingSteps`), where `β_t` and `β̃_t` are recomputed for the shortened schedule. DDIM ignores the variance channels. |
| Classifier-free guidance | [`ldaseg/sampling.py`](../ldaseg/sampling.py): guidance is applied to the ε channels only. The conditional variance prediction is passed through unchanged. |

The total denoiser loss is

```
L = Lambda_Diffusion * L_mse(eps) + Lambda_KL * KL(posterior || prior) + Beta_VB * L_vlb
```

When `LearnSigma = True`, the best checkpoint is saved as `best_denoiser_ddim.pth`.
Otherwise it is saved as `best_denoiser.pth`.

## Tests

[`tests/test_denoiser.py`](../tests/test_denoiser.py) checks the output shapes and the loss
computation with `LearnSigma` on and off.
