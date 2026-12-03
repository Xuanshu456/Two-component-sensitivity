# Two-component-sensitivity

Two-component (K=2) Soft-SENSE sensitivity estimation for accelerated CMR reconstruction — code for the JCMR submission.

## What is this

A **soft two-component SENSE** extension on top of PromptMR+ (ECCV 2024):
- each SENSE reconstruction carries **K = 2** image/sensitivity components (soft, no hard binary split)
- **soft_sense_expand / soft_sense_reduce**: K2 SENSE operators (image components ↔ multi-coil k-space)
- **5 regularizers** controlling the two components: `norm`, `orth`, `map2`, `component2`, `tv`
- **CoilContextSME** sensitivity backbone (as in the main PromptMR+ line)

## Repository layout

```
train_SoftSenseK2_C1_2025/       # 25 (CMRxRecon2025 confirmatory) project
├── models/promptmr_v2.py        # K2 model (soft_sense regularizers + dual-component SENSE)
├── mri_utils/coil_combine.py    # soft_sense_expand / soft_sense_reduce
├── pl_modules/promptmr_module.py# LightningModule (K1/K2, skip-NaN guard)
├── configs/cmrxrecon2025/       # common / k1 / k2 / k225m (24 epochs etc.)
└── configs/model/pmr-plus.yaml  # model structure
varnet_k2_93m_24/                # plug-in test: VarNet + K2 (FFT-fixed)
├── models/varnet_k2.py          # VarNetK2 (dual-sensitivity + K2 DC)
└── configs/train/varnet/cmr24-cardiac.yaml
```

## Key results (24 val / 25 test)

| Setting | Result |
|---|---|
| 24, K2 reg123 (92.86M) | 43.00 dB (4x, Cine_SAX) |
| 24, 225.2M + reg123 | **43.10 dB** |
| 25, K2 reg123 (92.86M) | 40.58 dB (Uniform R8) |
| VarNet-K1 30M (24) | 37.88 dB |
| **VarNet-K2 93M (FFT-fixed)** | **39.04 dB (+1.16 over K1)** |

## Regularizer configuration (final: reg123)

| # | term | weight | purpose |
|---|---|---|---|
| 1 | norm | 1e-3 | energy = 1 (hard) |
| 2 | orth | 5e-5 | S1 ⟂ S2 |
| 3 | map2 | 1e-4 | S2 energy ratio |
| 4 | component2 | 0 (24) / 5e-5 (25) | I2 energy ratio |
| 5 | tv | 0 | spatial smoothness |

## Note

- All sensitivity/DC operators are validated: `soft_sense_expand∘short_reduce` = identity (K=1 reduces to official SENSE)
- VarNet-K2 FFT fix: `model_term = fft2c(...)` (image-domain term must be transformed back to k-space)
