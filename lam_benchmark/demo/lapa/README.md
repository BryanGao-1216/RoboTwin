# LAPA LAQ Demo (`lam_benchmark/demo/lapa`)

Self-contained demo for evaluating the official LAPA Latent Action Quantization checkpoint (`laq_openx.pt`) on `lam_benchmark`.

- **No extra dependencies**: `model.py` implements the exact LAPA LAQ encoder + NSVQ in pure PyTorch (matching all official `laq_openx.pt` `state_dict` keys without needing `laq_model`, `einops`, `beartype`, or `torchvision`).
- **Auto-configured from `.pt`**: `dim`, `quant_dim`, `codebook_size`, `patch_size`, `spatial_depth`, `temporal_depth`, `heads`, `dim_head`, and `code_seq_len` are automatically inferred from the checkpoint weights (works with official `laq_openx.pt` as well as other LAPA LAQ `.pt` variants).
- **Outputs**:
  - `latent`: quantized codebook embeddings `z_q` of shape `(B, 128)` (`code_seq_len=4 × quant_dim=32`) by default, or pre-quantization continuous `z_e` (`REPRESENTATION=pre_quant`).
  - `tokens`: discrete codebook IDs of shape `(B, 4)` (automatically unlocks `token_match_rate` & `sequence_exact_match` in Pillar 1).

## One-Command Run

```bash
LAPA_CKPT=/path/to/laq_openx.pt \
DATASET_ROOT=/home/gaowenbin/workspace/datasets/robotwin-same/robotwin_bench_same_piper_v30 \
bash lam_benchmark/demo/lapa/run.sh
```

To also inspect pre-quantization continuous latents (`z_e`) before NSVQ discretization:

```bash
LAPA_CKPT=/path/to/laq_openx.pt \
DATASET_ROOT=/home/gaowenbin/workspace/datasets/robotwin-same/robotwin_bench_same_piper_v30 \
REPRESENTATION=pre_quant \
bash lam_benchmark/demo/lapa/run.sh
```

Results are written to `lam_benchmark/results/lapa_<representation>/report.md` and `report.json`.
