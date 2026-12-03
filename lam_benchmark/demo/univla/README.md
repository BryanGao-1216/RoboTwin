# UniVLA Stage-2 LAM Demo (`lam_benchmark/demo/univla`)

Self-contained demo for evaluating the official UniVLA Stage-2 task-centric LAM (`lam-stage-2.ckpt`) on `lam_benchmark`.

- **Zero external / offline-safe dependencies**: `model.py` implements both DINOv2 ViT-B/14-reg and `ControllableDINOLatentActionModel`'s spatio-temporal encoder + dual VQ in pure PyTorch, loading **all** weights (including `dino_encoder.*`) directly from `lam-stage-2.ckpt` with no `torch.hub` download, `einops`, `rotary_embedding_torch`, or `lightning` required.
- **Auto-configured from `.ckpt`**: automatically strips `lam.` / `module.` prefixes and infers `model_dim=768`, `latent_dim=128`, `num_latents=16`, `num_codes=4`, `enc_blocks=12`, and DINOv2 dimensions directly from `state_dict`.
- **Outputs**:
  - `quantized` (default): task-centric controllable post-VQ embeddings `z_q` of shape `(B, 512)` (`4 × 128`) + discrete `tokens` of shape `(B, 4)` (codebook size `16`).
  - `pre_quant`: task-centric continuous embeddings `z_action` (`(B, 512)`) before VQ quantization.
  - `uncontrollable`: Stage-1 task-irrelevant branch `z_q_uncontrol` (`(B, 512)`) + `tokens_uncontrol` (helpful ablation to verify whether UniVLA routes visual OOD shifts away from the task-centric branch).

## One-Command Run

```bash
UNIVLA_CKPT=/path/to/lam-stage-2.ckpt \
DATASET_ROOT=/home/gaowenbin/workspace/datasets/robotwin-same/robotwin_bench_same_piper_v30 \
bash lam_benchmark/demo/univla/run.sh
```

To compare against pre-quantization (`pre_quant`) or the task-irrelevant branch (`uncontrollable`):

```bash
UNIVLA_CKPT=/path/to/lam-stage-2.ckpt \
DATASET_ROOT=/home/gaowenbin/workspace/datasets/robotwin-same/robotwin_bench_same_piper_v30 \
REPRESENTATION=pre_quant \
bash lam_benchmark/demo/univla/run.sh
```

Results are written to `lam_benchmark/results/univla_stage2_<representation>/report.md` and `report.json`.
