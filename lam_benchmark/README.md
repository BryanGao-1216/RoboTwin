# `lam_benchmark` — Paired OOD Evaluation Suite for LAMs

Standalone benchmark package for evaluating Latent Action Models (LAMs) and LAM-pretrained VLMs on paired RoboTwin LeRobot v3 datasets (`meta/pairing.jsonl`).

## Frozen Evaluation Protocol (`lam_benchmark/protocol.py`, v1.0)

To guarantee strict cross-model comparability, all non-model evaluation settings are fixed and non-configurable:

| Setting | Fixed Value |
| :--- | :--- |
| Embodiment (`EMBODIMENT`) | Dual-arm Piper (`piper_piper`, `[piper, piper, 0.6]`) |
| Chunk horizon (`CHUNK_SIZE`) | `15` frames ($1.0\text{s}$ @ 15 fps) |
| Sampling stride (`SAMPLE_STRIDE`) | `5` frames |
| Target space (`ACTION_SPACE`) | Cartesian cumulative change (`12D` dual-arm continuous pose $p_{t+15}-p_t$, exact $\mathrm{SO}(3)$ $\log(R_{t+15}R_t^\top)$ + dual-arm 3-class discrete gripper transition $\Delta g \in \{-1, 0, +1\}$) |
| Active-motion filter | $\|\Delta p\| \ge 5\text{ mm}$ or $\|\Delta r\| \ge 0.035\text{ rad}$ or $\|\Delta g\| \ge 0.05$ |
| CV split (`N_FOLDS` / `SPLIT_SEED`) | Task-stratified `5`-fold over unique `source_episode_id` (seed `42`) |
| Pillar 3 Probe | Single fixed 2-layer MLP `Linear(D, 256) → GELU → Linear(256, 18)` (`12D` pose MSE + `2×3`-class gripper CE), global RMS centered scaling, AdamW (`lr=1e-3`, `wd=1e-3`, `epochs=100`, `batch=128`), inner-fold stopping + train-fold refit |

## Implemented Evaluation Pillars

1. **Pillar 1 — Distribution-Normalized Relative L2 Drift (`Rel-L2` ↓)**:
   - Measures paired representation drift normalized by the ID baseline dispersion radius:
     $$\text{Rel-L2} = \sqrt{\frac{\mathbb{E}[\|Z_{\text{OOD}} - Z_{\text{ID}}\|_2^2]}{\mathbb{E}[\|Z_{\text{ID}} - \mu_{\text{ID}}\|_2^2]}}$$
   - Captures both directional and magnitude drift (`0.0` = exact visual invariance, `1.0` = collapse to mean, $\approx\sqrt{2}$ = unrelated random action), avoids per-sample mean-proximity blowup, and includes collapse diagnostics (`effective_rank`, `is_collapsed`) plus optional VQ `token_match_rate` / `sequence_exact_match`.
2. **Pillar 3 — Zero-Shot OOD Cumulative Action Probe**:
   - Trains a **single** fixed 2-layer MLP **strictly on `baseline` training folds** with joint loss $\mathcal{L}_{\text{MSE}}(\text{pose}_{12\text{D}}) + \frac{1}{2}(\mathcal{L}_{\text{CE}}(\text{grip}_L) + \mathcal{L}_{\text{CE}}(\text{grip}_R))$, then evaluates zero-shot on held-out `baseline` (ID) and all pure-visual OOD perturbations (`App-OOD`: `background`, `lighting`, `appearance`, `robot`, `layout`; `Comp-OOD`: `combined`). Legacy camera-viewpoint records (`camera_static`, `combined_cam`), if present in an older dataset, are automatically excluded during `build-manifest`.
   - Primary metrics: continuous 12D pose standardized MSE **`mse_norm` ↓** (`0.0` = exact prediction, `1.0` = mean-prediction baseline), **`ood_mse_gap` ($\Delta\text{MSE} = \text{MSE}_{\text{OOD}} - \text{MSE}_{\text{ID}}$ ↓)**, and 3-class discrete gripper **`gripper_macro_f1` ↑**, alongside `Dir-Cos`, component MSEs (`position`, `rotation`), and breakdowns by condition, task, primitive phase, and head RGB shift.

---

## Quick Start

### 1. Build the frozen manifest (run once)

```bash
python -m lam_benchmark.evaluate build-manifest \
  --dataset-root /home/gaowenbin/workspace/datasets/robotwin-same/robotwin_bench_same_piper_v30 \
  --out-dir lam_benchmark/manifests/bench_same_piper_v1
```

### 2. Extract features from your LAM (two ways)

#### Option A: Subclass `BaseLAMAdapter` and run `extract`

```python
# my_lam_adapter.py
from lam_benchmark.adapter import BaseLAMAdapter

class MyLAMAdapter(BaseLAMAdapter):
    name = "my_lam_v1"
    cameras = ("observation.images.cam_high",)   # or add wrist cameras
    input_mode = "pair"                          # or "clip"

    def __init__(self, ckpt_path: str):
        self.model = load_my_lam(ckpt_path)

    def encode_batch(self, batch):
        img_t = batch["images_start"]["observation.images.cam_high"]   # (B, H, W, 3) uint8
        img_tk = batch["images_end"]["observation.images.cam_high"]    # (B, H, W, 3) uint8
        z_q, token_ids = self.model.encode(img_t, img_tk)              # z_q: (B, D)
        return {"latent": z_q, "tokens": token_ids}                    # or just return z_q
```

```bash
python -m lam_benchmark.evaluate extract \
  --dataset-root /home/gaowenbin/workspace/datasets/robotwin-same/robotwin_bench_same_piper_v30 \
  --manifest-dir lam_benchmark/manifests/bench_same_piper_v1 \
  --adapter my_lam_adapter.py:MyLAMAdapter \
  --adapter-kwargs '{"ckpt_path": "/path/to/ckpt.pt"}' \
  --out lam_benchmark/cache/my_lam_v1.npz
```

#### Option B: Extract features in your own LAM repo / conda environment

Load `manifest.npz` (`start_global_index`, `end_global_index`, `episode_index`, `start_frame`, `end_frame`), run your LAM to produce `latents` of shape `(N, D)` aligned 1-to-1 with manifest rows, and save with `np.savez_compressed("my_lam.npz", latents=latents)` (optionally including `tokens`).

### 3. Score Pillar 1 + Pillar 3 and generate reports

```bash
python -m lam_benchmark.evaluate score \
  --manifest-dir lam_benchmark/manifests/bench_same_piper_v1 \
  --features lam_benchmark/cache/my_lam_v1.npz \
  --out-dir lam_benchmark/results/my_lam_v1
```

Outputs `report.json` and `report.md` in `--out-dir`.
