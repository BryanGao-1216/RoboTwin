"""Frozen benchmark protocol constants.

All non-model evaluation settings are locked here so that scores across
different LAMs / VLMs are strictly comparable.
"""
from __future__ import annotations

from typing import Any


PROTOCOL_VERSION = "1.0"

# --- Chunk sampling & cumulative target protocol ---
CHUNK_SIZE = 15              # Δk = 15 frames (1.0s at 15 fps)
SAMPLE_STRIDE = 5            # Step between consecutive chunk starts
ACTION_SPACE = "cartesian"   # Dual-arm world-frame cumulative [dx, dy, dz, drx, dry, drz, dgripper]
N_FOLDS = 5                  # Task-stratified 5-fold CV over unique source_episode_id
SPLIT_SEED = 42

# --- Active-motion filter thresholds (cumulative change over CHUNK_SIZE) ---
FILTER_INACTIVE = True
POS_THRESH_M = 0.005         # 5 mm Euclidean displacement
ROT_THRESH_RAD = 0.035       # ~2 deg SO(3) rotation magnitude
GRIPPER_THRESH = 0.05        # Gripper opening delta

# --- Pillar 3 fixed 2-layer MLP action probe ---
PROBE_TYPE = "mlp_2layer"
MLP_HIDDEN_DIM = 256
MLP_EPOCHS = 100
MLP_BATCH_SIZE = 128
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-3
MLP_SEED_BASE = 42


def protocol_dict() -> dict[str, Any]:
    """Return a JSON-serializable snapshot of the frozen benchmark protocol."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "chunk_size": CHUNK_SIZE,
        "sample_stride": SAMPLE_STRIDE,
        "action_space": ACTION_SPACE,
        "n_folds": N_FOLDS,
        "split_seed": SPLIT_SEED,
        "filter_inactive": FILTER_INACTIVE,
        "motion_thresholds": {
            "pos_thresh_m": POS_THRESH_M,
            "rot_thresh_rad": ROT_THRESH_RAD,
            "gripper_thresh": GRIPPER_THRESH,
        },
        "probe": {
            "type": PROBE_TYPE,
            "architecture": f"Linear(D, {MLP_HIDDEN_DIM}) -> GELU -> Linear({MLP_HIDDEN_DIM}, D_a)",
            "input_scaling": "global_rms_centered",
            "hidden_dim": MLP_HIDDEN_DIM,
            "epochs": MLP_EPOCHS,
            "batch_size": MLP_BATCH_SIZE,
            "lr": MLP_LR,
            "weight_decay": MLP_WEIGHT_DECAY,
            "seed_base": MLP_SEED_BASE,
        },
    }
