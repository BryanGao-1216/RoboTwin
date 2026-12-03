"""Pillar 1 (Relative L2 Latent Drift) & Pillar 3 (Fixed 2-Layer MLP Cumulative Action MSE Probe)."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import (
    GRIPPER_INDICES,
    POSE_COMPONENT_INDICES,
    POSE_INDICES,
    gripper_delta_to_class,
)
from .manifest import BenchmarkManifest, condition_group
from .protocol import (
    EMBODIMENT,
    GRIPPER_NUM_CLASSES,
    MLP_BATCH_SIZE,
    MLP_EPOCHS,
    MLP_HIDDEN_DIM,
    MLP_LR,
    MLP_OUT_DIM,
    MLP_SEED_BASE,
    MLP_WEIGHT_DECAY,
    POSE_ACTION_DIM,
    PROBE_TYPE,
    PROTOCOL_VERSION,
    protocol_dict,
)


def _safe_cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = na * nb
    dots = np.sum(a * b, axis=-1)
    valid = (na > eps) & (nb > eps)
    out = np.zeros(len(dots), dtype=np.float64)
    out[valid] = np.clip(dots[valid] / denom[valid], -1.0, 1.0)
    return out


def _effective_rank(centered_latents: np.ndarray, max_rows: int = 4096) -> float:
    x = np.asarray(centered_latents, dtype=np.float64)
    if len(x) == 0:
        return 0.0
    if len(x) > max_rows:
        idx = np.linspace(0, len(x) - 1, max_rows, dtype=int)
        x = x[idx]
    _, s, _ = np.linalg.svd(x, full_matrices=False)
    power = s * s
    total = float(np.sum(power))
    if total <= 1e-12:
        return 0.0
    p = power / total
    p = p[p > 1e-12]
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.exp(entropy))


def _macro_average_dicts(dicts: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, float | None]:
    if not dicts:
        return {k: None for k in keys}
    out: dict[str, float | None] = {}
    for k in keys:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None]
        out[k] = round(float(np.mean(vals)), 6) if vals else None
    return out


def _visual_diff_bin_masks(manifest: BenchmarkManifest, ood_mask: np.ndarray) -> list[tuple[str, np.ndarray]]:
    vals = manifest.head_mean_abs_rgb_diff
    ood_vals = vals[ood_mask]
    if len(ood_vals) < 6 or float(np.max(ood_vals) - np.min(ood_vals)) < 1e-3:
        return []
    q1, q2 = np.quantile(ood_vals, [1.0 / 3.0, 2.0 / 3.0])
    if q2 <= q1 + 1e-4:
        return []
    bins = [
        (f"low_shift (<={q1:.1f})", ood_mask & (vals <= q1)),
        (f"mid_shift ({q1:.1f}-{q2:.1f})", ood_mask & (vals > q1) & (vals <= q2)),
        (f"high_shift (>{q2:.1f})", ood_mask & (vals > q2)),
    ]
    return [(label, mask) for label, mask in bins if int(np.sum(mask)) > 0]


# =============================================================================
# Pillar 1: Distribution-Normalized Relative L2 Drift (Rel-L2 ↓)
#   Rel-L2 = sqrt( E[ ||Z_OOD - Z_ID||_2^2 ] / E[ ||Z_ID - mu_ID||_2^2 ] )
# =============================================================================

def compute_pillar1_invariance(
    manifest: BenchmarkManifest,
    latents: np.ndarray,
    *,
    tokens: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate visual invariance via distribution-normalized Relative L2 drift."""
    z = np.asarray(latents, dtype=np.float64)
    perts = manifest.meta["perturbations"]
    tasks = manifest.meta["tasks"]
    phases = manifest.meta["phases"]
    n_folds = int(manifest.meta["n_folds"])

    base_pert_idx = perts.index("baseline")
    base_mask = manifest.perturbation_idx == base_pert_idx
    if not np.any(base_mask):
        raise ValueError("Manifest has no baseline samples")

    z_base = z[base_mask]
    base_mean = np.mean(z_base, axis=0)
    z_base_centered = z_base - base_mean[None, :]

    base_sq_norms = np.sum(z_base_centered ** 2, axis=-1)
    base_var = float(np.mean(base_sq_norms))
    base_rms = float(np.sqrt(base_var))
    is_collapsed = bool(base_rms < 1e-6)
    dim_std = np.std(z_base, axis=0)

    collapse_diagnostics = {
        "latent_dim": int(z.shape[1]),
        "mean_dim_std": round(float(np.mean(dim_std)), 6),
        "baseline_rms_norm": round(base_rms, 6),
        "effective_rank": round(_effective_rank(z_base_centered), 3),
        "near_zero_ratio": round(float(np.mean(np.sqrt(base_sq_norms) < 1e-6)), 6),
        "is_collapsed": is_collapsed,
    }

    pair_idx = manifest.baseline_sample_index
    sq_diff = np.sum((z - z[pair_idx]) ** 2, axis=-1)

    tok_match = None
    seq_match = None
    if tokens is not None:
        tok = np.asarray(tokens, dtype=np.int64)
        eq = tok == tok[pair_idx]
        tok_match = np.mean(eq, axis=-1)
        seq_match = np.all(eq, axis=-1).astype(np.float64)

    def _rel_l2_for_mask(mask: np.ndarray) -> float | None:
        if is_collapsed or not np.any(mask):
            return None
        return float(np.sqrt(float(np.mean(sq_diff[mask])) / base_var))

    def _summarize_mask(mask: np.ndarray) -> dict[str, Any]:
        count = int(np.sum(mask))
        if count == 0:
            return {"num_samples": 0}
        rel_l2 = _rel_l2_for_mask(mask)
        fold_vals = [
            v for f in range(n_folds)
            if (v := _rel_l2_for_mask(mask & (manifest.fold == f))) is not None
        ]
        res: dict[str, Any] = {
            "num_samples": count,
            "rel_l2": round(rel_l2, 6) if rel_l2 is not None else None,
            "rel_l2_fold_std": round(float(np.std(fold_vals)), 6) if len(fold_vals) > 1 else (0.0 if rel_l2 is not None else None),
        }
        if tok_match is not None and seq_match is not None:
            res["token_match_rate"] = round(float(np.mean(tok_match[mask])), 6)
            res["sequence_exact_match"] = round(float(np.mean(seq_match[mask])), 6)
        return res

    per_condition: dict[str, dict[str, Any]] = {}
    grouped_lists: dict[str, list[dict[str, Any]]] = {
        "app_ood": [], "comp_ood": [], "all_ood": [],
    }
    for p_idx, p_name in enumerate(perts):
        if p_name == "baseline":
            continue
        stats = _summarize_mask(manifest.perturbation_idx == p_idx)
        stats["group"] = condition_group(p_name)
        per_condition[p_name] = stats
        if stats["num_samples"] > 0:
            grouped_lists["all_ood"].append(stats)
            grp = stats["group"]
            if grp in grouped_lists:
                grouped_lists[grp].append(stats)

    metric_keys: tuple[str, ...] = ("rel_l2",)
    if tok_match is not None:
        metric_keys = (*metric_keys, "token_match_rate", "sequence_exact_match")
    groups = {g: _macro_average_dicts(items, metric_keys) for g, items in grouped_lists.items()}

    ood_mask = ~base_mask
    per_task: dict[str, Any] = {}
    for t_idx, t_name in enumerate(tasks):
        t_ood = ood_mask & (manifest.task_idx == t_idx)
        entry = _summarize_mask(t_ood)
        for grp_name in ("app_ood", "comp_ood"):
            grp_conds = [i for i, p in enumerate(perts) if condition_group(p) == grp_name]
            if grp_conds:
                g_mask = t_ood & np.isin(manifest.perturbation_idx, grp_conds)
                if np.any(g_mask):
                    v = _rel_l2_for_mask(g_mask)
                    entry[f"{grp_name}_rel_l2"] = round(v, 6) if v is not None else None
        per_task[t_name] = entry

    per_phase: dict[str, Any] = {}
    for ph_idx, ph_name in enumerate(phases):
        ph_mask = ood_mask & (manifest.phase_idx == ph_idx)
        if np.any(ph_mask):
            per_phase[ph_name] = _summarize_mask(ph_mask)

    visual_diff_bins = {
        label: _summarize_mask(mask)
        for label, mask in _visual_diff_bin_masks(manifest, ood_mask)
    }

    return {
        "metric_formula": "sqrt(E[||Z_OOD - Z_ID||_2^2] / E[||Z_ID - mu_ID||_2^2])",
        "collapse_diagnostics": collapse_diagnostics,
        "groups": groups,
        "per_condition": per_condition,
        "per_task": per_task,
        "per_phase": per_phase,
        "visual_diff_bins": visual_diff_bins,
    }


# =============================================================================
# Pillar 3: Zero-Shot OOD Cumulative Action Probe (Single 2-Layer MLP:
#           12D Continuous Pose MSE + Dual-Arm 3-Class Gripper CE)
# =============================================================================

def _macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = GRIPPER_NUM_CLASSES,
) -> float | None:
    """Macro-averaged F1 over classes present in ground truth."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if yt.size == 0:
        return None
    f1s: list[float] = []
    for c in range(num_classes):
        if not np.any(yt == c):
            continue
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else None


def _build_mlp(in_dim: int, device: torch.device) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, MLP_HIDDEN_DIM),
        nn.GELU(),
        nn.Linear(MLP_HIDDEN_DIM, MLP_OUT_DIM),
    ).to(device)


def _joint_probe_loss(
    out: torch.Tensor,
    y_pose: torch.Tensor,
    c_grip: torch.Tensor,
) -> torch.Tensor:
    pose_pred = out[:, :POSE_ACTION_DIM]
    left_logits = out[:, POSE_ACTION_DIM : POSE_ACTION_DIM + GRIPPER_NUM_CLASSES]
    right_logits = out[:, POSE_ACTION_DIM + GRIPPER_NUM_CLASSES :]
    pose_loss = F.mse_loss(pose_pred, y_pose)
    grip_loss = 0.5 * (
        F.cross_entropy(left_logits, c_grip[:, 0])
        + F.cross_entropy(right_logits, c_grip[:, 1])
    )
    return pose_loss + grip_loss


def _fit_and_predict_mlp(
    X_train: np.ndarray,
    Y_pose_train: np.ndarray,
    C_grip_train: np.ndarray,
    train_folds: np.ndarray,
    X_test: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Select stopping epoch on an inner source-episode fold, then refit single 2-layer MLP on all train folds."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unique_folds = sorted(int(f) for f in np.unique(train_folds))
    if len(unique_folds) >= 2:
        val_mask = train_folds == unique_folds[0]
        tr_mask = ~val_mask
    else:
        n = len(X_train)
        split = max(1, int(0.8 * n))
        tr_mask = np.zeros(n, dtype=bool)
        tr_mask[:split] = True
        val_mask = ~tr_mask

    in_dim = X_train.shape[1]

    # Phase 1: determine best_epoch on inner source-episode validation split
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = _build_mlp(in_dim, device)

    X_tr_t = torch.from_numpy(X_train[tr_mask].astype(np.float32)).to(device)
    Yp_tr_t = torch.from_numpy(Y_pose_train[tr_mask].astype(np.float32)).to(device)
    Cg_tr_t = torch.from_numpy(C_grip_train[tr_mask].astype(np.int64)).to(device)
    X_va_t = torch.from_numpy(X_train[val_mask].astype(np.float32)).to(device)
    Yp_va_t = torch.from_numpy(Y_pose_train[val_mask].astype(np.float32)).to(device)
    Cg_va_t = torch.from_numpy(C_grip_train[val_mask].astype(np.int64)).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MLP_EPOCHS)
    n_tr = len(X_tr_t)
    eff_batch = min(MLP_BATCH_SIZE, max(16, n_tr // 8))

    best_val = float("inf")
    best_epoch = MLP_EPOCHS
    for epoch in range(MLP_EPOCHS):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, eff_batch):
            idx = perm[start:start + eff_batch]
            optimizer.zero_grad(set_to_none=True)
            loss = _joint_probe_loss(model(X_tr_t[idx]), Yp_tr_t[idx], Cg_tr_t[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(_joint_probe_loss(model(X_va_t), Yp_va_t, Cg_va_t).item())
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1

    # Phase 2: refit on ALL training folds for best_epoch epochs
    torch.manual_seed(seed + 1000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 1000)
    final_model = _build_mlp(in_dim, device)

    X_full_t = torch.from_numpy(X_train.astype(np.float32)).to(device)
    Yp_full_t = torch.from_numpy(Y_pose_train.astype(np.float32)).to(device)
    Cg_full_t = torch.from_numpy(C_grip_train.astype(np.int64)).to(device)
    n_full = len(X_full_t)
    full_batch = min(MLP_BATCH_SIZE, max(16, n_full // 8))

    optimizer = torch.optim.AdamW(final_model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(best_epoch, 1))
    for _ in range(best_epoch):
        final_model.train()
        perm = torch.randperm(n_full, device=device)
        for start in range(0, n_full, full_batch):
            idx = perm[start:start + full_batch]
            optimizer.zero_grad(set_to_none=True)
            loss = _joint_probe_loss(final_model(X_full_t[idx]), Yp_full_t[idx], Cg_full_t[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

    final_model.eval()
    pose_preds = []
    grip_preds = []
    with torch.no_grad():
        for start in range(0, len(X_test), 1024):
            xb = torch.from_numpy(X_test[start:start + 1024].astype(np.float32)).to(device)
            out = final_model(xb)
            pose_preds.append(out[:, :POSE_ACTION_DIM].cpu().numpy())
            left_cls = torch.argmax(out[:, POSE_ACTION_DIM : POSE_ACTION_DIM + GRIPPER_NUM_CLASSES], dim=-1)
            right_cls = torch.argmax(out[:, POSE_ACTION_DIM + GRIPPER_NUM_CLASSES :], dim=-1)
            grip_preds.append(torch.stack([left_cls, right_cls], dim=-1).cpu().numpy())
    Y_pose_pred = np.concatenate(pose_preds, axis=0).astype(np.float64)
    C_grip_pred = np.concatenate(grip_preds, axis=0).astype(np.int64)
    return Y_pose_pred, C_grip_pred, {"best_epoch": best_epoch, "best_val_loss": round(best_val, 6)}


def compute_pillar3_action_probe(
    manifest: BenchmarkManifest,
    latents: np.ndarray,
) -> dict[str, Any]:
    """Train single 2-layer MLP strictly on baseline train folds; score 12D pose mse_norm + 3-class gripper F1."""
    X = np.asarray(latents, dtype=np.float64)
    Y = np.asarray(manifest.cumulative_action, dtype=np.float64)
    Y_pose = Y[:, POSE_INDICES]                                  # (N, 12)
    C_grip = gripper_delta_to_class(Y[:, GRIPPER_INDICES])       # (N, 2) in {0, 1, 2}

    perts = manifest.meta["perturbations"]
    tasks = manifest.meta["tasks"]
    phases = manifest.meta["phases"]
    n_folds = int(manifest.meta["n_folds"])
    base_pert_idx = perts.index("baseline")

    Y_true_std_all = np.zeros_like(Y_pose)
    Y_pred_std_all = np.zeros_like(Y_pose)
    C_pred_all = np.ones_like(C_grip)
    active_dims_per_fold: list[np.ndarray] = []
    fold_train_info: list[dict[str, Any]] = []

    for f in range(n_folds):
        tr_mask = (manifest.perturbation_idx == base_pert_idx) & (manifest.fold != f)
        te_mask = manifest.fold == f
        if not np.any(tr_mask) or not np.any(te_mask):
            raise ValueError(f"Empty train or test split in fold {f}")

        x_mean = np.mean(X[tr_mask], axis=0)
        x_centered_tr = X[tr_mask] - x_mean
        x_rms = float(np.sqrt(np.mean(x_centered_tr ** 2)))
        x_scale = x_rms if x_rms > 1e-6 else 1.0

        y_mean = np.mean(Y_pose[tr_mask], axis=0)
        y_std_raw = np.std(Y_pose[tr_mask], axis=0)
        active_dims = y_std_raw > 1e-6
        y_std = np.where(active_dims, y_std_raw, 1.0)
        active_dims_per_fold.append(active_dims)

        X_tr_std = x_centered_tr / x_scale
        Y_tr_std = (Y_pose[tr_mask] - y_mean) / y_std
        X_te_std = (X[te_mask] - x_mean) / x_scale
        Y_te_std = (Y_pose[te_mask] - y_mean) / y_std

        Y_te_pred_std, C_te_pred, info = _fit_and_predict_mlp(
            X_tr_std, Y_tr_std, C_grip[tr_mask], manifest.fold[tr_mask], X_te_std, seed=MLP_SEED_BASE + f,
        )
        fold_train_info.append({"fold": f, "train_samples": int(np.sum(tr_mask)), **info})

        # Zero out predictions on any degenerate constant pose dimensions
        Y_te_pred_std[:, ~active_dims] = 0.0
        Y_te_std[:, ~active_dims] = 0.0

        Y_true_std_all[te_mask] = Y_te_std
        Y_pred_std_all[te_mask] = Y_te_pred_std
        C_pred_all[te_mask] = C_te_pred

    global_active_dims = np.all(np.stack(active_dims_per_fold, axis=0), axis=0)
    if not np.any(global_active_dims):
        global_active_dims = np.ones(POSE_ACTION_DIM, dtype=bool)

    def _eval_subset(mask: np.ndarray, *, id_mse_ref: float | None = None) -> dict[str, Any]:
        count = int(np.sum(mask))
        if count == 0:
            return {"num_samples": 0}

        yt_s = Y_true_std_all[mask][:, global_active_dims]
        yp_s = Y_pred_std_all[mask][:, global_active_dims]
        mse_norm = float(np.mean((yt_s - yp_s) ** 2))
        dir_cos = float(np.mean(_safe_cosine(yt_s, yp_s)))
        grip_f1 = _macro_f1(C_grip[mask], C_pred_all[mask])

        fold_mses = []
        for f in range(n_folds):
            fm = mask & (manifest.fold == f)
            if np.any(fm):
                f_yt = Y_true_std_all[fm][:, global_active_dims]
                f_yp = Y_pred_std_all[fm][:, global_active_dims]
                fold_mses.append(float(np.mean((f_yt - f_yp) ** 2)))

        res: dict[str, Any] = {
            "num_samples": count,
            "mse_norm": round(mse_norm, 6),
            "mse_norm_fold_std": round(float(np.std(fold_mses)), 6) if len(fold_mses) > 1 else 0.0,
            "dir_cosine": round(dir_cos, 6),
            "gripper_macro_f1": round(grip_f1, 6) if grip_f1 is not None else None,
        }
        if id_mse_ref is not None:
            res["ood_mse_gap"] = round(float(mse_norm - id_mse_ref), 6)

        for comp_name, idx_list in POSE_COMPONENT_INDICES.items():
            valid_idx = [i for i in idx_list if global_active_dims[i]]
            if valid_idx:
                c_mse = float(np.mean((Y_true_std_all[mask][:, valid_idx] - Y_pred_std_all[mask][:, valid_idx]) ** 2))
                res[f"{comp_name}_mse_norm"] = round(c_mse, 6)

        return res

    base_mask = manifest.perturbation_idx == base_pert_idx
    baseline_stats = _eval_subset(base_mask)
    baseline_stats["group"] = "baseline"
    id_mse = float(baseline_stats["mse_norm"])

    per_condition: dict[str, dict[str, Any]] = {"baseline": baseline_stats}
    grouped_lists: dict[str, list[dict[str, Any]]] = {
        "app_ood": [], "comp_ood": [], "all_ood": [],
    }
    for p_idx, p_name in enumerate(perts):
        if p_name == "baseline":
            continue
        stats = _eval_subset(manifest.perturbation_idx == p_idx, id_mse_ref=id_mse)
        stats["group"] = condition_group(p_name)
        per_condition[p_name] = stats
        if stats["num_samples"] > 0:
            grouped_lists["all_ood"].append(stats)
            grp = stats["group"]
            if grp in grouped_lists:
                grouped_lists[grp].append(stats)

    agg_keys = ("mse_norm", "ood_mse_gap", "dir_cosine", "position_mse_norm", "rotation_mse_norm", "gripper_macro_f1")

    groups: dict[str, Any] = {"baseline": baseline_stats}
    for grp_name, items in grouped_lists.items():
        groups[grp_name] = _macro_average_dicts(items, agg_keys)

    ood_mask = ~base_mask
    per_task: dict[str, Any] = {}
    for t_idx, t_name in enumerate(tasks):
        t_base = base_mask & (manifest.task_idx == t_idx)
        t_ood = ood_mask & (manifest.task_idx == t_idx)
        t_id_stats = _eval_subset(t_base)
        t_id_mse = float(t_id_stats.get("mse_norm", 0.0))
        t_ood_stats = _eval_subset(t_ood, id_mse_ref=t_id_mse)
        entry = {
            "id_mse_norm": t_id_stats.get("mse_norm"),
            "all_ood_mse_norm": t_ood_stats.get("mse_norm"),
            "all_ood_mse_gap": t_ood_stats.get("ood_mse_gap"),
        }
        for grp_name in ("app_ood", "comp_ood"):
            grp_conds = [i for i, p in enumerate(perts) if condition_group(p) == grp_name]
            if grp_conds:
                g_mask = t_ood & np.isin(manifest.perturbation_idx, grp_conds)
                if np.any(g_mask):
                    entry[f"{grp_name}_mse_norm"] = _eval_subset(g_mask).get("mse_norm")
        per_task[t_name] = entry

    per_phase: dict[str, Any] = {}
    for ph_idx, ph_name in enumerate(phases):
        ph_base = base_mask & (manifest.phase_idx == ph_idx)
        ph_ood = ood_mask & (manifest.phase_idx == ph_idx)
        if np.any(ph_ood):
            ph_id_mse = float(_eval_subset(ph_base).get("mse_norm", 0.0)) if np.any(ph_base) else None
            stats = _eval_subset(ph_ood, id_mse_ref=ph_id_mse)
            stats["id_mse_norm"] = round(ph_id_mse, 6) if ph_id_mse is not None else None
            per_phase[ph_name] = stats

    visual_diff_bins = {
        label: _eval_subset(mask, id_mse_ref=id_mse)
        for label, mask in _visual_diff_bin_masks(manifest, ood_mask)
    }

    return {
        "probe_type": PROBE_TYPE,
        "probe_spec": protocol_dict()["probe"],
        "embodiment": EMBODIMENT,
        "target_type": "cumulative_chunk_delta",
        "action_space": "cartesian",
        "action_dim_names": manifest.meta.get("action_dim_names", []),
        "fold_train_info": fold_train_info,
        "groups": groups,
        "per_condition": per_condition,
        "per_task": per_task,
        "per_phase": per_phase,
        "visual_diff_bins": visual_diff_bins,
    }


def evaluate_latents(
    manifest: BenchmarkManifest,
    latents: np.ndarray,
    *,
    tokens: np.ndarray | None = None,
    model_name: str = "unknown_lam",
    feature_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Pillar 1 (Rel-L2) + Pillar 3 (Fixed 2-Layer MLP Cumulative Action mse_norm)."""
    pillar1 = compute_pillar1_invariance(manifest, latents, tokens=tokens)
    pillar3 = compute_pillar3_action_probe(manifest, latents)

    summary = {
        "model_name": model_name,
        "protocol_version": PROTOCOL_VERSION,
        "embodiment": EMBODIMENT,
        "probe": PROBE_TYPE,
        "chunk_size": int(manifest.meta["chunk_size"]),
        "action_space": "cartesian",
        "id_mse_norm": pillar3["groups"]["baseline"].get("mse_norm"),
        "app_ood_mse_norm": pillar3["groups"]["app_ood"].get("mse_norm"),
        "comp_ood_mse_norm": pillar3["groups"]["comp_ood"].get("mse_norm"),
        "all_ood_mse_norm": pillar3["groups"]["all_ood"].get("mse_norm"),
        "app_ood_mse_gap": pillar3["groups"]["app_ood"].get("ood_mse_gap"),
        "comp_ood_mse_gap": pillar3["groups"]["comp_ood"].get("ood_mse_gap"),
        "all_ood_mse_gap": pillar3["groups"]["all_ood"].get("ood_mse_gap"),
        "id_gripper_macro_f1": pillar3["groups"]["baseline"].get("gripper_macro_f1"),
        "all_ood_gripper_macro_f1": pillar3["groups"]["all_ood"].get("gripper_macro_f1"),
        "app_ood_rel_l2": pillar1["groups"]["app_ood"].get("rel_l2"),
        "comp_ood_rel_l2": pillar1["groups"]["comp_ood"].get("rel_l2"),
        "all_ood_rel_l2": pillar1["groups"]["all_ood"].get("rel_l2"),
        "effective_rank": pillar1["collapse_diagnostics"]["effective_rank"],
        "is_collapsed": pillar1["collapse_diagnostics"]["is_collapsed"],
    }

    return {
        "model_name": model_name,
        "manifest_meta": {
            k: v for k, v in manifest.meta.items() if k != "episode_instructions"
        },
        "feature_meta": feature_meta or {},
        "summary": summary,
        "pillar1_invariance": pillar1,
        "pillar3_action_probe": pillar3,
    }


def _fmt(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "-"
    if signed:
        return f"{val:+.{digits}f}"
    return f"{val:.{digits}f}"


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format evaluation results into a clean Markdown leaderboard & diagnostic report."""
    s = report["summary"]
    p1 = report["pillar1_invariance"]
    p3 = report["pillar3_action_probe"]
    meta = report["manifest_meta"]

    lines = [
        f"# LAM OOD Benchmark Report — `{report['model_name']}`",
        "",
        f"- **Embodiment / Manifest**: `{EMBODIMENT}` | `{meta['num_source_episodes']}` source trajectories × `{len(meta['perturbations'])}` conditions (`{meta['num_samples']}` active chunks)",
        f"- **Chunk / Target**: `chunk_size={meta['chunk_size']}` (`{meta['fps']} fps`), `12D` dual-arm Cartesian pose cumulative delta (MSE) + dual-arm 3-class gripper transition `{{-1,0,+1}}` (CE / Macro-F1)",
        f"- **CV Protocol**: `{meta['n_folds']}`-fold source-episode split | **Probe**: single 2-layer MLP (`hidden={MLP_HIDDEN_DIM}`, `out={MLP_OUT_DIM}`) | **Effective Rank**: `{s['effective_rank']}`",
        "",
        "## 1. Headline Summary",
        "",
        "| Model | ID MSE ↓ | App-OOD MSE ↓ | Comp-OOD MSE ↓ | All-OOD MSE ↓ | All-OOD ΔMSE ↓ | ID Grip F1 ↑ | OOD Grip F1 ↑ | App Rel-L2 ↓ | Comp Rel-L2 ↓ | All Rel-L2 ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **{s['model_name']}** | {_fmt(s['id_mse_norm'])} | {_fmt(s['app_ood_mse_norm'])} | {_fmt(s['comp_ood_mse_norm'])} | {_fmt(s['all_ood_mse_norm'])} | {_fmt(s['all_ood_mse_gap'], signed=True)} | {_fmt(s['id_gripper_macro_f1'])} | {_fmt(s['all_ood_gripper_macro_f1'])} | {_fmt(s['app_ood_rel_l2'])} | {_fmt(s['comp_ood_rel_l2'])} | {_fmt(s['all_ood_rel_l2'])} |",
        "",
        "## 2. Per-Condition Breakdown (Pillar 1 + Pillar 3)",
        "",
        "| Condition | Group | Rel-L2 ↓ | Pose MSE ↓ | ΔMSE ↓ | Dir-Cos ↑ | Pos MSE ↓ | Rot MSE ↓ | Grip F1 ↑ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cond in meta["perturbations"]:
        c3 = p3["per_condition"].get(cond, {})
        c1 = p1["per_condition"].get(cond, {})
        grp = c3.get("group", "-")
        rl2 = (
            f"{_fmt(c1.get('rel_l2'))} ± {_fmt(c1.get('rel_l2_fold_std'), 3)}"
            if cond != "baseline" and c1.get("rel_l2") is not None else "-"
        )
        mse_str = f"{_fmt(c3.get('mse_norm'))} ± {_fmt(c3.get('mse_norm_fold_std'), 3)}" if c3.get("mse_norm") is not None else "-"
        gap_str = _fmt(c3.get("ood_mse_gap"), signed=True) if cond != "baseline" else "0.0000"
        dcos = _fmt(c3.get("dir_cosine"))
        lines.append(
            f"| `{cond}` | {grp} | {rl2} | {mse_str} | {gap_str} | {dcos} | "
            f"{_fmt(c3.get('position_mse_norm'))} | {_fmt(c3.get('rotation_mse_norm'))} | {_fmt(c3.get('gripper_macro_f1'))} |"
        )

    lines.extend([
        "",
        "## 3. Per-Task Breakdown",
        "",
        "| Task | ID MSE ↓ | App-OOD MSE ↓ | Comp-OOD MSE ↓ | All-OOD ΔMSE ↓ | All-OOD Rel-L2 ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for task in meta["tasks"]:
        t3 = p3["per_task"].get(task, {})
        t1 = p1["per_task"].get(task, {})
        lines.append(
            f"| `{task}` | {_fmt(t3.get('id_mse_norm'))} | {_fmt(t3.get('app_ood_mse_norm'))} | "
            f"{_fmt(t3.get('comp_ood_mse_norm'))} | "
            f"{_fmt(t3.get('all_ood_mse_gap'), signed=True)} | {_fmt(t1.get('rel_l2'))} |"
        )

    if p3["per_phase"]:
        lines.extend([
            "",
            "## 4. Primitive Phase Breakdown",
            "",
            "| Phase | Samples | ID MSE ↓ | OOD MSE ↓ | ΔMSE ↓ | OOD Rel-L2 ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for phase, ph3 in p3["per_phase"].items():
            ph1 = p1["per_phase"].get(phase, {})
            lines.append(
                f"| `{phase}` | {ph3.get('num_samples', 0)} | {_fmt(ph3.get('id_mse_norm'))} | "
                f"{_fmt(ph3.get('mse_norm'))} | {_fmt(ph3.get('ood_mse_gap'), signed=True)} | "
                f"{_fmt(ph1.get('rel_l2'))} |"
            )

    if p3["visual_diff_bins"]:
        lines.extend([
            "",
            "## 5. Robustness vs. Head RGB Shift",
            "",
            "| RGB Shift Bin (0-255 MAE) | Samples | OOD MSE ↓ | ΔMSE ↓ | OOD Rel-L2 ↓ |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for label, b3 in p3["visual_diff_bins"].items():
            b1 = p1["visual_diff_bins"].get(label, {})
            lines.append(
                f"| `{label}` | {b3.get('num_samples', 0)} | {_fmt(b3.get('mse_norm'))} | "
                f"{_fmt(b3.get('ood_mse_gap'), signed=True)} | {_fmt(b1.get('rel_l2'))} |"
            )

    return "\n".join(lines) + "\n"
