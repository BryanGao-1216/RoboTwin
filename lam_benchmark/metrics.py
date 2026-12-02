"""Pillar 1 (Centered Latent Invariance) & Pillar 3 (Fixed 2-Layer MLP OOD Cumulative Action Probe)."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .geometry import cartesian_component_indices, parse_cartesian_layout
from .manifest import BenchmarkManifest, condition_group
from .protocol import (
    MLP_BATCH_SIZE,
    MLP_EPOCHS,
    MLP_HIDDEN_DIM,
    MLP_LR,
    MLP_SEED_BASE,
    MLP_WEIGHT_DECAY,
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
# Pillar 1: Centered Latent Invariance (c-Sim)
# =============================================================================

def compute_pillar1_invariance(
    manifest: BenchmarkManifest,
    latents: np.ndarray,
    *,
    tokens: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate visual invariance between paired baseline and OOD latent actions."""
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
    z_centered = z - base_mean[None, :]
    z_base_centered = z_centered[base_mask]

    base_norms = np.linalg.norm(z_base_centered, axis=-1)
    base_rms = float(np.sqrt(np.mean(base_norms ** 2)))
    dim_std = np.std(z_base, axis=0)
    collapse_diagnostics = {
        "latent_dim": int(z.shape[1]),
        "mean_dim_std": round(float(np.mean(dim_std)), 6),
        "baseline_rms_norm": round(base_rms, 6),
        "effective_rank": round(_effective_rank(z_base_centered), 3),
        "near_zero_ratio": round(float(np.mean(base_norms < 1e-6)), 6),
        "is_collapsed": bool(base_rms < 1e-6),
    }

    pair_idx = manifest.baseline_sample_index
    centered_cos = _safe_cosine(z_centered, z_centered[pair_idx])
    raw_cos = _safe_cosine(z, z[pair_idx])
    l2_diff = np.linalg.norm(z - z[pair_idx], axis=-1)
    norm_l2 = l2_diff / base_rms if base_rms > 1e-8 else np.full(len(z), np.nan, dtype=np.float64)

    tok_match = None
    seq_match = None
    if tokens is not None:
        tok = np.asarray(tokens, dtype=np.int64)
        eq = tok == tok[pair_idx]
        tok_match = np.mean(eq, axis=-1)
        seq_match = np.all(eq, axis=-1).astype(np.float64)

    def _summarize_mask(mask: np.ndarray) -> dict[str, Any]:
        count = int(np.sum(mask))
        if count == 0:
            return {"num_samples": 0}
        fold_csims = [
            float(np.mean(centered_cos[mask & (manifest.fold == f)]))
            for f in range(n_folds)
            if np.any(mask & (manifest.fold == f))
        ]
        res: dict[str, Any] = {
            "num_samples": count,
            "centered_cosine_sim": round(float(np.mean(centered_cos[mask])), 6),
            "centered_cosine_sim_fold_std": round(float(np.std(fold_csims)), 6) if len(fold_csims) > 1 else 0.0,
            "raw_cosine_sim": round(float(np.mean(raw_cos[mask])), 6),
            "normalized_l2_dist": round(float(np.mean(norm_l2[mask])), 6) if base_rms > 1e-8 else None,
        }
        if tok_match is not None and seq_match is not None:
            res["token_match_rate"] = round(float(np.mean(tok_match[mask])), 6)
            res["sequence_exact_match"] = round(float(np.mean(seq_match[mask])), 6)
        return res

    per_condition: dict[str, dict[str, Any]] = {}
    grouped_lists: dict[str, list[dict[str, Any]]] = {
        "app_ood": [], "view_ood": [], "comp_ood": [], "all_ood": [],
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

    metric_keys = ("centered_cosine_sim", "raw_cosine_sim", "normalized_l2_dist")
    if tok_match is not None:
        metric_keys = (*metric_keys, "token_match_rate", "sequence_exact_match")
    groups = {g: _macro_average_dicts(items, metric_keys) for g, items in grouped_lists.items()}

    ood_mask = ~base_mask
    per_task: dict[str, Any] = {}
    for t_idx, t_name in enumerate(tasks):
        t_ood = ood_mask & (manifest.task_idx == t_idx)
        entry = _summarize_mask(t_ood)
        for grp_name in ("app_ood", "view_ood", "comp_ood"):
            grp_conds = [i for i, p in enumerate(perts) if condition_group(p) == grp_name]
            if grp_conds:
                g_mask = t_ood & np.isin(manifest.perturbation_idx, grp_conds)
                if np.any(g_mask):
                    entry[f"{grp_name}_csim"] = round(float(np.mean(centered_cos[g_mask])), 6)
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
        "collapse_diagnostics": collapse_diagnostics,
        "groups": groups,
        "per_condition": per_condition,
        "per_task": per_task,
        "per_phase": per_phase,
        "visual_diff_bins": visual_diff_bins,
    }


# =============================================================================
# Pillar 3: Zero-Shot OOD Cumulative Action Probe (Fixed 2-Layer MLP, 5-Fold CV)
# =============================================================================

def _build_mlp(in_dim: int, out_dim: int, device: torch.device) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, MLP_HIDDEN_DIM),
        nn.GELU(),
        nn.Linear(MLP_HIDDEN_DIM, out_dim),
    ).to(device)


def _fit_and_predict_mlp(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    train_folds: np.ndarray,
    X_test: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select stopping epoch on an inner source-episode fold, then refit fixed 2-layer MLP on all train folds."""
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
    out_dim = Y_train.shape[1]
    loss_fn = nn.MSELoss()

    # Phase 1: determine best_epoch on inner source-episode validation split
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = _build_mlp(in_dim, out_dim, device)

    X_tr_t = torch.from_numpy(X_train[tr_mask].astype(np.float32)).to(device)
    Y_tr_t = torch.from_numpy(Y_train[tr_mask].astype(np.float32)).to(device)
    X_va_t = torch.from_numpy(X_train[val_mask].astype(np.float32)).to(device)
    Y_va_t = torch.from_numpy(Y_train[val_mask].astype(np.float32)).to(device)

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
            loss = loss_fn(model(X_tr_t[idx]), Y_tr_t[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_va_t), Y_va_t).item())
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1

    # Phase 2: refit on ALL training folds for best_epoch epochs
    torch.manual_seed(seed + 1000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 1000)
    final_model = _build_mlp(in_dim, out_dim, device)

    X_full_t = torch.from_numpy(X_train.astype(np.float32)).to(device)
    Y_full_t = torch.from_numpy(Y_train.astype(np.float32)).to(device)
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
            loss = loss_fn(final_model(X_full_t[idx]), Y_full_t[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

    final_model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X_test), 1024):
            xb = torch.from_numpy(X_test[start:start + 1024].astype(np.float32)).to(device)
            preds.append(final_model(xb).cpu().numpy())
    Y_pred = np.concatenate(preds, axis=0).astype(np.float64)
    return Y_pred, {"best_epoch": best_epoch, "best_val_mse": round(best_val, 6)}


def _r2_score_multioutput(
    y_true_std: np.ndarray,
    y_pred_std: np.ndarray,
    *,
    denom_var: float | None = None,
) -> float:
    ss_res = float(np.sum((y_true_std - y_pred_std) ** 2))
    if denom_var is None:
        mean_y = np.mean(y_true_std, axis=0, keepdims=True)
        ss_tot = float(np.sum((y_true_std - mean_y) ** 2))
    else:
        ss_tot = float(denom_var)
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _physical_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    action_space: str,
    state_names: list[str] | None,
) -> dict[str, float]:
    if action_space == "joints":
        mae_rad = float(np.mean(np.abs(y_true - y_pred)))
        return {"joint_mae_deg": round(float(np.rad2deg(mae_rad)), 4)}

    arms = parse_cartesian_layout(state_names, y_true.shape[1])
    pos_errs, rot_errs, grip_errs = [], [], []
    for arm in arms:
        pos_errs.append(np.linalg.norm(y_true[:, arm.pos_slice] - y_pred[:, arm.pos_slice], axis=-1))
        rot_errs.append(np.linalg.norm(y_true[:, arm.rot_slice] - y_pred[:, arm.rot_slice], axis=-1))
        grip_errs.append(np.abs(y_true[:, arm.gripper_slice] - y_pred[:, arm.gripper_slice]))
    pos_mae_mm = float(np.mean(np.concatenate(pos_errs)) * 1000.0)
    rot_mae_deg = float(np.rad2deg(np.mean(np.concatenate(rot_errs))))
    grip_mae = float(np.mean(np.concatenate(grip_errs, axis=-1)))
    return {
        "pos_mae_mm": round(pos_mae_mm, 3),
        "rot_mae_deg": round(rot_mae_deg, 3),
        "gripper_mae": round(grip_mae, 4),
    }


def compute_pillar3_action_probe(
    manifest: BenchmarkManifest,
    latents: np.ndarray,
) -> dict[str, Any]:
    """Train fixed 2-layer MLP strictly on baseline train folds; zero-shot test on baseline + OOD."""
    X = np.asarray(latents, dtype=np.float64)
    Y = np.asarray(manifest.cumulative_action, dtype=np.float64)
    _, action_dim = Y.shape

    perts = manifest.meta["perturbations"]
    tasks = manifest.meta["tasks"]
    phases = manifest.meta["phases"]
    n_folds = int(manifest.meta["n_folds"])
    action_space = str(manifest.meta["action_space"])
    state_names = manifest.meta.get("state_names")
    base_pert_idx = perts.index("baseline")

    Y_pred_all = np.zeros_like(Y)
    Y_true_std_all = np.zeros_like(Y)
    Y_pred_std_all = np.zeros_like(Y)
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

        y_mean = np.mean(Y[tr_mask], axis=0)
        y_std_raw = np.std(Y[tr_mask], axis=0)
        active_dims = y_std_raw > 1e-6
        y_std = np.where(active_dims, y_std_raw, 1.0)
        active_dims_per_fold.append(active_dims)

        X_tr_std = x_centered_tr / x_scale
        Y_tr_std = (Y[tr_mask] - y_mean) / y_std
        X_te_std = (X[te_mask] - x_mean) / x_scale
        Y_te_std = (Y[te_mask] - y_mean) / y_std

        Y_te_pred_std, info = _fit_and_predict_mlp(
            X_tr_std, Y_tr_std, manifest.fold[tr_mask], X_te_std, seed=MLP_SEED_BASE + f,
        )
        fold_train_info.append({"fold": f, "train_samples": int(np.sum(tr_mask)), **info})

        # Zero out predictions on any degenerate constant target dimensions
        Y_te_pred_std[:, ~active_dims] = 0.0
        Y_te_std[:, ~active_dims] = 0.0

        Y_true_std_all[te_mask] = Y_te_std
        Y_pred_std_all[te_mask] = Y_te_pred_std
        Y_pred_all[te_mask] = Y_te_pred_std * y_std + y_mean

    global_active_dims = np.all(np.stack(active_dims_per_fold, axis=0), axis=0)
    if not np.any(global_active_dims):
        global_active_dims = np.ones(action_dim, dtype=bool)

    comp_indices = (
        cartesian_component_indices(state_names, action_dim)
        if action_space == "cartesian" else {}
    )

    def _eval_subset(mask: np.ndarray, *, id_r2_ref: float | None = None) -> dict[str, Any]:
        count = int(np.sum(mask))
        if count == 0:
            return {"num_samples": 0}

        yt_s = Y_true_std_all[mask][:, global_active_dims]
        yp_s = Y_pred_std_all[mask][:, global_active_dims]
        r2 = _r2_score_multioutput(yt_s, yp_s)
        mse_norm = float(np.mean((yt_s - yp_s) ** 2))
        dir_cos = float(np.mean(_safe_cosine(yt_s, yp_s)))

        fold_r2s = []
        for f in range(n_folds):
            fm = mask & (manifest.fold == f)
            if np.any(fm):
                f_yt = Y_true_std_all[fm][:, global_active_dims]
                f_yp = Y_pred_std_all[fm][:, global_active_dims]
                fold_r2s.append(_r2_score_multioutput(f_yt, f_yp))

        res: dict[str, Any] = {
            "num_samples": count,
            "r2": round(r2, 6),
            "r2_fold_std": round(float(np.std(fold_r2s)), 6) if len(fold_r2s) > 1 else 0.0,
            "mse_norm": round(mse_norm, 6),
            "dir_cosine": round(dir_cos, 6),
        }
        if id_r2_ref is not None:
            res["retention"] = round(float(r2 / id_r2_ref), 6) if id_r2_ref > 1e-4 else None

        for comp_name, idx_list in comp_indices.items():
            valid_idx = [i for i in idx_list if global_active_dims[i]]
            if valid_idx:
                c_r2 = _r2_score_multioutput(
                    Y_true_std_all[mask][:, valid_idx],
                    Y_pred_std_all[mask][:, valid_idx],
                )
                res[f"{comp_name}_r2"] = round(c_r2, 6)

        res.update(_physical_errors(Y[mask], Y_pred_all[mask], action_space=action_space, state_names=state_names))
        return res

    base_mask = manifest.perturbation_idx == base_pert_idx
    baseline_stats = _eval_subset(base_mask)
    baseline_stats["group"] = "baseline"
    id_r2 = float(baseline_stats["r2"])

    per_condition: dict[str, dict[str, Any]] = {"baseline": baseline_stats}
    grouped_lists: dict[str, list[dict[str, Any]]] = {
        "app_ood": [], "view_ood": [], "comp_ood": [], "all_ood": [],
    }
    for p_idx, p_name in enumerate(perts):
        if p_name == "baseline":
            continue
        stats = _eval_subset(manifest.perturbation_idx == p_idx, id_r2_ref=id_r2)
        stats["group"] = condition_group(p_name)
        per_condition[p_name] = stats
        if stats["num_samples"] > 0:
            grouped_lists["all_ood"].append(stats)
            grp = stats["group"]
            if grp in grouped_lists:
                grouped_lists[grp].append(stats)

    agg_keys = ("r2", "retention", "mse_norm", "dir_cosine")
    if action_space == "cartesian":
        agg_keys = (*agg_keys, "position_r2", "rotation_r2", "gripper_r2", "pos_mae_mm", "rot_mae_deg", "gripper_mae")
    else:
        agg_keys = (*agg_keys, "joint_mae_deg")

    groups: dict[str, Any] = {"baseline": baseline_stats}
    for grp_name, items in grouped_lists.items():
        groups[grp_name] = _macro_average_dicts(items, agg_keys)

    ood_mask = ~base_mask
    per_task: dict[str, Any] = {}
    for t_idx, t_name in enumerate(tasks):
        t_base = base_mask & (manifest.task_idx == t_idx)
        t_ood = ood_mask & (manifest.task_idx == t_idx)
        t_id_stats = _eval_subset(t_base)
        t_id_r2 = float(t_id_stats.get("r2", 0.0))
        t_ood_stats = _eval_subset(t_ood, id_r2_ref=t_id_r2)
        entry = {
            "id_r2": t_id_stats.get("r2"),
            "all_ood_r2": t_ood_stats.get("r2"),
            "all_ood_retention": t_ood_stats.get("retention"),
        }
        for grp_name in ("app_ood", "view_ood", "comp_ood"):
            grp_conds = [i for i, p in enumerate(perts) if condition_group(p) == grp_name]
            if grp_conds:
                g_mask = t_ood & np.isin(manifest.perturbation_idx, grp_conds)
                if np.any(g_mask):
                    entry[f"{grp_name}_r2"] = _eval_subset(g_mask).get("r2")
        per_task[t_name] = entry

    per_phase: dict[str, Any] = {}
    for ph_idx, ph_name in enumerate(phases):
        ph_base = base_mask & (manifest.phase_idx == ph_idx)
        ph_ood = ood_mask & (manifest.phase_idx == ph_idx)
        if np.any(ph_ood):
            ph_id_r2 = float(_eval_subset(ph_base).get("r2", 0.0)) if np.any(ph_base) else None
            stats = _eval_subset(ph_ood, id_r2_ref=ph_id_r2)
            stats["id_r2"] = round(ph_id_r2, 6) if ph_id_r2 is not None else None
            per_phase[ph_name] = stats

    visual_diff_bins = {
        label: _eval_subset(mask, id_r2_ref=id_r2)
        for label, mask in _visual_diff_bin_masks(manifest, ood_mask)
    }

    return {
        "probe_type": PROBE_TYPE,
        "probe_spec": protocol_dict()["probe"],
        "target_type": "cumulative_chunk_delta",
        "action_space": action_space,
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
    """Run Pillar 1 (c-Sim) + Pillar 3 (Fixed 2-Layer MLP Cumulative OOD Action Probe)."""
    pillar1 = compute_pillar1_invariance(manifest, latents, tokens=tokens)
    pillar3 = compute_pillar3_action_probe(manifest, latents)

    summary = {
        "model_name": model_name,
        "protocol_version": PROTOCOL_VERSION,
        "probe": PROBE_TYPE,
        "chunk_size": int(manifest.meta["chunk_size"]),
        "action_space": str(manifest.meta["action_space"]),
        "id_action_r2": pillar3["groups"]["baseline"].get("r2"),
        "app_ood_action_r2": pillar3["groups"]["app_ood"].get("r2"),
        "view_ood_action_r2": pillar3["groups"]["view_ood"].get("r2"),
        "comp_ood_action_r2": pillar3["groups"]["comp_ood"].get("r2"),
        "all_ood_action_r2": pillar3["groups"]["all_ood"].get("r2"),
        "app_ood_retention": pillar3["groups"]["app_ood"].get("retention"),
        "view_ood_retention": pillar3["groups"]["view_ood"].get("retention"),
        "comp_ood_retention": pillar3["groups"]["comp_ood"].get("retention"),
        "all_ood_retention": pillar3["groups"]["all_ood"].get("retention"),
        "app_ood_csim": pillar1["groups"]["app_ood"].get("centered_cosine_sim"),
        "view_ood_csim": pillar1["groups"]["view_ood"].get("centered_cosine_sim"),
        "comp_ood_csim": pillar1["groups"]["comp_ood"].get("centered_cosine_sim"),
        "all_ood_csim": pillar1["groups"]["all_ood"].get("centered_cosine_sim"),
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


def _fmt(val: float | None, digits: int = 4, pct: bool = False) -> str:
    if val is None:
        return "-"
    if pct:
        return f"{val * 100:.1f}%"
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
        f"- **Manifest**: `{meta['num_source_episodes']}` source trajectories × `{len(meta['perturbations'])}` conditions (`{meta['num_samples']}` active chunks)",
        f"- **Chunk / Target**: `chunk_size={meta['chunk_size']}` (`{meta['fps']} fps`), `action_space={meta['action_space']}` (cumulative start-to-end change)",
        f"- **CV Protocol**: `{meta['n_folds']}`-fold source-episode split | **Probe**: fixed 2-layer MLP (`hidden={MLP_HIDDEN_DIM}`) | **Effective Rank**: `{s['effective_rank']}`",
        "",
        "## 1. Headline Summary",
        "",
        "| Model | ID R² ↑ | App-OOD R² ↑ | View-OOD R² ↑ | Comp-OOD R² ↑ | All-OOD R² ↑ | All-OOD Ret ↑ | App c-Sim ↑ | View c-Sim ↑ | Comp c-Sim ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **{s['model_name']}** | {_fmt(s['id_action_r2'])} | {_fmt(s['app_ood_action_r2'])} | {_fmt(s['view_ood_action_r2'])} | {_fmt(s['comp_ood_action_r2'])} | {_fmt(s['all_ood_action_r2'])} | {_fmt(s['all_ood_retention'], pct=True)} | {_fmt(s['app_ood_csim'])} | {_fmt(s['view_ood_csim'])} | {_fmt(s['comp_ood_csim'])} |",
        "",
        "## 2. Per-Condition Breakdown (Pillar 1 + Pillar 3)",
        "",
    ]

    is_cart = meta["action_space"] == "cartesian"
    if is_cart:
        lines.append("| Condition | Group | c-Sim ↑ | Norm-L2 ↓ | Action R² ↑ | Retention ↑ | Dir-Cos ↑ | Pos MAE (mm) ↓ | Rot MAE (deg) ↓ | Grip MAE ↓ |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        lines.append("| Condition | Group | c-Sim ↑ | Norm-L2 ↓ | Action R² ↑ | Retention ↑ | Dir-Cos ↑ | Joint MAE (deg) ↓ |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for cond in meta["perturbations"]:
        c3 = p3["per_condition"].get(cond, {})
        c1 = p1["per_condition"].get(cond, {})
        grp = c3.get("group", "-")
        csim = _fmt(c1.get("centered_cosine_sim")) if cond != "baseline" else "-"
        nl2 = _fmt(c1.get("normalized_l2_dist")) if cond != "baseline" else "-"
        r2_str = f"{_fmt(c3.get('r2'))} ± {_fmt(c3.get('r2_fold_std'), 3)}" if c3.get("r2") is not None else "-"
        ret_str = _fmt(c3.get("retention"), pct=True) if cond != "baseline" else "100.0%"
        dcos = _fmt(c3.get("dir_cosine"))
        if is_cart:
            lines.append(
                f"| `{cond}` | {grp} | {csim} | {nl2} | {r2_str} | {ret_str} | {dcos} | "
                f"{_fmt(c3.get('pos_mae_mm'), 2)} | {_fmt(c3.get('rot_mae_deg'), 2)} | {_fmt(c3.get('gripper_mae'), 4)} |"
            )
        else:
            lines.append(
                f"| `{cond}` | {grp} | {csim} | {nl2} | {r2_str} | {ret_str} | {dcos} | {_fmt(c3.get('joint_mae_deg'), 2)} |"
            )

    lines.extend([
        "",
        "## 3. Per-Task Breakdown",
        "",
        "| Task | ID R² ↑ | App-OOD R² ↑ | View-OOD R² ↑ | Comp-OOD R² ↑ | All-OOD Ret ↑ | All-OOD c-Sim ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for task in meta["tasks"]:
        t3 = p3["per_task"].get(task, {})
        t1 = p1["per_task"].get(task, {})
        lines.append(
            f"| `{task}` | {_fmt(t3.get('id_r2'))} | {_fmt(t3.get('app_ood_r2'))} | "
            f"{_fmt(t3.get('view_ood_r2'))} | {_fmt(t3.get('comp_ood_r2'))} | "
            f"{_fmt(t3.get('all_ood_retention'), pct=True)} | {_fmt(t1.get('centered_cosine_sim'))} |"
        )

    if p3["per_phase"]:
        lines.extend([
            "",
            "## 4. Primitive Phase Breakdown",
            "",
            "| Phase | Samples | ID R² ↑ | OOD R² ↑ | Retention ↑ | OOD c-Sim ↑ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for phase, ph3 in p3["per_phase"].items():
            ph1 = p1["per_phase"].get(phase, {})
            lines.append(
                f"| `{phase}` | {ph3.get('num_samples', 0)} | {_fmt(ph3.get('id_r2'))} | "
                f"{_fmt(ph3.get('r2'))} | {_fmt(ph3.get('retention'), pct=True)} | "
                f"{_fmt(ph1.get('centered_cosine_sim'))} |"
            )

    if p3["visual_diff_bins"]:
        lines.extend([
            "",
            "## 5. Robustness vs. Head RGB Shift",
            "",
            "| RGB Shift Bin (0-255 MAE) | Samples | OOD R² ↑ | Retention ↑ | OOD c-Sim ↑ |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for label, b3 in p3["visual_diff_bins"].items():
            b1 = p1["visual_diff_bins"].get(label, {})
            lines.append(
                f"| `{label}` | {b3.get('num_samples', 0)} | {_fmt(b3.get('r2'))} | "
                f"{_fmt(b3.get('retention'), pct=True)} | {_fmt(b1.get('centered_cosine_sim'))} |"
            )

    return "\n".join(lines) + "\n"
