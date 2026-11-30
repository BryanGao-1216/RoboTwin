"""Subset-2 utilities: object override hooks and trajectory similarity/alignment."""
import numpy as np


class SpawnRecorder:
    """Record every task object spawned during a baseline episode."""

    def __init__(self):
        self.spawns = []

    def _pose_to_list(self, pose):
        return [np.asarray(pose.p, dtype=float).tolist(), np.asarray(pose.q, dtype=float).tolist()]

    def resolve_actor(self, *, pose, modelname, scale, convex, is_static, model_id):
        self.spawns.append({
            "kind": "actor",
            "index": len(self.spawns),
            "modelname": modelname,
            "model_id": int(model_id) if model_id is not None else None,
            "is_static": bool(is_static),
            "pose_pq": self._pose_to_list(pose),
        })
        return None

    def resolve_box(self, *, pose, half_size, color, is_static, name, texture_id, boxtype):
        self.spawns.append({
            "kind": "box",
            "index": len(self.spawns),
            "name": name,
            "half_size": [float(v) for v in half_size],
            "color": [float(v) for v in color] if color is not None else None,
            "is_static": bool(is_static),
            "boxtype": boxtype,
            "pose_pq": self._pose_to_list(pose),
        })
        return None


class ObjectOverrideHook:
    """Lock baseline spawn poses while substituting object assets or geometry."""

    def __init__(self, baseline_spawns, swap_plan=None, *, lock_pose=True):
        self.baseline_spawns = list(baseline_spawns or ())
        self.swap_plan = dict(swap_plan or {})
        self.lock_pose = bool(lock_pose)
        self.cursor = 0
        self.applied = []

    def _locked_pose(self, base_entry, fallback_pose):
        if not self.lock_pose or base_entry is None or "pose_pq" not in base_entry:
            return fallback_pose
        p, q = base_entry["pose_pq"]
        return type(fallback_pose)(p, q)

    def _match_plan(self, index, key_name):
        if index in self.swap_plan:
            return self.swap_plan[index]
        if str(index) in self.swap_plan:
            return self.swap_plan[str(index)]
        if key_name in self.swap_plan:
            return self.swap_plan[key_name]
        return None

    def resolve_actor(self, *, pose, modelname, scale, convex, is_static, model_id):
        idx = self.cursor
        self.cursor += 1
        base = self.baseline_spawns[idx] if idx < len(self.baseline_spawns) else None
        out_pose = self._locked_pose(base, pose)
        spec = self._match_plan(idx, modelname)
        out_modelname = modelname
        out_model_id = model_id
        out_scale = scale
        if isinstance(spec, dict) and not is_static:
            out_modelname = spec.get("modelname", out_modelname)
            if "model_id" in spec:
                out_model_id = spec["model_id"]
            if "scale" in spec:
                out_scale = spec["scale"]
        self.applied.append({
            "kind": "actor",
            "index": idx,
            "original_modelname": modelname,
            "original_model_id": int(model_id) if model_id is not None else None,
            "modelname": out_modelname,
            "model_id": int(out_model_id) if out_model_id is not None else None,
            "is_static": bool(is_static),
        })
        return {
            "pose": out_pose,
            "modelname": out_modelname,
            "model_id": out_model_id,
            "scale": out_scale,
        }

    def resolve_box(self, *, pose, half_size, color, is_static, name, texture_id, boxtype):
        idx = self.cursor
        self.cursor += 1
        base = self.baseline_spawns[idx] if idx < len(self.baseline_spawns) else None
        out_pose = self._locked_pose(base, pose)
        spec = self._match_plan(idx, name)
        out_half_size = half_size
        out_color = color
        out_texture_id = texture_id
        if isinstance(spec, dict) and not is_static:
            if "half_size_scale" in spec:
                factor = np.asarray(spec["half_size_scale"], dtype=float)
                out_half_size = (np.asarray(half_size, dtype=float) * factor).tolist()
            elif "half_size" in spec:
                out_half_size = list(spec["half_size"])
            if "color" in spec:
                out_color = tuple(spec["color"])
            if "texture_id" in spec:
                out_texture_id = spec["texture_id"]
        self.applied.append({
            "kind": "box",
            "index": idx,
            "name": name,
            "half_size": [float(v) for v in out_half_size],
            "is_static": bool(is_static),
        })
        return {
            "pose": out_pose,
            "half_size": out_half_size,
            "color": out_color,
            "texture_id": out_texture_id,
        }


def _dtw_path(seq_a, seq_b):
    """Exact Dynamic Time Warping using Euclidean step distance in pure NumPy."""
    a = np.asarray(seq_a, dtype=np.float64)
    b = np.asarray(seq_b, dtype=np.float64)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("Cannot compute DTW on empty trajectories")

    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        di = dist[i - 1]
        prev_row = cost[i - 1]
        curr_row = cost[i]
        for j in range(1, m + 1):
            curr_row[j] = di[j - 1] + min(prev_row[j], curr_row[j - 1], prev_row[j - 1])

    path = []
    i, j = n, m
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        if i == 1 and j == 1:
            break
        candidates = []
        if i > 1 and j > 1:
            candidates.append((cost[i - 1, j - 1], i - 1, j - 1))
        if i > 1:
            candidates.append((cost[i - 1, j], i - 1, j))
        if j > 1:
            candidates.append((cost[i, j - 1], i, j - 1))
        _, i, j = min(candidates, key=lambda item: item[0])
    path.reverse()
    step_dists = np.array([dist[p, q] for p, q in path], dtype=np.float64)
    return path, step_dists


def _active_arms(left_xyz, right_xyz, move_thresh_m=0.015):
    arms = []
    for name, xyz in (("left", left_xyz), ("right", right_xyz)):
        if len(xyz) >= 2:
            disp = np.linalg.norm(xyz - xyz[0], axis=-1).max()
            if disp >= move_thresh_m:
                arms.append(name)
    return arms


def compute_ee_trajectory_similarity(
    base_left_ee, base_right_ee, var_left_ee, var_right_ee, *, thresholds=None,
):
    """Compare two dual-arm end-effector trajectories for Subset-2 pairing."""
    b_left = np.asarray(base_left_ee, dtype=np.float64)[:, :3]
    b_right = np.asarray(base_right_ee, dtype=np.float64)[:, :3]
    v_left = np.asarray(var_left_ee, dtype=np.float64)[:, :3]
    v_right = np.asarray(var_right_ee, dtype=np.float64)[:, :3]

    b_dual = np.concatenate([b_left, b_right], axis=-1)
    v_dual = np.concatenate([v_left, v_right], axis=-1)
    path, step_dists = _dtw_path(b_dual, v_dual)

    # Convert dual-arm 6D Euclidean distance to per-arm RMS distance in meters.
    per_arm_dists = step_dists / np.sqrt(2.0)
    mean_dtw_m = float(np.mean(per_arm_dists))
    max_dtw_m = float(np.max(per_arm_dists))

    base_len = len(b_dual)
    var_len = len(v_dual)
    length_ratio = float(var_len / max(base_len, 1))
    length_ratio_diff = abs(length_ratio - 1.0)

    base_arms = _active_arms(b_left, b_right)
    var_arms = _active_arms(v_left, v_right)
    same_active_arms = base_arms == var_arms

    start_diff_m = float(np.linalg.norm(b_dual[0] - v_dual[0]) / np.sqrt(2.0))
    end_diff_m = float(np.linalg.norm(b_dual[-1] - v_dual[-1]) / np.sqrt(2.0))

    cfg = {
        "max_mean_dtw_m": 0.04,
        "max_length_ratio_diff": 0.25,
        "require_same_active_arms": True,
    }
    if thresholds:
        cfg.update(thresholds)

    passed = (
        mean_dtw_m <= float(cfg["max_mean_dtw_m"])
        and length_ratio_diff <= float(cfg["max_length_ratio_diff"])
        and (same_active_arms or not cfg["require_same_active_arms"])
    )

    return {
        "passed": bool(passed),
        "mean_dtw_m": mean_dtw_m,
        "max_dtw_m": max_dtw_m,
        "start_diff_m": start_diff_m,
        "end_diff_m": end_diff_m,
        "baseline_frames": int(base_len),
        "variant_frames": int(var_len),
        "length_ratio": length_ratio,
        "baseline_active_arms": base_arms,
        "variant_active_arms": var_arms,
        "same_active_arms": bool(same_active_arms),
        "dtw_alignment_pairs": [[int(i), int(j)] for i, j in path],
    }
