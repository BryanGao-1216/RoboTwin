"""SO(3) geometry and cumulative chunk-action computation in pure NumPy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ArmCartesianSlice:
    name: str
    pos_slice: slice
    rot_slice: slice
    gripper_slice: slice


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle rotation vector(s) (..., 3) to 3x3 rotation matrices."""
    rv = np.asarray(rotvec, dtype=np.float64)
    orig_shape = rv.shape[:-1]
    rv_flat = rv.reshape(-1, 3)
    theta = np.linalg.norm(rv_flat, axis=-1)  # (N,)

    # Skew-symmetric matrix K for unit axis (or unnormalized when theta is tiny)
    n = rv_flat.shape[0]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    small = theta < 1e-8

    safe_theta = np.where(small, 1.0, theta)
    axis = rv_flat / safe_theta[:, None]

    kx, ky, kz = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = np.zeros(n, dtype=np.float64)
    K = np.stack([
        np.stack([zeros, -kz, ky], axis=-1),
        np.stack([kz, zeros, -kx], axis=-1),
        np.stack([-ky, kx, zeros], axis=-1),
    ], axis=-2)
    K2 = K @ K

    sin_t = np.sin(theta)[:, None, None]
    one_minus_cos = (1.0 - np.cos(theta))[:, None, None]
    R = eye + sin_t * K + one_minus_cos * K2

    if np.any(small):
        # First-order Rodrigues approximation I + [rv]_x + 0.5 [rv]_x^2
        rx, ry, rz = rv_flat[small, 0], rv_flat[small, 1], rv_flat[small, 2]
        z_s = np.zeros_like(rx)
        K_s = np.stack([
            np.stack([z_s, -rz, ry], axis=-1),
            np.stack([rz, z_s, -rx], axis=-1),
            np.stack([-ry, rx, z_s], axis=-1),
        ], axis=-2)
        R[small] = eye[small] + K_s + 0.5 * (K_s @ K_s)

    return R.reshape(*orig_shape, 3, 3)


def matrix_to_rotvec(matrix: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix(ces) (..., 3, 3) to axis-angle rotvec (..., 3)."""
    R = np.asarray(matrix, dtype=np.float64)
    orig_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    n = R_flat.shape[0]

    trace = R_flat[:, 0, 0] + R_flat[:, 1, 1] + R_flat[:, 2, 2]
    # Off-diagonal skew part: 2 * sin(theta) * axis
    vee = np.stack([
        R_flat[:, 2, 1] - R_flat[:, 1, 2],
        R_flat[:, 0, 2] - R_flat[:, 2, 0],
        R_flat[:, 1, 0] - R_flat[:, 0, 1],
    ], axis=-1)
    # arctan2 is machine-accurate near both 0 and pi (unlike arccos near +-1).
    theta = np.arctan2(0.5 * np.linalg.norm(vee, axis=-1), 0.5 * (trace - 1.0))

    rotvec = np.zeros((n, 3), dtype=np.float64)
    small = theta < 1e-6
    near_pi = theta > (np.pi - 1e-4)
    normal = (~small) & (~near_pi)

    if np.any(normal):
        t = theta[normal]
        scale = (t / (2.0 * np.sin(t)))[:, None]
        rotvec[normal] = vee[normal] * scale

    if np.any(small):
        # theta / (2 sin(theta)) ~ 0.5 + theta^2 / 12
        t = theta[small]
        scale = (0.5 + (t * t) / 12.0)[:, None]
        rotvec[small] = vee[small] * scale

    if np.any(near_pi):
        # Extract unit axis from symmetric part (R + I) / (1 - cos(theta)) = axis axis^T
        for idx in np.flatnonzero(near_pi):
            Rm = R_flat[idx]
            denom = max(1.0 - np.cos(theta[idx]), 1e-12)
            diag = np.maximum((np.diag(Rm) - np.cos(theta[idx])) / denom, 0.0)
            axis = np.sqrt(diag)
            k = int(np.argmax(axis))
            for j in range(3):
                if j != k and (Rm[k, j] + Rm[j, k]) < 0.0:
                    axis[j] = -axis[j]
            norm = np.linalg.norm(axis)
            if norm > 1e-12:
                axis /= norm
            # Keep sign consistent with vee when sin(theta) > 0
            if np.linalg.norm(vee[idx]) > 1e-12 and np.dot(axis, vee[idx]) < 0.0:
                axis = -axis
            rotvec[idx] = axis * theta[idx]

    return rotvec.reshape(*orig_shape, 3)


def relative_rotvec(rotvec_start: np.ndarray, rotvec_end: np.ndarray) -> np.ndarray:
    """Compute exact world-frame total rotation log(R_end @ R_start^T)."""
    R_start = rotvec_to_matrix(rotvec_start)
    R_end = rotvec_to_matrix(rotvec_end)
    R_delta = np.einsum("...ij,...kj->...ik", R_end, R_start)
    return matrix_to_rotvec(R_delta)


def parse_cartesian_layout(state_names: Sequence[str] | None, total_dim: int) -> list[ArmCartesianSlice]:
    """Infer per-arm (xyz, rotvec, gripper) slices from observation.state names."""
    if state_names:
        names = list(state_names)
        if len(names) != total_dim:
            raise ValueError(f"state_names length {len(names)} != state dim {total_dim}")
        arms: list[ArmCartesianSlice] = []
        idx = 0
        while idx < total_dim:
            if idx + 7 > total_dim:
                raise ValueError(f"Unexpected Cartesian state layout at index {idx}: {names}")
            prefix = names[idx].rsplit("_", 1)[0]
            pos_slice = slice(idx, idx + 3)
            rot_slice = slice(idx + 3, idx + 6)
            g_start = idx + 6
            g_end = g_start
            while g_end < total_dim and names[g_end].startswith(f"{prefix}_gripper"):
                g_end += 1
            if g_end == g_start:
                raise ValueError(f"Missing gripper field after rotvec for arm '{prefix}': {names}")
            arms.append(ArmCartesianSlice(prefix, pos_slice, rot_slice, slice(g_start, g_end)))
            idx = g_end
        return arms

    # Fallback when feature names are omitted: infer 1-arm (7D) or 2-arm (14D) layout
    if total_dim == 7:
        return [ArmCartesianSlice("arm", slice(0, 3), slice(3, 6), slice(6, 7))]
    if total_dim == 14:
        return [
            ArmCartesianSlice("left", slice(0, 3), slice(3, 6), slice(6, 7)),
            ArmCartesianSlice("right", slice(7, 10), slice(10, 13), slice(13, 14)),
        ]
    raise ValueError(f"Cannot infer Cartesian arm slices for dim={total_dim} without state_names")


def compute_cumulative_action(
    states: np.ndarray,
    start_indices: np.ndarray,
    end_indices: np.ndarray,
    *,
    action_space: str = "cartesian",
    state_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Compute total start-to-end change over each chunk [start, end].

    For Cartesian space:
      - position: p_end - p_start
      - orientation: exact SO(3) world-frame relative rotvec log(R_end R_start^T)
      - gripper: g_end - g_start
    For joint space:
      - joints: q_end - q_start
    """
    states = np.asarray(states, dtype=np.float64)
    s_idx = np.asarray(start_indices, dtype=np.int64)
    e_idx = np.asarray(end_indices, dtype=np.int64)
    start_s = states[s_idx]
    end_s = states[e_idx]

    if action_space == "joints":
        delta = (end_s - start_s).astype(np.float32)
        if state_names:
            names = [f"d_{name}" for name in state_names]
        else:
            names = [f"d_joint_{i}" for i in range(states.shape[1])]
        return delta, names

    if action_space != "cartesian":
        raise ValueError(f"Unsupported action_space '{action_space}'. Use 'cartesian' or 'joints'.")

    arms = parse_cartesian_layout(state_names, states.shape[1])
    parts = []
    names = []
    for arm in arms:
        d_pos = end_s[:, arm.pos_slice] - start_s[:, arm.pos_slice]
        d_rot = relative_rotvec(start_s[:, arm.rot_slice], end_s[:, arm.rot_slice])
        d_grip = end_s[:, arm.gripper_slice] - start_s[:, arm.gripper_slice]
        parts.extend((d_pos, d_rot, d_grip))
        names.extend(f"{arm.name}_{k}" for k in ("dx", "dy", "dz", "drx", "dry", "drz"))
        grip_width = arm.gripper_slice.stop - arm.gripper_slice.start
        if grip_width == 1:
            names.append(f"{arm.name}_dgripper")
        else:
            names.extend(f"{arm.name}_dgripper_{i}" for i in range(grip_width))
    return np.concatenate(parts, axis=-1).astype(np.float32), names


def compute_active_motion_mask(
    cumulative_actions: np.ndarray,
    *,
    action_space: str = "cartesian",
    state_names: Sequence[str] | None = None,
    pos_thresh_m: float = 0.005,
    rot_thresh_rad: float = 0.035,
    gripper_thresh: float = 0.05,
    joint_thresh_rad: float = 0.02,
) -> np.ndarray:
    """Identify chunks with meaningful physical motion (filters idle pauses)."""
    arr = np.asarray(cumulative_actions, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D cumulative_actions, got shape {arr.shape}")

    if action_space == "joints":
        return np.max(np.abs(arr), axis=-1) >= float(joint_thresh_rad)

    arms = parse_cartesian_layout(state_names, arr.shape[1])
    active = np.zeros(arr.shape[0], dtype=bool)
    for arm in arms:
        pos_norm = np.linalg.norm(arr[:, arm.pos_slice], axis=-1)
        rot_norm = np.linalg.norm(arr[:, arm.rot_slice], axis=-1)
        grip_change = np.max(np.abs(arr[:, arm.gripper_slice]), axis=-1)
        active |= (pos_norm >= pos_thresh_m) | (rot_norm >= rot_thresh_rad) | (grip_change >= gripper_thresh)
    return active


def cartesian_component_indices(
    state_names: Sequence[str] | None,
    total_dim: int,
) -> dict[str, list[int]]:
    """Return index lists for position, rotation, and gripper dimensions."""
    arms = parse_cartesian_layout(state_names, total_dim)
    pos_idx, rot_idx, grip_idx = [], [], []
    for arm in arms:
        pos_idx.extend(range(arm.pos_slice.start, arm.pos_slice.stop))
        rot_idx.extend(range(arm.rot_slice.start, arm.rot_slice.stop))
        grip_idx.extend(range(arm.gripper_slice.start, arm.gripper_slice.stop))
    return {"position": pos_idx, "rotation": rot_idx, "gripper": grip_idx}
