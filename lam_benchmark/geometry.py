"""SO(3) geometry and dual-arm Piper 14D cumulative chunk-action computation in pure NumPy."""
from __future__ import annotations

import numpy as np

from .protocol import (
    GRIPPER_THRESH,
    POS_THRESH_M,
    ROT_THRESH_RAD,
    STATE_DIM,
)


# Fixed dual-arm Piper 14D layout:
#   left:  pos [0:3], rotvec [3:6], gripper [6:7]
#   right: pos [7:10], rotvec [10:13], gripper [13:14]
ARM_SLICES = (
    (slice(0, 3), slice(3, 6), slice(6, 7)),
    (slice(7, 10), slice(10, 13), slice(13, 14)),
)
POSE_INDICES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_INDICES = [6, 13]
# Component indices within the 12D continuous pose vector [left_dp, left_drot, right_dp, right_drot]
POSE_COMPONENT_INDICES = {
    "position": [0, 1, 2, 6, 7, 8],
    "rotation": [3, 4, 5, 9, 10, 11],
}


def gripper_delta_to_class(dgrip: np.ndarray) -> np.ndarray:
    """Map gripper delta in [-1, 1] to 3 discrete classes: 0=close (<-0.5), 1=hold, 2=open (>0.5)."""
    arr = np.asarray(dgrip, dtype=np.float64)
    cls = np.ones(arr.shape, dtype=np.int64)
    cls[arr < -0.5] = 0
    cls[arr > 0.5] = 2
    return cls


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle rotation vector(s) (..., 3) to 3x3 rotation matrices."""
    rv = np.asarray(rotvec, dtype=np.float64)
    orig_shape = rv.shape[:-1]
    rv_flat = rv.reshape(-1, 3)
    theta = np.linalg.norm(rv_flat, axis=-1)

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
        t = theta[small]
        scale = (0.5 + (t * t) / 12.0)[:, None]
        rotvec[small] = vee[small] * scale

    if np.any(near_pi):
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


def compute_cumulative_action(
    states: np.ndarray,
    start_indices: np.ndarray,
    end_indices: np.ndarray,
) -> np.ndarray:
    """Compute 14D dual-arm Piper Cartesian cumulative change over each chunk [start, end]."""
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != STATE_DIM:
        raise ValueError(f"Expected 14D dual-arm Piper Cartesian state, got shape {states.shape}")
    s_idx = np.asarray(start_indices, dtype=np.int64)
    e_idx = np.asarray(end_indices, dtype=np.int64)
    start_s = states[s_idx]
    end_s = states[e_idx]

    parts = []
    for pos_sl, rot_sl, grip_sl in ARM_SLICES:
        parts.append(end_s[:, pos_sl] - start_s[:, pos_sl])
        parts.append(relative_rotvec(start_s[:, rot_sl], end_s[:, rot_sl]))
        parts.append(end_s[:, grip_sl] - start_s[:, grip_sl])
    return np.concatenate(parts, axis=-1).astype(np.float32)


def compute_active_motion_mask(cumulative_actions: np.ndarray) -> np.ndarray:
    """Identify chunks with meaningful dual-arm physical motion (filters idle pauses)."""
    arr = np.asarray(cumulative_actions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != STATE_DIM:
        raise ValueError(f"Expected 14D cumulative_actions, got shape {arr.shape}")

    active = np.zeros(arr.shape[0], dtype=bool)
    for pos_sl, rot_sl, grip_sl in ARM_SLICES:
        pos_norm = np.linalg.norm(arr[:, pos_sl], axis=-1)
        rot_norm = np.linalg.norm(arr[:, rot_sl], axis=-1)
        grip_change = np.max(np.abs(arr[:, grip_sl]), axis=-1)
        active |= (
            (pos_norm >= POS_THRESH_M)
            | (rot_norm >= ROT_THRESH_RAD)
            | (grip_change >= GRIPPER_THRESH)
        )
    return active
