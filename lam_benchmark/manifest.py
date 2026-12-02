"""Deterministic manifest builder: 5-fold source splits + cumulative chunk targets."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import EpisodeTableData, LeRobotBenchmarkDataset
from .geometry import compute_active_motion_mask, compute_cumulative_action
from .protocol import (
    ACTION_SPACE,
    CHUNK_SIZE,
    FILTER_INACTIVE,
    GRIPPER_THRESH,
    N_FOLDS,
    POS_THRESH_M,
    PROTOCOL_VERSION,
    ROT_THRESH_RAD,
    SAMPLE_STRIDE,
    SPLIT_SEED,
    protocol_dict,
)


APP_OOD_CONDITIONS = frozenset({"background", "lighting", "appearance", "robot", "layout"})
VIEW_OOD_CONDITIONS = frozenset({"camera_static"})
COMP_OOD_CONDITIONS = frozenset({"combined", "combined_cam"})


def condition_group(perturbation: str) -> str:
    if perturbation == "baseline":
        return "baseline"
    if perturbation in APP_OOD_CONDITIONS:
        return "app_ood"
    if perturbation in VIEW_OOD_CONDITIONS:
        return "view_ood"
    if perturbation in COMP_OOD_CONDITIONS:
        return "comp_ood"
    return "other_ood"


def _classify_primitive_phase(primitive_segments: list[dict[str, Any]], start_frame: int, end_frame: int) -> str:
    """Assign a coarse motion phase label to chunk [start_frame, end_frame]."""
    if not primitive_segments:
        return "unknown"
    overlapping = []
    for seg in primitive_segments:
        s_f = int(seg.get("start_frame", 0))
        e_f = int(seg.get("end_frame", s_f))
        if max(s_f, start_frame) <= min(e_f, end_frame):
            overlapping.append(seg)
    if not overlapping:
        return "transition"
    actions = {
        act.split(":", 1)[-1]
        for seg in overlapping
        for act in seg.get("actions", ())
    }
    has_move = "move" in actions
    has_gripper = any(a != "move" for a in actions)
    if has_move and has_gripper:
        return "grasp_or_place"
    if has_gripper:
        return "gripper"
    if has_move:
        return "move"
    return "other"


def _assign_stratified_folds(
    source_rows: list[tuple[str, str]],
    n_folds: int,
    seed: int,
) -> dict[str, int]:
    """Deterministically assign each unique source_episode_id to a fold, stratified by task."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    rng = np.random.default_rng(seed)
    by_task: dict[str, list[str]] = {}
    for source_id, task in sorted(set(source_rows)):
        by_task.setdefault(task, []).append(source_id)

    fold_of_source: dict[str, int] = {}
    for task in sorted(by_task):
        sources = list(by_task[task])
        if len(sources) < n_folds:
            raise ValueError(
                f"Task '{task}' only has {len(sources)} source episodes, fewer than n_folds={n_folds}"
            )
        perm = rng.permutation(len(sources))
        for rank, idx in enumerate(perm):
            fold_of_source[sources[int(idx)]] = int(rank % n_folds)
    return fold_of_source


def _head_visual_diff(record: dict[str, Any]) -> tuple[float, float]:
    vdiff = record.get("visual_diff_check") or {}
    head = vdiff.get("cam_head") or vdiff.get("cam_high") or {}
    mean_abs = float(head.get("mean_abs_rgb_diff", 0.0))
    psnr = float(head.get("psnr_db", 99.0))
    return mean_abs, psnr


@dataclass
class BenchmarkManifest:
    meta: dict[str, Any]
    episode_index: np.ndarray           # (N,) int64
    baseline_episode_index: np.ndarray  # (N,) int64
    baseline_sample_index: np.ndarray   # (N,) int64  -> exact paired baseline row in manifest
    source_id_idx: np.ndarray           # (N,) int64
    task_idx: np.ndarray                # (N,) int64
    perturbation_idx: np.ndarray        # (N,) int64
    phase_idx: np.ndarray               # (N,) int64
    fold: np.ndarray                    # (N,) int64
    start_frame: np.ndarray             # (N,) int64
    end_frame: np.ndarray               # (N,) int64
    start_global_index: np.ndarray      # (N,) int64
    end_global_index: np.ndarray        # (N,) int64
    cumulative_action: np.ndarray       # (N, D_a) float32
    head_mean_abs_rgb_diff: np.ndarray  # (N,) float32
    head_psnr_db: np.ndarray            # (N,) float32

    @property
    def num_samples(self) -> int:
        return int(len(self.episode_index))

    @property
    def manifest_sha256(self) -> str:
        return str(self.meta["manifest_sha256"])


def _compute_manifest_digest(arrays: dict[str, np.ndarray], meta_core: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(meta_core, sort_keys=True).encode("utf-8"))
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        digest.update(f"{key}:{arr.dtype.str}:{arr.shape}".encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def build_manifest_from_tables(
    pairing: list[dict[str, Any]],
    episodes: dict[int, EpisodeTableData],
    *,
    state_names: list[str] | None,
    instructions_by_episode: dict[int, str] | None = None,
    fps: int = 15,
    out_dir: str | Path | None = None,
) -> BenchmarkManifest:
    """Build deterministic paired chunk manifest under the frozen benchmark protocol."""
    chunk_size = CHUNK_SIZE
    sample_stride = SAMPLE_STRIDE
    action_space = ACTION_SPACE
    n_folds = N_FOLDS
    split_seed = SPLIT_SEED
    filter_inactive = FILTER_INACTIVE
    pos_thresh_m = POS_THRESH_M
    rot_thresh_rad = ROT_THRESH_RAD
    gripper_thresh = GRIPPER_THRESH

    # Only exact_replay episodes are paired 1-to-1 frame-by-frame.
    exact_records = [r for r in pairing if r.get("subset", "exact_replay") == "exact_replay"]
    if not exact_records:
        raise ValueError("No exact_replay records found in pairing metadata")

    records_by_source: dict[str, list[dict[str, Any]]] = {}
    for rec in exact_records:
        records_by_source.setdefault(str(rec["source_episode_id"]), []).append(rec)

    source_pairs = [(sid, str(recs[0]["task"])) for sid, recs in records_by_source.items()]
    fold_of_source = _assign_stratified_folds(source_pairs, n_folds=n_folds, seed=split_seed)

    source_ids_vocab = sorted(records_by_source.keys())
    source_id_to_idx = {s: i for i, s in enumerate(source_ids_vocab)}
    tasks_vocab = sorted({str(r["task"]) for r in exact_records})
    task_to_idx = {t: i for i, t in enumerate(tasks_vocab)}
    perts_vocab = ["baseline"] + sorted({str(r["perturbation"]) for r in exact_records if r["perturbation"] != "baseline"})
    pert_to_idx = {p: i for i, p in enumerate(perts_vocab)}
    phases_vocab = ["move", "grasp_or_place", "gripper", "transition", "other", "unknown"]
    phase_to_idx = {p: i for i, p in enumerate(phases_vocab)}

    rows_ep: list[int] = []
    rows_base_ep: list[int] = []
    rows_base_sample: list[int] = []
    rows_src: list[int] = []
    rows_task: list[int] = []
    rows_pert: list[int] = []
    rows_phase: list[int] = []
    rows_fold: list[int] = []
    rows_sf: list[int] = []
    rows_ef: list[int] = []
    rows_sgi: list[int] = []
    rows_egi: list[int] = []
    rows_action: list[np.ndarray] = []
    rows_vdiff_mae: list[float] = []
    rows_vdiff_psnr: list[float] = []

    total_candidate_chunks = 0
    total_active_chunks = 0
    action_dim_names: list[str] | None = None
    active_state_names = state_names

    for source_id in source_ids_vocab:
        group_recs = sorted(
            records_by_source[source_id],
            key=lambda r: (0 if r["perturbation"] == "baseline" else 1, str(r["perturbation"])),
        )
        baseline_rec = group_recs[0]
        if baseline_rec["perturbation"] != "baseline":
            raise ValueError(f"Missing baseline record for source '{source_id}'")

        base_ep_idx = int(baseline_rec["episode_index"])
        base_table = episodes[base_ep_idx]
        base_states = base_table.states
        if base_states is None:
            raise ValueError(f"Missing '{action_space}' states in episode {base_ep_idx}")

        num_frames = len(base_states)
        if num_frames <= chunk_size:
            continue

        starts = np.arange(0, num_frames - chunk_size, sample_stride, dtype=np.int64)
        ends = starts + chunk_size
        total_candidate_chunks += len(starts)

        cum_actions, dim_names = compute_cumulative_action(
            base_states, starts, ends,
            action_space=action_space,
            state_names=active_state_names,
        )
        if action_dim_names is None:
            action_dim_names = dim_names

        if filter_inactive:
            mask = compute_active_motion_mask(
                cum_actions,
                action_space=action_space,
                state_names=active_state_names,
                pos_thresh_m=pos_thresh_m,
                rot_thresh_rad=rot_thresh_rad,
                gripper_thresh=gripper_thresh,
            )
            starts = starts[mask]
            ends = ends[mask]
            cum_actions = cum_actions[mask]

        if len(starts) == 0:
            continue
        total_active_chunks += len(starts)

        primitives = baseline_rec.get("primitive_segments") or []
        chunk_phases = [
            phase_to_idx[_classify_primitive_phase(primitives, int(s), int(e))]
            for s, e in zip(starts, ends)
        ]

        s_id_num = source_id_to_idx[source_id]
        t_num = task_to_idx[str(baseline_rec["task"])]
        f_num = fold_of_source[source_id]

        base_sample_offset = len(rows_ep)
        n_chunks = len(starts)

        for rec in group_recs:
            ep_idx = int(rec["episode_index"])
            ep_table = episodes[ep_idx]
            if len(ep_table.states) != num_frames:
                raise ValueError(
                    f"Frame length mismatch between baseline ({num_frames}) and "
                    f"episode {ep_idx} ({len(ep_table.states)}) in {source_id}"
                )
            p_num = pert_to_idx[str(rec["perturbation"])]
            v_mae, v_psnr = _head_visual_diff(rec)

            for k in range(n_chunks):
                s_f = int(starts[k])
                e_f = int(ends[k])
                rows_ep.append(ep_idx)
                rows_base_ep.append(base_ep_idx)
                rows_base_sample.append(base_sample_offset + k)
                rows_src.append(s_id_num)
                rows_task.append(t_num)
                rows_pert.append(p_num)
                rows_phase.append(chunk_phases[k])
                rows_fold.append(f_num)
                rows_sf.append(s_f)
                rows_ef.append(e_f)
                rows_sgi.append(int(ep_table.global_indices[s_f]))
                rows_egi.append(int(ep_table.global_indices[e_f]))
                rows_action.append(cum_actions[k])
                rows_vdiff_mae.append(v_mae)
                rows_vdiff_psnr.append(v_psnr)

    if not rows_ep:
        raise ValueError("Manifest contains 0 active chunks. Check chunk_size and motion thresholds.")

    arrays = {
        "episode_index": np.asarray(rows_ep, dtype=np.int64),
        "baseline_episode_index": np.asarray(rows_base_ep, dtype=np.int64),
        "baseline_sample_index": np.asarray(rows_base_sample, dtype=np.int64),
        "source_id_idx": np.asarray(rows_src, dtype=np.int64),
        "task_idx": np.asarray(rows_task, dtype=np.int64),
        "perturbation_idx": np.asarray(rows_pert, dtype=np.int64),
        "phase_idx": np.asarray(rows_phase, dtype=np.int64),
        "fold": np.asarray(rows_fold, dtype=np.int64),
        "start_frame": np.asarray(rows_sf, dtype=np.int64),
        "end_frame": np.asarray(rows_ef, dtype=np.int64),
        "start_global_index": np.asarray(rows_sgi, dtype=np.int64),
        "end_global_index": np.asarray(rows_egi, dtype=np.int64),
        "cumulative_action": np.stack(rows_action, axis=0).astype(np.float32),
        "head_mean_abs_rgb_diff": np.asarray(rows_vdiff_mae, dtype=np.float32),
        "head_psnr_db": np.asarray(rows_vdiff_psnr, dtype=np.float32),
    }

    ep_instructions = {
        str(int(r["episode_index"])): (
            instructions_by_episode.get(int(r["episode_index"]), str(r["task"]))
            if instructions_by_episode else str(r["task"])
        )
        for r in exact_records
    }

    meta_core = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol": protocol_dict(),
        "fps": int(fps),
        "chunk_size": int(chunk_size),
        "sample_stride": int(sample_stride),
        "action_space": action_space,
        "action_dim_names": action_dim_names or [],
        "state_names": active_state_names,
        "n_folds": int(n_folds),
        "split_seed": int(split_seed),
        "filter_inactive": bool(filter_inactive),
        "source_ids": source_ids_vocab,
        "tasks": tasks_vocab,
        "perturbations": perts_vocab,
        "phases": phases_vocab,
        "num_source_episodes": len(source_ids_vocab),
        "num_total_episodes": len(exact_records),
        "num_samples": len(rows_ep),
        "num_candidate_source_chunks": int(total_candidate_chunks),
        "num_active_source_chunks": int(total_active_chunks),
        "active_chunk_ratio": round(float(total_active_chunks / max(total_candidate_chunks, 1)), 4),
    }
    meta = dict(meta_core)
    meta["manifest_sha256"] = _compute_manifest_digest(arrays, meta_core)
    meta["episode_instructions"] = ep_instructions

    manifest = BenchmarkManifest(meta=meta, **arrays)
    if out_dir is not None:
        save_manifest(manifest, out_dir)
    return manifest


def build_manifest(
    dataset_root: str | Path,
    out_dir: str | Path,
) -> BenchmarkManifest:
    """Load a LeRobot v3 dataset and write manifest.npz + manifest_meta.json under the frozen protocol."""
    ds = LeRobotBenchmarkDataset(dataset_root)
    episodes = ds.load_episode_tables()
    instructions = {
        ep_idx: ds.instruction_for_episode(ep_idx, ep_data.task_index)
        for ep_idx, ep_data in episodes.items()
    }
    return build_manifest_from_tables(
        ds.pairing,
        episodes,
        state_names=ds.feature_names("observation.state"),
        instructions_by_episode=instructions,
        fps=ds.fps,
        out_dir=out_dir,
    )


def save_manifest(manifest: BenchmarkManifest, out_dir: str | Path) -> None:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target / "manifest.npz",
        episode_index=manifest.episode_index,
        baseline_episode_index=manifest.baseline_episode_index,
        baseline_sample_index=manifest.baseline_sample_index,
        source_id_idx=manifest.source_id_idx,
        task_idx=manifest.task_idx,
        perturbation_idx=manifest.perturbation_idx,
        phase_idx=manifest.phase_idx,
        fold=manifest.fold,
        start_frame=manifest.start_frame,
        end_frame=manifest.end_frame,
        start_global_index=manifest.start_global_index,
        end_global_index=manifest.end_global_index,
        cumulative_action=manifest.cumulative_action,
        head_mean_abs_rgb_diff=manifest.head_mean_abs_rgb_diff,
        head_psnr_db=manifest.head_psnr_db,
    )
    with (target / "manifest_meta.json").open("w", encoding="utf-8") as f:
        json.dump(manifest.meta, f, indent=2, ensure_ascii=False)


def load_manifest(manifest_dir: str | Path) -> BenchmarkManifest:
    target = Path(manifest_dir)
    with (target / "manifest_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    data = np.load(target / "manifest.npz")
    return BenchmarkManifest(
        meta=meta,
        episode_index=data["episode_index"],
        baseline_episode_index=data["baseline_episode_index"],
        baseline_sample_index=data["baseline_sample_index"],
        source_id_idx=data["source_id_idx"],
        task_idx=data["task_idx"],
        perturbation_idx=data["perturbation_idx"],
        phase_idx=data["phase_idx"],
        fold=data["fold"],
        start_frame=data["start_frame"],
        end_frame=data["end_frame"],
        start_global_index=data["start_global_index"],
        end_global_index=data["end_global_index"],
        cumulative_action=data["cumulative_action"],
        head_mean_abs_rgb_diff=data["head_mean_abs_rgb_diff"],
        head_psnr_db=data["head_psnr_db"],
    )
