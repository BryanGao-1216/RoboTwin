"""Minimal LAM adapter interface and episode-batched feature extraction."""
from __future__ import annotations

from abc import ABC, abstractmethod
import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import LeRobotBenchmarkDataset
from .manifest import BenchmarkManifest, load_manifest


class BaseLAMAdapter(ABC):
    """Subclass this interface to evaluate any LAM or LAM-pretrained VLM.

    Attributes:
        name: Human-readable model identifier written into reports.
        cameras: LeRobot camera keys to feed into `encode_batch`.
            Default single-view third-person: `("observation.images.cam_high",)`.
            Multi-view example:
            `("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")`.
        input_mode:
            - `"pair"`: batch provides `images_start[cam]` and `images_end[cam]` of shape `(B, H, W, 3)` uint8.
            - `"clip"`: batch provides `clips[cam]` of shape `(B, chunk_size + 1, H, W, 3)` uint8.
    """

    name: str = "custom_lam"
    cameras: tuple[str, ...] = ("observation.images.cam_high",)
    input_mode: str = "pair"

    @abstractmethod
    def encode_batch(self, batch: dict[str, Any]) -> np.ndarray | dict[str, np.ndarray]:
        """Encode a batch of chunk observations into latent action vectors.

        Args:
            batch: Dictionary with keys:
                - `"instructions"`: list[str] of length B
                - `"tasks"`: list[str] of length B
                - `"chunk_size"`: int
                - `"cameras"`: tuple[str, ...]
                - If `input_mode == "pair"`:
                    `"images_start"`: dict[cam -> ndarray(B, H, W, 3) uint8]
                    `"images_end"`: dict[cam -> ndarray(B, H, W, 3) uint8]
                - If `input_mode == "clip"`:
                    `"clips"`: dict[cam -> ndarray(B, chunk_size + 1, H, W, 3) uint8]

        Returns:
            Either:
              - `np.ndarray` of shape `(B, D)` (continuous latent actions, or quantized codebook embeddings `z_q`), OR
              - `dict` with `"latent"` of shape `(B, D)` and optional `"tokens"` of shape `(B, L)` (int64) for VQ-LAMs.
        """

    def close(self) -> None:
        """Optional resource cleanup hook called after extraction completes."""


def load_adapter(spec: str, kwargs: dict[str, Any] | None = None) -> BaseLAMAdapter:
    """Load an adapter class from 'pkg.module:ClassName' or '/path/to/file.py:ClassName'."""
    if ":" not in spec:
        raise ValueError(f"Adapter spec must be 'module_or_path:ClassName', got '{spec}'")
    target, attr = spec.rsplit(":", 1)
    if target.endswith(".py") or Path(target).is_file():
        path = Path(target).expanduser().resolve()
        mod_spec = importlib.util.spec_from_file_location(f"_lam_adapter_{path.stem}", path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Unable to load adapter file: {path}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    cls_or_fn = getattr(module, attr)
    adapter = cls_or_fn(**(kwargs or {}))
    if not isinstance(adapter, BaseLAMAdapter):
        raise TypeError(f"Loaded adapter '{spec}' must subclass BaseLAMAdapter, got {type(adapter)}")
    return adapter


def _normalize_adapter_output(raw: Any, batch_size: int) -> tuple[np.ndarray, np.ndarray | None]:
    tokens = None
    if isinstance(raw, dict):
        if "latent" not in raw:
            raise ValueError(f"Adapter dict output must contain key 'latent', got {list(raw.keys())}")
        latent = raw["latent"]
        tokens = raw.get("tokens")
    else:
        latent = raw

    if hasattr(latent, "detach"):
        latent = latent.detach().cpu().numpy()
    latent_arr = np.asarray(latent, dtype=np.float32)
    if latent_arr.ndim == 3 and latent_arr.shape[0] == batch_size:
        # Flatten multi-token latent sequence (B, L, d) -> (B, L*d)
        latent_arr = latent_arr.reshape(batch_size, -1)
    if latent_arr.ndim != 2 or latent_arr.shape[0] != batch_size:
        raise ValueError(f"Expected latent shape ({batch_size}, D), got {latent_arr.shape}")
    if not np.isfinite(latent_arr).all():
        raise ValueError("Adapter returned non-finite latent values (NaN or Inf)")

    tokens_arr = None
    if tokens is not None:
        if hasattr(tokens, "detach"):
            tokens = tokens.detach().cpu().numpy()
        tokens_arr = np.asarray(tokens, dtype=np.int64)
        if tokens_arr.ndim == 1:
            tokens_arr = tokens_arr[:, None]
        if tokens_arr.ndim != 2 or tokens_arr.shape[0] != batch_size:
            raise ValueError(f"Expected tokens shape ({batch_size}, L), got {tokens_arr.shape}")

    return latent_arr, tokens_arr


def save_feature_cache(
    output_path: str | Path,
    latents: np.ndarray,
    *,
    manifest_sha256: str,
    adapter_name: str,
    cameras: tuple[str, ...] | list[str] = (),
    input_mode: str = "pair",
    tokens: np.ndarray | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save extracted latent actions aligned 1-to-1 with manifest rows."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    latents = np.asarray(latents, dtype=np.float32)
    meta = {
        "adapter_name": str(adapter_name),
        "cameras": list(cameras),
        "input_mode": str(input_mode),
        "manifest_sha256": str(manifest_sha256),
        "num_samples": int(latents.shape[0]),
        "latent_dim": int(latents.shape[1]),
        "has_tokens": tokens is not None,
    }
    if extra_meta:
        meta.update(extra_meta)
    payload: dict[str, Any] = {
        "latents": latents,
        "meta_json": np.asarray(json.dumps(meta, ensure_ascii=False)),
    }
    if tokens is not None:
        payload["tokens"] = np.asarray(tokens, dtype=np.int64)
    np.savez_compressed(out, **payload)
    return out


def load_feature_cache(
    feature_path: str | Path,
    manifest: BenchmarkManifest | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Load cached latent features and verify alignment with the manifest."""
    path = Path(feature_path)
    if not path.is_file():
        raise FileNotFoundError(f"Feature cache not found: {path}")
    data = np.load(path, allow_pickle=False)
    if "latents" not in data:
        raise ValueError(f"Feature cache {path} is missing required 'latents' array")
    latents = np.asarray(data["latents"], dtype=np.float32)
    tokens = np.asarray(data["tokens"], dtype=np.int64) if "tokens" in data else None
    meta: dict[str, Any] = {}
    if "meta_json" in data:
        meta = json.loads(str(data["meta_json"].item()))

    if latents.ndim != 2:
        raise ValueError(f"Expected 2D latents (N, D), got {latents.shape}")
    if not np.isfinite(latents).all():
        raise ValueError(f"Feature cache {path} contains NaN or Inf values")

    if manifest is not None:
        if len(latents) != manifest.num_samples:
            raise ValueError(
                f"Feature count ({len(latents)}) does not match manifest samples ({manifest.num_samples})"
            )
        cached_sha = meta.get("manifest_sha256")
        if cached_sha and cached_sha != manifest.manifest_sha256:
            raise ValueError(
                f"Feature cache manifest_sha256 ({cached_sha[:12]}...) does not match "
                f"loaded manifest ({manifest.manifest_sha256[:12]}...). Re-extract features."
            )
    return latents, tokens, meta


def extract_features(
    adapter: BaseLAMAdapter,
    dataset_root: str | Path,
    manifest_dir: str | Path,
    output_path: str | Path,
    *,
    batch_size: int = 32,
    show_progress: bool = True,
) -> Path:
    """Extract latent actions episode-by-episode (decoding each frame at most once)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if adapter.input_mode not in ("pair", "clip"):
        raise ValueError(f"Unsupported adapter.input_mode '{adapter.input_mode}'. Use 'pair' or 'clip'.")

    manifest = load_manifest(manifest_dir)
    ds = LeRobotBenchmarkDataset(dataset_root)
    cameras = tuple(adapter.cameras)
    available = set(ds.available_cameras())
    missing_cams = [c for c in cameras if c not in available]
    if missing_cams:
        raise ValueError(f"Requested cameras {missing_cams} not in dataset cameras {sorted(available)}")

    chunk_size = int(manifest.meta["chunk_size"])
    tasks_vocab = manifest.meta["tasks"]
    instructions_map = manifest.meta.get("episode_instructions", {})

    # Group manifest row indices by episode so each required frame is decoded once.
    rows_by_episode: dict[int, list[int]] = {}
    for row_idx, ep_idx in enumerate(manifest.episode_index.tolist()):
        rows_by_episode.setdefault(int(ep_idx), []).append(row_idx)

    episode_ids = sorted(rows_by_episode.keys())
    iterator = episode_ids
    if show_progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(episode_ids, desc=f"Extracting [{adapter.name}]")
        except ImportError:
            pass

    all_latents: np.ndarray | None = None
    all_tokens: np.ndarray | None = None

    try:
        for ep_idx in iterator:
            row_indices = rows_by_episode[ep_idx]
            needed_globals: set[int] = set()
            for r in row_indices:
                s_g = int(manifest.start_global_index[r])
                e_g = int(manifest.end_global_index[r])
                if adapter.input_mode == "pair":
                    needed_globals.add(s_g)
                    needed_globals.add(e_g)
                else:
                    for g in range(s_g, e_g + 1):
                        needed_globals.add(g)

            sorted_globals = sorted(needed_globals)
            decoded = ds.load_frames_by_global_indices(sorted_globals, cameras)
            g_to_pos = {g: i for i, g in enumerate(sorted_globals)}

            ep_instr = str(instructions_map.get(str(ep_idx), ""))

            for offset in range(0, len(row_indices), batch_size):
                batch_rows = row_indices[offset:offset + batch_size]
                bsz = len(batch_rows)
                batch: dict[str, Any] = {
                    "instructions": [ep_instr] * bsz,
                    "tasks": [tasks_vocab[int(manifest.task_idx[r])] for r in batch_rows],
                    "chunk_size": chunk_size,
                    "cameras": cameras,
                }
                if adapter.input_mode == "pair":
                    s_pos = [g_to_pos[int(manifest.start_global_index[r])] for r in batch_rows]
                    e_pos = [g_to_pos[int(manifest.end_global_index[r])] for r in batch_rows]
                    batch["images_start"] = {cam: decoded[cam][s_pos] for cam in cameras}
                    batch["images_end"] = {cam: decoded[cam][e_pos] for cam in cameras}
                else:
                    clips_by_cam = {}
                    for cam in cameras:
                        cam_frames = decoded[cam]
                        clips = []
                        for r in batch_rows:
                            s_g = int(manifest.start_global_index[r])
                            e_g = int(manifest.end_global_index[r])
                            pos = [g_to_pos[g] for g in range(s_g, e_g + 1)]
                            clips.append(cam_frames[pos])
                        clips_by_cam[cam] = np.stack(clips, axis=0)
                    batch["clips"] = clips_by_cam

                lat_b, tok_b = _normalize_adapter_output(adapter.encode_batch(batch), bsz)
                if all_latents is None:
                    all_latents = np.empty((manifest.num_samples, lat_b.shape[1]), dtype=np.float32)
                if tok_b is not None and all_tokens is None:
                    all_tokens = np.empty((manifest.num_samples, tok_b.shape[1]), dtype=np.int64)

                all_latents[batch_rows] = lat_b
                if tok_b is not None and all_tokens is not None:
                    all_tokens[batch_rows] = tok_b
    finally:
        adapter.close()

    if all_latents is None:
        raise RuntimeError("No features were extracted from manifest")

    return save_feature_cache(
        output_path,
        all_latents,
        manifest_sha256=manifest.manifest_sha256,
        adapter_name=adapter.name,
        cameras=cameras,
        input_mode=adapter.input_mode,
        tokens=all_tokens,
    )
