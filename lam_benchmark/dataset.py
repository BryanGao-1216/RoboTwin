"""LeRobot v3 + pairing.jsonl dataset reader for LAM benchmarking."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass
class EpisodeTableData:
    episode_index: int
    global_indices: np.ndarray
    frame_indices: np.ndarray
    states: np.ndarray
    joint_states: np.ndarray | None
    task_index: int | None


class LeRobotBenchmarkDataset:
    """Lightweight reader over a RoboTwin paired LeRobot v3 dataset directory."""

    def __init__(self, dataset_root: str | Path):
        self.root = Path(dataset_root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.root}")

        info_path = self.root / "meta/info.json"
        pairing_path = self.root / "meta/pairing.jsonl"
        if not info_path.is_file():
            raise FileNotFoundError(f"Missing LeRobot v3 metadata: {info_path}")
        if not pairing_path.is_file():
            raise FileNotFoundError(f"Missing paired benchmark metadata: {pairing_path}")

        with info_path.open("r", encoding="utf-8") as f:
            self.info: dict[str, Any] = json.load(f)

        self.pairing: list[dict[str, Any]] = []
        with pairing_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.pairing.append(json.loads(line))
        self.pairing.sort(key=lambda r: int(r["episode_index"]))
        self.pairing_by_episode: dict[int, dict[str, Any]] = {
            int(r["episode_index"]): r for r in self.pairing
        }

        self.fps: int = int(self.info.get("fps", 15))
        self.features: dict[str, Any] = self.info.get("features", {})
        self._tasks_by_index: dict[int, str] = self._load_tasks_table()
        self._lerobot_dataset = None

    def _load_tasks_table(self) -> dict[int, str]:
        tasks_parquet = self.root / "meta/tasks.parquet"
        if tasks_parquet.is_file():
            import pyarrow.parquet as pq
            table = pq.read_table(tasks_parquet)
            cols = set(table.column_names)
            if "task_index" in cols and "task" in cols:
                return {
                    int(i): str(t)
                    for i, t in zip(table["task_index"].to_pylist(), table["task"].to_pylist())
                }
            # LeRobot v3 sometimes stores task string as pandas index column
            if "task_index" in cols:
                other = [c for c in table.column_names if c != "task_index"]
                if other:
                    return {
                        int(i): str(t)
                        for i, t in zip(table["task_index"].to_pylist(), table[other[0]].to_pylist())
                    }
        tasks_jsonl = self.root / "meta/tasks.jsonl"
        if tasks_jsonl.is_file():
            mapping = {}
            with tasks_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        mapping[int(row["task_index"])] = str(row["task"])
            return mapping
        return {}

    def feature_names(self, feature_key: str) -> list[str] | None:
        spec = self.features.get(feature_key, {})
        names = spec.get("names")
        if isinstance(names, list) and names:
            if len(names) == 1 and isinstance(names[0], list):
                return [str(v) for v in names[0]]
            if all(isinstance(v, str) for v in names):
                return list(names)
        return None

    def available_cameras(self) -> list[str]:
        return sorted(
            key for key in self.features
            if key.startswith("observation.images.")
        )

    def load_episode_tables(self) -> dict[int, EpisodeTableData]:
        """Load state and frame index arrays for all episodes from parquet files."""
        import pyarrow.parquet as pq

        parquet_files = sorted((self.root / "data").rglob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found under {self.root / 'data'}")

        buckets: dict[int, list[dict[str, Any]]] = {}
        has_joints = "observation.state.joints" in self.features

        columns = ["episode_index", "frame_index", "index", "observation.state"]
        if has_joints:
            columns.append("observation.state.joints")

        for path in parquet_files:
            schema_names = set(pq.read_schema(path).names)
            read_cols = [c for c in columns if c in schema_names]
            if "task_index" in schema_names:
                read_cols.append("task_index")
            table = pq.read_table(path, columns=read_cols)

            ep_col = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
            fr_col = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
            gl_col = (
                np.asarray(table["index"].to_pylist(), dtype=np.int64)
                if "index" in read_cols else np.arange(len(ep_col), dtype=np.int64)
            )
            st_col = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            jt_col = (
                np.asarray(table["observation.state.joints"].to_pylist(), dtype=np.float32)
                if "observation.state.joints" in read_cols else None
            )
            ti_col = (
                np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
                if "task_index" in read_cols else None
            )

            unique_eps = np.unique(ep_col)
            for ep in unique_eps:
                mask = ep_col == ep
                buckets.setdefault(int(ep), []).append({
                    "frame_index": fr_col[mask],
                    "global_index": gl_col[mask],
                    "state": st_col[mask],
                    "joint_state": jt_col[mask] if jt_col is not None else None,
                    "task_index": int(ti_col[mask][0]) if ti_col is not None else None,
                })

        episodes: dict[int, EpisodeTableData] = {}
        for ep, chunks in buckets.items():
            fr = np.concatenate([c["frame_index"] for c in chunks], axis=0)
            gl = np.concatenate([c["global_index"] for c in chunks], axis=0)
            st = np.concatenate([c["state"] for c in chunks], axis=0)
            jt = (
                np.concatenate([c["joint_state"] for c in chunks], axis=0)
                if all(c["joint_state"] is not None for c in chunks) else None
            )
            order = np.argsort(fr, kind="stable")
            episodes[ep] = EpisodeTableData(
                episode_index=ep,
                global_indices=gl[order],
                frame_indices=fr[order],
                states=st[order],
                joint_states=jt[order] if jt is not None else None,
                task_index=chunks[0]["task_index"],
            )
        return episodes

    def instruction_for_episode(self, episode_index: int, task_index: int | None = None) -> str:
        if task_index is not None and task_index in self._tasks_by_index:
            return self._tasks_by_index[task_index]
        record = self.pairing_by_episode.get(episode_index, {})
        return str(record.get("task", ""))

    def _get_lerobot_dataset(self):
        if self._lerobot_dataset is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            repo_id = self.info.get("repo_id") or self.root.name
            self._lerobot_dataset = LeRobotDataset(repo_id=repo_id, root=self.root)
        return self._lerobot_dataset

    def load_frames_by_global_indices(
        self,
        global_indices: Sequence[int],
        cameras: Sequence[str],
    ) -> dict[str, np.ndarray]:
        """Decode RGB frames (N, H, W, 3) uint8 for requested global dataset indices."""
        ds = self._get_lerobot_dataset()
        out: dict[str, list[np.ndarray]] = {cam: [] for cam in cameras}
        for g_idx in global_indices:
            sample = ds[int(g_idx)]
            for cam in cameras:
                if cam not in sample:
                    raise KeyError(f"Camera '{cam}' not found in LeRobot sample. Available: {list(sample.keys())}")
                img = sample[cam]
                # Convert torch.Tensor (C, H, W) float [0, 1] or uint8 to (H, W, 3) uint8
                if hasattr(img, "detach"):
                    img = img.detach().cpu().numpy()
                arr = np.asarray(img)
                if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np.transpose(arr, (1, 2, 0))
                if np.issubdtype(arr.dtype, np.floating):
                    arr = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8, copy=False)
                out[cam].append(arr)
        return {cam: np.stack(frames, axis=0) for cam, frames in out.items()}
