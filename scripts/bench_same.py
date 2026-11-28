"""On-disk contract shared by SAME collection and LeRobot conversion."""
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "env_cfg/bench_same.yml"
CONDITIONS = ("background", "lighting", "camera_static", "appearance", "robot", "layout")
MATERIAL_CONDITIONS = {"background", "appearance", "robot"}
MATERIAL_RENDER_VERSION = 2


def needs_material_refresh(record):
    return (record["perturbation"] in MATERIAL_CONDITIONS
            and record.get("material_render_version", 1) < MATERIAL_RENDER_VERSION)


def _names(values, key):
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"{key} must be a YAML list of names")
    names = [v.replace("-", "_") for v in values]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[a-z0-9_]+", v) for v in names):
        raise ValueError(f"Invalid or duplicate names in {key}: {values}")
    return names


def load_config(path=CONFIG):
    with Path(path).open() as f:
        cfg = yaml.safe_load(f)
    cfg["gen_task"] = _names(cfg["gen_task"], "gen_task")
    if not cfg["gen_task"]:
        raise ValueError("gen_task is empty")
    for name in cfg["gen_task"]:
        if not (ROOT / "envs" / f"{name}.py").is_file():
            raise ValueError(f"Unknown RoboTwin task: {name}")
    selected = _names(cfg["perturbations"], "perturbations")
    unknown = set(selected) - {"baseline", *CONDITIONS}
    if unknown:
        raise ValueError(f"Unknown perturbations {sorted(unknown)}. Choose from {CONDITIONS}")
    cfg["conditions"] = ["baseline", *(c for c in selected if c != "baseline")]
    for name in ("episode_num", "fps", "seed"):
        if type(cfg[name]) is not int or cfg[name] < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid {name}: {cfg[name]}")
    embodiment = cfg["embodiment"]
    if not isinstance(embodiment, list) or len(embodiment) not in (1, 3):
        raise ValueError("Use [dual-arm robot] or [left robot, right robot, spacing] for embodiment")
    robot_name = "+".join(embodiment[:2])
    cfg["embodiment_dir"] = re.sub(r"[^A-Za-z0-9_]+", "_", robot_name).lower()
    cfg["root"] = (ROOT / Path(cfg["save_path"]).expanduser()).resolve()
    return cfg


def source_directory(cfg, task, index):
    return Path("bench_same", task, cfg["embodiment_dir"], "data", f"episode_{index:07d}")


def capture_settings(cfg):
    return {k: cfg[k] for k in ("seed", "fps", "camera", "embodiment")}


def trajectory_digest(h5):
    digest = hashlib.sha256()
    for name in ("state", "action", "pairing"):
        group = h5[name]
        keys = ["physics_steps"] if name == "pairing" else sorted(group)
        for key in keys:
            values = np.ascontiguousarray(group[key][()])
            digest.update(f"{name}/{key}:{values.dtype.str}:{values.shape}".encode())
            digest.update(values.tobytes())
    return digest.hexdigest()


def read_member(cfg, task, index, condition, *, verify=False):
    folder = source_directory(cfg, task, index)
    relative = folder / f"{condition}.hdf5"
    with h5py.File(cfg["root"] / relative, "r") as f:
        record = json.loads(f["pairing"].attrs["record"])
        expected = {
            "source_episode_id": folder.as_posix(), "source_episode_index": index,
            "baseline_hdf5": (folder / "baseline.hdf5").as_posix(), "hdf5": relative.as_posix(),
            "task": task, "embodiment": cfg["embodiment_dir"], "perturbation": condition,
            "capture_settings": capture_settings(cfg),
        }
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Source identity or capture settings mismatch in {relative}")
        if verify:
            steps = f["pairing/physics_steps"][()]
            frames = len(steps) - 1
            if frames < 1 or steps[0] != 0 or not np.all(np.diff(steps) > 0):
                raise ValueError(f"Invalid physics steps in {relative}")
            if any(len(data) != frames for group in ("state", "action") for data in f[group].values()):
                raise ValueError(f"Invalid state/action length in {relative}")
            for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                group = f["vision"][camera]
                if any(len(group[k]) != frames for k in ("colors", "intrinsic_matrix", "extrinsics_matrix")):
                    raise ValueError(f"Invalid camera stream {camera} in {relative}")
            if trajectory_digest(f) != record["trajectory_sha256"]:
                raise ValueError(f"Trajectory checksum mismatch in {relative}")
            if condition == "baseline":
                poses = f["replay/entity_poses"]
                if len(poses) != len(steps) or hashlib.sha256(poses[()]).hexdigest() != record["scene_poses_sha256"]:
                    raise ValueError(f"Replay pose checksum mismatch in {relative}")
    return record


def conversion_inputs(cfg):
    targets, records = [], {}
    for task in cfg["gen_task"]:
        files = []
        for index in range(cfg["episode_num"]):
            for condition in cfg["conditions"]:  # baseline is always first
                record = read_member(cfg, task, index, condition, verify=True)
                if condition == "baseline":
                    baseline = record
                if any(record[k] != baseline[k] for k in ("source_seed", "trajectory_sha256", "scene_poses_sha256")):
                    raise ValueError(f"Trajectory differs from its baseline: {record['hdf5']}")
                path = cfg["root"] / record["hdf5"]
                files.append(path)
                records[path] = record
        targets.append(("bench_same", task, cfg["embodiment_dir"], files[0].parent.parent, files))
    if any(needs_material_refresh(record) for record in records.values()):
        print("This input includes older material renders. Run collect_data.sh with the same YAML "
              "to refresh background, appearance and robot from the saved baseline poses.")
    return targets, records


def verify_material_inputs(records):
    # A concurrent collection can replace an old HDF5 between selection and
    # encoding. Only publish videos with the provenance that was selected.
    for path, selected in records.items():
        if selected["perturbation"] in MATERIAL_CONDITIONS:
            with h5py.File(path, "r") as f:
                if json.loads(f["pairing"].attrs["record"]) != selected:
                    raise RuntimeError(f"{path} changed during conversion. Retry after collection finishes.")


def write_episode_pairing(root, records):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Make the join available to ordinary LeRobot episode-metadata readers.
    seen = []
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        indices = table["episode_index"].to_pylist()
        seen.extend(indices)
        for key, dtype in (("baseline_episode_index", pa.int64()), ("source_episode_id", pa.string()),
                           ("perturbation", pa.string())):
            table = table.append_column(key, pa.array([records[i][key] for i in indices], type=dtype))
        pq.write_table(table, path)
    if sorted(seen) != list(range(len(records))):
        raise ValueError("LeRobot episode metadata and the pairing index do not cover the same episodes")
    with (root / "meta/pairing.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


@contextmanager
def export_directory(destination):
    """Publish the complete dataset and its episode map together, even on retry."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    previous = destination.with_name(f".{destination.name}.previous")
    lockfile = destination.with_name(f".{destination.name}.lock")
    with lockfile.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if previous.exists() and not destination.exists():
            previous.rename(destination)
        elif previous.exists():
            shutil.rmtree(previous)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as tmp:
            stage = Path(tmp) / "dataset"
            yield stage
            if destination.exists():
                destination.rename(previous)
            try:
                stage.rename(destination)
            except BaseException:
                if previous.exists():
                    previous.rename(destination)
                raise
            if previous.exists():
                shutil.rmtree(previous)
