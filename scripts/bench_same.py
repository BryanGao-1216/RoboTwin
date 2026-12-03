"""On-disk contract shared by SAME/SIMILAR benchmark collection and LeRobot conversion."""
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
SUBSETS = ("exact_replay", "similar_object")
CONDITIONS = ("background", "lighting", "appearance", "robot", "layout")
DEFAULT_COMPOSITES = {
    "combined": ("background", "lighting", "appearance", "robot", "layout"),
}
MATERIAL_CONDITIONS = {"background", "appearance", "robot"}
MATERIAL_RENDER_VERSION = 3
DEFAULT_SIMILARITY_THRESHOLDS = {
    "max_mean_dtw_m": 0.04,
    "max_length_ratio_diff": 0.25,
    "require_same_active_arms": True,
}
_VARIANT_RE = re.compile(r"^(?P<base>[a-z0-9_]+)_v(?P<idx>[0-9]+)$")


def _base_condition_name(condition):
    match = _VARIANT_RE.match(condition)
    return match.group("base") if match else condition


def condition_components(cfg, condition):
    if condition == "baseline":
        return ()
    mapping = cfg.get("condition_components")
    if mapping and condition in mapping:
        return tuple(mapping[condition])
    base = _base_condition_name(condition)
    composites = cfg.get("composites", DEFAULT_COMPOSITES)
    if base in composites:
        return tuple(composites[base])
    if base in CONDITIONS:
        return (base,)
    if cfg.get("subset") == "similar_object":
        return (base,)
    raise ValueError(f"Unknown condition: {condition}")


def is_material_condition(cfg, condition):
    if cfg.get("subset", "exact_replay") != "exact_replay":
        return False
    return bool(set(condition_components(cfg, condition)) & MATERIAL_CONDITIONS)


def needs_material_refresh(record, cfg=None):
    if record.get("subset", "exact_replay") != "exact_replay":
        return False
    components = record.get("condition_components")
    if components is None:
        if cfg is not None:
            components = condition_components(cfg, record["perturbation"])
        else:
            base = _base_condition_name(record["perturbation"])
            components = DEFAULT_COMPOSITES.get(base, (base,))
    return (bool(set(components) & MATERIAL_CONDITIONS)
            and record.get("material_render_version", 1) < MATERIAL_RENDER_VERSION)


def _names(values, key):
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"{key} must be a YAML list of names")
    names = [v.replace("-", "_") for v in values]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[a-z0-9_]+", v) for v in names):
        raise ValueError(f"Invalid or duplicate names in {key}: {values}")
    return names


def _parse_composites(raw_groups):
    composites = dict(DEFAULT_COMPOSITES)
    if not raw_groups:
        return composites
    if not isinstance(raw_groups, dict):
        raise ValueError("perturbation_groups must be a YAML mapping of name -> list of conditions")
    for raw_name, raw_members in raw_groups.items():
        name = str(raw_name).replace("-", "_")
        if not re.fullmatch(r"[a-z0-9_]+", name) or name == "baseline" or name in CONDITIONS:
            raise ValueError(f"Invalid composite perturbation name: {raw_name}")
        members = _names(raw_members, f"perturbation_groups.{name}")
        unknown = set(members) - set(CONDITIONS)
        if not members or unknown:
            raise ValueError(f"Invalid members in perturbation_groups.{name}: {sorted(unknown)}")
        composites[name] = tuple(members)
    return composites


def load_config(path=CONFIG):
    with Path(path).open() as f:
        cfg = yaml.safe_load(f)
    subset = cfg.get("subset", "exact_replay")
    if subset not in SUBSETS:
        raise ValueError(f"Invalid subset '{subset}'. Choose from {SUBSETS}")
    cfg["subset"] = subset
    cfg["gen_task"] = _names(cfg["gen_task"], "gen_task")
    if not cfg["gen_task"]:
        raise ValueError("gen_task is empty")
    for name in cfg["gen_task"]:
        if not (ROOT / "envs" / f"{name}.py").is_file():
            raise ValueError(f"Unknown RoboTwin task: {name}")

    composites = _parse_composites(cfg.get("perturbation_groups"))
    cfg["composites"] = composites

    variants = cfg.get("variants_per_condition", 1)
    if type(variants) is not int or variants < 1:
        raise ValueError(f"Invalid variants_per_condition: {variants}")
    cfg["variants_per_condition"] = variants

    selected = _names(cfg["perturbations"], "perturbations")
    if subset == "exact_replay":
        allowed = {"baseline", *CONDITIONS, *composites}
        unknown = set(selected) - allowed
        if unknown:
            raise ValueError(
                f"Unknown perturbations {sorted(unknown)}. Choose from {sorted(allowed - {'baseline'})}"
            )

    expanded = ["baseline"]
    comp_map = {"baseline": ()}
    for cond in selected:
        if cond == "baseline":
            continue
        comps = composites.get(cond, (cond,))
        if variants == 1:
            expanded.append(cond)
            comp_map[cond] = comps
        else:
            for idx in range(variants):
                name = f"{cond}_v{idx}"
                expanded.append(name)
                comp_map[name] = comps
    cfg["conditions"] = expanded
    cfg["condition_components"] = comp_map

    for name in ("episode_num", "fps", "seed"):
        if type(cfg[name]) is not int or cfg[name] < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid {name}: {cfg[name]}")
    embodiment = cfg["embodiment"]
    if not isinstance(embodiment, list) or len(embodiment) not in (1, 3):
        raise ValueError("Use [dual-arm robot] or [left robot, right robot, spacing] for embodiment")
    robot_name = "+".join(embodiment[:2])
    cfg["embodiment_dir"] = re.sub(r"[^A-Za-z0-9_]+", "_", robot_name).lower()
    raw_bench = cfg.get("benchmark_name") or Path(path).stem
    bench_name = str(raw_bench).replace("-", "_").lower()
    if not re.fullmatch(r"[a-z0-9_]+", bench_name):
        raise ValueError(f"Invalid benchmark_name: {raw_bench}")
    cfg["benchmark_name"] = bench_name
    cfg["root"] = (ROOT / Path(cfg["save_path"]).expanduser()).resolve()

    thresholds = dict(DEFAULT_SIMILARITY_THRESHOLDS)
    if cfg.get("similarity_thresholds"):
        thresholds.update(cfg["similarity_thresholds"])
    cfg["similarity_thresholds"] = thresholds
    return cfg


def benchmark_name(cfg):
    if cfg.get("benchmark_name"):
        return cfg["benchmark_name"]
    return "bench_same" if cfg.get("subset", "exact_replay") == "exact_replay" else "bench_similar"


def source_directory(cfg, task, index):
    return Path(benchmark_name(cfg), task, cfg["embodiment_dir"], "data", f"episode_{index:07d}")


def capture_settings(cfg):
    settings = {k: cfg[k] for k in ("seed", "fps", "camera", "embodiment")}
    if cfg.get("subset", "exact_replay") != "exact_replay":
        settings["subset"] = cfg["subset"]
    if cfg.get("visual_options"):
        settings["visual_options"] = cfg["visual_options"]
    return settings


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
    subset = cfg.get("subset", "exact_replay")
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
        if record.get("subset", "exact_replay") != subset:
            raise ValueError(f"Subset mismatch in {relative}: {record.get('subset')} != {subset}")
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
            if subset == "exact_replay" and condition == "baseline":
                poses = f["replay/entity_poses"]
                if len(poses) != len(steps) or hashlib.sha256(poses[()]).hexdigest() != record["scene_poses_sha256"]:
                    raise ValueError(f"Replay pose checksum mismatch in {relative}")
            if subset == "similar_object" and condition != "baseline":
                sim = record.get("similarity_metrics")
                if not isinstance(sim, dict) or not sim.get("passed", False):
                    raise ValueError(f"Missing or failed trajectory similarity check in {relative}")
    return record


def conversion_inputs(cfg):
    targets, records = [], {}
    subset = cfg.get("subset", "exact_replay")
    bench = benchmark_name(cfg)
    for task in cfg["gen_task"]:
        files = []
        for index in range(cfg["episode_num"]):
            for condition in cfg["conditions"]:  # baseline is always first
                record = read_member(cfg, task, index, condition, verify=True)
                if condition == "baseline":
                    baseline = record
                if subset == "exact_replay":
                    if any(record[k] != baseline[k] for k in ("source_seed", "trajectory_sha256", "scene_poses_sha256")):
                        raise ValueError(f"Trajectory differs from its baseline: {record['hdf5']}")
                else:
                    if record["source_seed"] != baseline["source_seed"]:
                        raise ValueError(f"Source seed differs from its baseline: {record['hdf5']}")
                path = cfg["root"] / record["hdf5"]
                files.append(path)
                records[path] = record
        targets.append((bench, task, cfg["embodiment_dir"], files[0].parent.parent, files))
    if any(needs_material_refresh(record, cfg) for record in records.values()):
        print("This input includes older material renders. Run collect_data.sh with the same YAML "
              "to refresh background, appearance, robot and composite renders from the saved baseline poses.")
    return targets, records


def verify_inputs(records):
    # A concurrent collection can replace an old HDF5 between selection and
    # encoding. Only publish videos with the exact provenance that was selected.
    for path, selected in records.items():
        with h5py.File(path, "r") as f:
            if json.loads(f["pairing"].attrs["record"]) != selected:
                raise RuntimeError(f"{path} changed during conversion. Retry after collection finishes.")


# Backwards-compatible alias for older callers.
verify_material_inputs = verify_inputs


def write_episode_pairing(root, records):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Make the join available to ordinary LeRobot episode-metadata readers.
    seen = []
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        indices = table["episode_index"].to_pylist()
        seen.extend(indices)
        columns = (
            ("baseline_episode_index", pa.int64(), lambda r: r["baseline_episode_index"]),
            ("source_episode_id", pa.string(), lambda r: r["source_episode_id"]),
            ("perturbation", pa.string(), lambda r: r["perturbation"]),
            ("subset", pa.string(), lambda r: r.get("subset", "exact_replay")),
        )
        for key, dtype, getter in columns:
            table = table.append_column(key, pa.array([getter(records[i]) for i in indices], type=dtype))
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
