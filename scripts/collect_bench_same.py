"""Collect expert trajectories and render paired RGB observations (Subset 1 & Subset 2)."""
import argparse
import fcntl
import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path

import cv2
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.decode_image_bit import decode_image_bit, encode_image_bit
from envs.bench_same_visuals import NoLayoutSpace, render_condition
from envs.bench_similar_objects import (
    ObjectOverrideHook, SpawnRecorder, compute_ee_trajectory_similarity,
)
from envs.utils.create_actor import UnStableError
from envs.utils.pkl2hdf5 import CAMERA_MAP, create_xpolicylab_hdf5
from scripts.bench_same import (
    CONFIG, MATERIAL_RENDER_VERSION, capture_settings, condition_components,
    is_material_condition, load_config, needs_material_refresh, read_member,
    source_directory, trajectory_digest,
)
from scripts.collect_data import class_decorator, configure_embodiment, episode_instructions


class SimilarityGateFailed(Exception):
    """A Subset-2 object-swap trajectory diverged too far from its baseline."""


def scene_layout(scene):
    # SAPIEN packs entity poses in scene insertion order. Include mesh names
    # to detect a different asset at the same index when extending a group.
    layout = []
    for entity in scene.get_entities():
        components = []
        for component in entity.get_components():
            shapes = [getattr(s, "filename", type(s).__name__) for s in getattr(component, "render_shapes", ())]
            components.append([type(component).__name__, shapes])
        layout.append([entity.get_name(), components])
    return layout


class Trajectory:
    def __init__(self, task, fps):
        self.timestep = task.scene.get_timestep()
        self.fps = fps
        if self.fps * self.timestep > 1 + 1e-6:
            raise ValueError(f"fps {fps} exceeds the physics rate {1 / self.timestep}")
        self.tick = 0
        self.final_step_gap = 0
        self.steps = []
        self.poses = []
        self.primitives = []
        self._active_primitive = None
        self.labels = {"joint_action": {}, "endpose": {}, "observation": {}}
        self.actual = {"left_qpos": [], "right_qpos": [], "object_poses_wxyz": []}
        actors = task.scene.get_all_actors()
        self.objects = [e for e in task.scene.get_entities() if e in actors and
                        e not in (task.table, task.wall.actor) and e.get_name() != "ground"]
        self.layout = scene_layout(task.scene)
        self.capture(task)

    def after_step(self, task):
        self.tick += 1
        # Snap the nominal camera time to the nearest physics tick. At 250 Hz
        # and 15 fps this samples steps 0, 17, 33, 50, ... across primitives.
        if self.tick == round(len(self.steps) / (self.fps * self.timestep)):
            self.capture(task)

    def on_primitive_event(self, event, payload):
        current_frame = max(len(self.steps) - 1, 0)
        if event == "start":
            segment = {
                "index": len(self.primitives),
                "arms": list(payload.get("arms", ())),
                "actions": list(payload.get("actions", ())),
                "start_tick": int(self.tick),
                "start_frame": int(current_frame),
                "end_tick": int(self.tick),
                "end_frame": int(current_frame),
                "plan_success": True,
            }
            self.primitives.append(segment)
            self._active_primitive = segment
        elif event == "end" and self._active_primitive is not None:
            self._active_primitive["end_tick"] = int(self.tick)
            self._active_primitive["end_frame"] = int(current_frame)
            self._active_primitive["plan_success"] = bool(payload.get("plan_success", True))
            self._active_primitive = None

    def capture(self, task):
        task.cameras.update_wrist_camera(task.robot.left_camera.get_pose(), task.robot.right_camera.get_pose())
        self.poses.append(np.frombuffer(task.scene.pack_poses(), dtype=np.uint8))
        self.steps.append(self.tick)
        for group, fields in task.get_robot_observation().items():
            for name, value in fields.items():
                self.labels[group].setdefault(name, []).append(np.array(value, copy=True))
        for side in ("left", "right"):
            articulation = getattr(task.robot, side + "_entity")
            self.actual[side + "_qpos"].append(articulation.get_qpos().copy())
        poses = [e.get_pose() for e in self.objects]
        self.actual["object_poses_wxyz"].append([np.r_[p.p, p.q] for p in poses])

    def finalize(self, task):
        """Ensure the terminal physics state after play_once() is never truncated."""
        last_captured = self.steps[-1] if self.steps else 0
        self.final_step_gap = int(self.tick - last_captured)
        if self.steps and self.steps[-1] < self.tick:
            self.capture(task)
            if self.primitives and self.primitives[-1]["end_tick"] == self.tick:
                self.primitives[-1]["end_frame"] = max(len(self.steps) - 2, 0)

    def save_trajectory(self, path, instructions, *, spawns=None):
        create_xpolicylab_hdf5(self.labels, path, instructions, self.fps)
        with h5py.File(path, "r+") as f:
            replay = f.create_group("replay")
            replay.attrs["scene_layout"] = json.dumps(self.layout)
            replay.attrs["object_names"] = json.dumps([e.get_name() for e in self.objects])
            if spawns is not None:
                replay.attrs["spawn_manifest"] = json.dumps(spawns)
            replay.create_dataset("entity_poses", data=np.stack(self.poses), compression="gzip", compression_opts=1)
            for name, values in self.actual.items():
                replay.create_dataset(name, data=np.asarray(values, dtype=np.float32))
            f["additional_info"].create_dataset("physics_timestep", data=self.timestep)
            pairing = f.create_group("pairing")
            pairing.create_dataset("physics_steps", data=self.steps, dtype="int64")
            pairing.attrs["primitive_segments"] = json.dumps(self.primitives)
            pairing.attrs["terminal_tick"] = int(self.tick)
            pairing.attrs["final_step_gap"] = int(self.final_step_gap)

    # Backwards-compatible alias
    save_baseline = save_trajectory


def check_visual_diff(baseline, rendered):
    """Measure lightweight RGB deviation against baseline across all three cameras."""
    metrics = {}
    with h5py.File(baseline, "r") as source:
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            stream = f"vision/{camera}/colors"
            if stream not in source or stream not in rendered:
                continue
            n_frames = min(len(source[stream]), len(rendered[stream]))
            if n_frames < 1:
                continue
            sample_indices = np.linspace(0, n_frames - 1, min(5, n_frames), dtype=int)
            abs_diffs = []
            mse_vals = []
            changed_ratios = []
            for idx in sample_indices:
                orig = decode_image_bit(source[stream][int(idx)]).astype(np.float32)
                pert = decode_image_bit(rendered[stream][int(idx)]).astype(np.float32)
                if orig.shape != pert.shape:
                    continue
                diff = np.abs(orig - pert)
                abs_diffs.append(diff)
                mse_vals.append(float(np.mean((orig - pert) ** 2)))
                changed_ratios.append(float(np.mean(diff.max(axis=-1) >= 8.0)))
            if not abs_diffs:
                continue
            stacked = np.stack(abs_diffs, axis=0)
            mse = float(np.mean(mse_vals))
            psnr = 99.0 if mse <= 1e-9 else float(min(99.0, 10.0 * np.log10((255.0 ** 2) / mse)))
            metrics[camera] = {
                "sampled_frames": int(len(abs_diffs)),
                "mean_abs_rgb_diff": round(float(np.mean(stacked)), 3),
                "median_abs_rgb_diff": round(float(np.median(stacked)), 3),
                "psnr_db": round(psnr, 3),
                "changed_pixel_ratio": round(float(np.mean(changed_ratios)), 4),
            }
    return metrics


def check_material_rgb(baseline, rendered, masks, condition):
    # Compare the actual saved JPEGs on the same pose and camera. Ignore silhouettes
    # and smooth ray-tracing noise before measuring the median colour change.
    best = {}
    kernel = np.ones((5, 5), np.uint8)
    with h5py.File(baseline, "r") as source:
        for frame, views in masks.items():
            for name, mask in views.items():
                interior = cv2.erode(mask.astype("uint8"), kernel).astype(bool)
                pixels = int(interior.sum())
                if pixels < 16:
                    continue
                camera = CAMERA_MAP[name]
                stream = f"vision/{camera}/colors"
                original = decode_image_bit(source[stream][frame])
                changed = decode_image_bit(rendered[stream][frame])
                difference = cv2.absdiff(cv2.GaussianBlur(original, (5, 5), 0),
                                         cv2.GaussianBlur(changed, (5, 5), 0))
                delta = float(np.median(difference[interior].max(axis=1)))
                if camera not in best or delta > best[camera]["median_rgb_delta"]:
                    best[camera] = {"frame": int(frame), "target_pixels": pixels, "median_rgb_delta": delta}
    # Require a visible change in at least one of the three exported streams.
    if not any(view["median_rgb_delta"] >= 8 for view in best.values()):
        raise ValueError(f"{condition}: no visible RGB change on target surfaces relative to {baseline}. "
                         f"Expected a median channel difference of at least 8/255 in one view. Measured {best}")
    print(f"    {condition} RGB delta (0-255): " +
          ", ".join(f"{cam}={view['median_rgb_delta']:g}" for cam, view in best.items()), flush=True)
    return best


def _render_poses_to_hdf5(task, output, poses, *, names=None, set_camera=None,
                          sample_frames=(), target_entity_ids=None):
    cameras = {}
    masks = {}
    # As in RoboTwin HDF5 v1, the terminal pose supplies the final action
    # target. Every RGB row depicts the state at the start of that interval.
    # update_render reads the restored entity poses. A physics step here
    # would overwrite them with the solver's last state.
    for frame, pose in enumerate(poses[:-1]):
        task.scene.unpack_poses(pose.tobytes())
        if set_camera:
            set_camera()
        task.scene.update_render()
        task.cameras.update_picture(names)
        if frame in sample_frames and target_entity_ids:
            masks[frame] = task.cameras.get_entity_masks(
                target_entity_ids, ("head_camera", "left_camera", "right_camera"),
            )
        calibration = task.cameras.get_config()
        for name, values in task.cameras.get_rgb(names).items():
            if name not in CAMERA_MAP:
                continue
            rgb = values["rgb"]
            camera = cameras.setdefault(name, {"colors": [], "intrinsics": [], "extrinsics": [], "shape": rgb.shape})
            camera["colors"].append(encode_image_bit(rgb))
            camera["intrinsics"].append(calibration[name]["intrinsic_cv"].copy())
            camera["extrinsics"].append(calibration[name]["cam2world_gl"].copy())

    with h5py.File(output, "r+") as f:
        vision = f["vision"] if "vision" in f else f.create_group("vision")
        for name, camera in cameras.items():
            group = vision.create_group(CAMERA_MAP[name])
            colors = camera["colors"]
            group.create_dataset("colors", data=colors, dtype=f"S{max(map(len, colors))}")
            group.create_dataset("shape", data=camera["shape"])
            group.create_dataset("intrinsic_matrix", data=camera["intrinsics"])
            group.create_dataset("extrinsics_matrix", data=camera["extrinsics"])
        if not {"cam_head", "cam_left_wrist", "cam_right_wrist"} <= set(vision):
            raise ValueError("Paired collection requires head and both wrist cameras")
    return masks


def render_member(task, cfg, folder, index, seed, condition, baseline, output, poses, pose_digest):
    key = f"{folder.as_posix()}/{seed}/{condition}".encode()
    visual_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    components = condition_components(cfg, condition)
    material_member = is_material_condition(cfg, condition)
    names = ("head_camera",) if components == ("camera_static",) else None
    if condition != "baseline":
        with h5py.File(baseline, "r") as src, h5py.File(output, "x") as dest:
            dest.attrs.update(src.attrs)
            for name in ("state", "action", "instructions", "additional_info", "data_format_version", "pairing"):
                src.copy(name, dest)
            vision = dest.create_group("vision")
            if names:
                # Unaffected cameras should be byte-identical, including any
                # stochastic sampling noise from the original ray tracer.
                for name in src["vision"]:
                    if name != CAMERA_MAP["head_camera"]:
                        src.copy(src["vision"][name], vision, name=name)

    task.scene.unpack_poses(poses[0].tobytes())
    sample_frames = set()
    if material_member:
        frames = len(poses) - 1
        sample_frames = set(np.linspace(0, frames - 1, min(5, frames), dtype=int))
    with render_condition(
        task, condition, visual_seed, poses,
        components=components, visual_options=cfg.get("visual_options"),
    ) as (parameters, set_camera):
        masks = _render_poses_to_hdf5(
            task, output, poses,
            names=names, set_camera=set_camera,
            sample_frames=sample_frames,
            target_entity_ids=parameters.get("target_entity_ids"),
        )

    with h5py.File(output, "r+") as f:
        primitives_raw = f["pairing"].attrs.get("primitive_segments", "[]")
        primitives = json.loads(primitives_raw) if isinstance(primitives_raw, str) else []
        record = {
            "subset": cfg["subset"],
            "source_episode_id": folder.as_posix(), "source_episode_index": index, "source_seed": seed,
            "task": task.task_name, "embodiment": cfg["embodiment_dir"], "perturbation": condition,
            "condition_components": list(components),
            "baseline_hdf5": (folder / "baseline.hdf5").as_posix(),
            "hdf5": (folder / output.name).as_posix(), "visual_seed": visual_seed,
            "parameters": parameters, "capture_settings": capture_settings(cfg),
            "trajectory_sha256": trajectory_digest(f),
            "scene_poses_sha256": pose_digest,
            "primitive_segments": primitives,
        }
        if condition != "baseline":
            record["visual_diff_check"] = check_visual_diff(baseline, f)
        if material_member:
            record["material_rgb_check"] = check_material_rgb(baseline, f, masks, condition)
            record["material_render_version"] = MATERIAL_RENDER_VERSION
        f["pairing"].attrs["record"] = json.dumps(record)


def collect_group(task, args, cfg, index, seed, folder, missing):
    target = cfg["root"] / folder
    baseline = target / "baseline.hdf5"
    random.seed(seed)
    recorder = SpawnRecorder() if not baseline.exists() else None
    setup_args = dict(args)
    if recorder is not None:
        setup_args["actor_override_hook"] = recorder
    task.setup_demo(now_ep_num=index, seed=seed, **setup_args)
    with tempfile.TemporaryDirectory(prefix=".same-", dir=target.parent.parent) as tmp:
        stage = Path(tmp) / target.name
        stage.mkdir()
        if baseline.exists():
            # Render missing or outdated conditions from the original snapshots.
            with h5py.File(baseline, "r") as f:
                if scene_layout(task.scene) != json.loads(f["replay"].attrs["scene_layout"]):
                    raise ValueError(f"Scene assets/entity order differ from {baseline}")
                poses = f["replay/entity_poses"][()]
        else:
            trace = Trajectory(task, cfg["fps"])
            task.after_simulation_step = trace.after_step
            task.on_primitive_event = trace.on_primitive_event
            try:
                info = task.play_once()
            except Exception as exc:
                print(f"  play_once failed (seed {seed}): {exc}", flush=True)
                return False
            finally:
                task.after_simulation_step = None
                task.on_primitive_event = None
            trace.finalize(task)
            if not task.plan_success or not task.check_success() or not task.planned_joints_legal()[0]:
                return False
            if scene_layout(task.scene) != trace.layout:
                raise ValueError(f"{task.task_name} changed the scene entity layout during the demonstration")
            instructions = episode_instructions(args, info, index, seed)["seen"]
            baseline = stage / "baseline.hdf5"
            trace.save_trajectory(baseline, instructions, spawns=recorder.spawns)
            poses = np.stack(trace.poses)
        if len(poses) < 2 or len(task.scene.pack_poses()) != poses.shape[1]:
            raise ValueError(f"Invalid SAPIEN pose snapshots for {folder}")
        pose_digest = hashlib.sha256(poses).hexdigest()
        for condition in missing:
            print(f"  {condition} ({len(poses) - 1} frames)", flush=True)
            render_member(task, cfg, folder, index, seed, condition, baseline,
                          stage / f"{condition}.hdf5", poses, pose_digest)
        if target.exists():
            for file in stage.iterdir():
                file.replace(target / file.name)
        else:
            stage.rename(target)
    return True


def _resolve_swap_plan(cfg, task_name, condition):
    swaps = cfg.get("object_swaps", {})
    task_swaps = swaps.get(task_name, swaps.get("default", {}))
    if condition in task_swaps:
        return task_swaps[condition]
    base = condition_components(cfg, condition)[0]
    if base in task_swaps:
        return task_swaps[base]
    return task_swaps


def _run_and_render_similar_episode(task, args, cfg, folder, index, seed, condition,
                                    output, *, baseline_path=None, baseline_spawns=None):
    random.seed(seed)
    setup_args = dict(args)
    if condition == "baseline":
        hook = SpawnRecorder()
    else:
        swap_plan = _resolve_swap_plan(cfg, task.task_name, condition)
        hook = ObjectOverrideHook(baseline_spawns, swap_plan, lock_pose=True)
    setup_args["actor_override_hook"] = hook
    task.setup_demo(now_ep_num=index, seed=seed, **setup_args)

    trace = Trajectory(task, cfg["fps"])
    task.after_simulation_step = trace.after_step
    task.on_primitive_event = trace.on_primitive_event
    try:
        info = task.play_once()
    except Exception as exc:
        print(f"  play_once failed ({condition}, seed {seed}): {exc}", flush=True)
        return False, None
    finally:
        task.after_simulation_step = None
        task.on_primitive_event = None
    trace.finalize(task)
    if not task.plan_success or not task.check_success() or not task.planned_joints_legal()[0]:
        return False, None

    instructions = episode_instructions(args, info, index, seed)["seen"]
    spawns = hook.spawns if condition == "baseline" else hook.applied
    trace.save_trajectory(output, instructions, spawns=spawns)
    poses = np.stack(trace.poses)
    pose_digest = hashlib.sha256(poses).hexdigest()
    _render_poses_to_hdf5(task, output, poses)

    similarity = None
    if condition != "baseline":
        with h5py.File(baseline_path, "r") as b_f, h5py.File(output, "r") as v_f:
            similarity = compute_ee_trajectory_similarity(
                b_f["state/left_ee_poses"][()],
                b_f["state/right_ee_poses"][()],
                v_f["state/left_ee_poses"][()],
                v_f["state/right_ee_poses"][()],
                thresholds=cfg["similarity_thresholds"],
            )
        if not similarity["passed"]:
            raise SimilarityGateFailed(
                f"{task.task_name}/{condition} failed trajectory similarity gate: "
                f"mean_dtw={similarity['mean_dtw_m']:.4f}m, ratio={similarity['length_ratio']:.2f}, "
                f"same_arms={similarity['same_active_arms']}"
            )

    with h5py.File(output, "r+") as f:
        record = {
            "subset": "similar_object",
            "source_episode_id": folder.as_posix(), "source_episode_index": index, "source_seed": seed,
            "task": task.task_name, "embodiment": cfg["embodiment_dir"], "perturbation": condition,
            "condition_components": list(condition_components(cfg, condition)),
            "baseline_hdf5": (folder / "baseline.hdf5").as_posix(),
            "hdf5": (folder / output.name).as_posix(),
            "parameters": {"applied_swaps": spawns if condition != "baseline" else []},
            "capture_settings": capture_settings(cfg),
            "trajectory_sha256": trajectory_digest(f),
            "scene_poses_sha256": pose_digest,
            "primitive_segments": trace.primitives,
        }
        if similarity is not None:
            record["similarity_metrics"] = similarity
            record["visual_diff_check"] = check_visual_diff(baseline_path, f)
        f["pairing"].attrs["record"] = json.dumps(record)
    return True, spawns


def collect_similar_group(task, args, cfg, index, seed, folder, missing):
    target = cfg["root"] / folder
    baseline = target / "baseline.hdf5"
    with tempfile.TemporaryDirectory(prefix=".similar-", dir=target.parent.parent) as tmp:
        stage = Path(tmp) / target.name
        stage.mkdir()
        if baseline.exists():
            with h5py.File(baseline, "r") as f:
                baseline_spawns = json.loads(f["replay"].attrs.get("spawn_manifest", "[]"))
        else:
            baseline_stage = stage / "baseline.hdf5"
            print("  baseline (similar_object)", flush=True)
            ok, baseline_spawns = _run_and_render_similar_episode(
                task, args, cfg, folder, index, seed, "baseline", baseline_stage,
            )
            task.close_env(clear_cache=True)
            if not ok:
                return False
            baseline = baseline_stage

        for condition in missing:
            if condition == "baseline":
                continue
            print(f"  {condition} (similar_object)", flush=True)
            ok, _ = _run_and_render_similar_episode(
                task, args, cfg, folder, index, seed, condition,
                stage / f"{condition}.hdf5",
                baseline_path=baseline, baseline_spawns=baseline_spawns,
            )
            task.close_env(clear_cache=True)
            if not ok:
                return False

        if target.exists():
            for file in stage.iterdir():
                file.replace(target / file.name)
        else:
            stage.rename(target)
    return True


def _episode_indices(cfg, start_episode, end_episode, shard_index, num_shards):
    end = cfg["episode_num"] if end_episode is None else min(cfg["episode_num"], end_episode)
    return [i for i in range(start_episode, end) if i % num_shards == shard_index]


def collect_task(cfg, name, *, start_episode=0, end_episode=None, shard_index=0, num_shards=1):
    base_dir = (cfg["root"] / source_directory(cfg, name, 0)).parent
    base_dir.mkdir(parents=True, exist_ok=True)
    args = {
        "task_name": name, "embodiment": cfg["embodiment"], "camera": cfg["camera"],
        "render_freq": 0, "save_freq": None, "domain_randomization": {},
        "data_type": {"qpos": True, "endpose": True}, "save_path": str(base_dir.parent),
    }
    configure_embodiment(args)
    task = class_decorator(name)
    sharded = num_shards > 1 or start_episode > 0
    indices = _episode_indices(cfg, start_episode, end_episode, shard_index, num_shards)
    if not indices:
        return

    subset = cfg["subset"]
    group_fn = collect_group if subset == "exact_replay" else collect_similar_group

    def _run_episode(index, next_seed):
        folder = source_directory(cfg, name, index)
        existing = (cfg["root"] / folder).is_dir()
        seed = (cfg["seed"] + index * 100) if (sharded and not existing) else next_seed
        missing = []
        if existing:
            source = read_member(cfg, name, index, "baseline", verify=True)
            seed = source["source_seed"]
            for condition in cfg["conditions"][1:]:  # baseline was verified above
                if not (cfg["root"] / folder / f"{condition}.hdf5").exists():
                    missing.append(condition)
                    continue
                record = read_member(cfg, name, index, condition, verify=True)
                if subset == "exact_replay":
                    if any(record[k] != source[k] for k in ("trajectory_sha256", "scene_poses_sha256", "source_seed")):
                        raise ValueError(f"Inconsistent pair in {folder}/{condition}.hdf5")
                    if needs_material_refresh(record, cfg):
                        missing.append(condition)
                elif record["source_seed"] != source["source_seed"]:
                    raise ValueError(f"Inconsistent source_seed in {folder}/{condition}.hdf5")
        else:
            missing = cfg["conditions"]

        while missing:
            print(f"{name} episode {index} (seed {seed})", flush=True)
            try:
                if group_fn(task, args, cfg, index, seed, folder, missing):
                    break
            except (UnStableError, NoLayoutSpace, SimilarityGateFailed) as exc:
                if existing:
                    raise
                print(str(exc), flush=True)
            finally:
                task.close_env(clear_cache=True)
            print(f"Skipping unsuccessful seed {seed}", flush=True)
            seed += 1
        return max(next_seed, seed + 1)

    next_seed = cfg["seed"]
    if sharded:
        for index in indices:
            lock_path = base_dir / f".episode_{index:07d}.lock"
            with lock_path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                next_seed = _run_episode(index, next_seed)
    else:
        with (base_dir.parent / ".collection.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for index in indices:
                next_seed = _run_episode(index, next_seed)


def collect_benchmark(config, *, tasks=None, start_episode=0, end_episode=None, shard_index=0, num_shards=1):
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard arguments: shard_index={shard_index}, num_shards={num_shards}")
    if start_episode < 0 or (end_episode is not None and end_episode < start_episode):
        raise ValueError(f"Invalid episode range: [{start_episode}, {end_episode})")
    cfg = load_config(config)
    selected_tasks = cfg["gen_task"]
    if tasks:
        unknown = set(tasks) - set(cfg["gen_task"])
        if unknown:
            raise ValueError(f"Requested tasks not in {config}: {sorted(unknown)}")
        selected_tasks = [t for t in cfg["gen_task"] if t in tasks]
    print(
        f"[{cfg['subset']}] {cfg['episode_num']} source trajectories per task "
        f"(shard {shard_index + 1}/{num_shards}), conditions: {', '.join(cfg['conditions'])}",
        flush=True,
    )
    for name in selected_tasks:
        collect_task(
            cfg, name,
            start_episode=start_episode, end_episode=end_episode,
            shard_index=shard_index, num_shards=num_shards,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default=CONFIG)
    parser.add_argument("--tasks", nargs="+", default=None, help="Optional subset of gen_task names to run")
    parser.add_argument("--start-episode", type=int, default=0, help="Inclusive start episode index")
    parser.add_argument("--end-episode", type=int, default=None, help="Exclusive end episode index")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index for multi-GPU collection")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards")
    args = parser.parse_args()
    collect_benchmark(
        args.config,
        tasks=args.tasks,
        start_episode=args.start_episode,
        end_episode=args.end_episode,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )


if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
