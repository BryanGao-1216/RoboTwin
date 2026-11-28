"""Collect an expert trajectory once, then render its paired RGB observations."""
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
from envs.utils.create_actor import UnStableError
from envs.utils.pkl2hdf5 import CAMERA_MAP, create_xpolicylab_hdf5
from scripts.bench_same import (
    CONFIG, MATERIAL_CONDITIONS, MATERIAL_RENDER_VERSION, capture_settings, load_config,
    needs_material_refresh, read_member, source_directory, trajectory_digest,
)
from scripts.collect_data import class_decorator, configure_embodiment, episode_instructions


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
        self.steps = []
        self.poses = []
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

    def save_baseline(self, path, instructions):
        create_xpolicylab_hdf5(self.labels, path, instructions, self.fps)
        with h5py.File(path, "r+") as f:
            replay = f.create_group("replay")
            replay.attrs["scene_layout"] = json.dumps(self.layout)
            replay.attrs["object_names"] = json.dumps([e.get_name() for e in self.objects])
            replay.create_dataset("entity_poses", data=np.stack(self.poses), compression="gzip", compression_opts=1)
            for name, values in self.actual.items():
                replay.create_dataset(name, data=np.asarray(values, dtype=np.float32))
            f["additional_info"].create_dataset("physics_timestep", data=self.timestep)
            f.create_group("pairing").create_dataset("physics_steps", data=self.steps, dtype="int64")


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
                    best[camera] = {"frame": frame, "target_pixels": pixels, "median_rgb_delta": delta}
    # Require a visible change in at least one of the three exported streams.
    if not any(view["median_rgb_delta"] >= 8 for view in best.values()):
        raise ValueError(f"{condition}: no visible RGB change on target surfaces relative to {baseline}. "
                         f"Expected a median channel difference of at least 8/255 in one view. Measured {best}")
    print(f"    {condition} RGB delta (0-255): " +
          ", ".join(f"{cam}={view['median_rgb_delta']:g}" for cam, view in best.items()), flush=True)
    return best


def render_member(task, cfg, folder, index, seed, condition, baseline, output, poses, pose_digest):
    key = f"{folder.as_posix()}/{seed}/{condition}".encode()
    visual_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    names = ("head_camera",) if condition == "camera_static" else None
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
    masks = {}
    sample_frames = set()
    if condition in MATERIAL_CONDITIONS:
        frames = len(poses) - 1
        sample_frames = set(np.linspace(0, frames - 1, min(5, frames), dtype=int))
    with render_condition(task, condition, visual_seed, poses) as (parameters, set_camera):
        cameras = {}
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
            if frame in sample_frames:
                masks[frame] = task.cameras.get_entity_masks(
                    parameters["target_entity_ids"], ("head_camera", "left_camera", "right_camera"))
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
        for name, camera in cameras.items():
            group = f["vision"].create_group(CAMERA_MAP[name])
            colors = camera["colors"]
            group.create_dataset("colors", data=colors, dtype=f"S{max(map(len, colors))}")
            group.create_dataset("shape", data=camera["shape"])
            group.create_dataset("intrinsic_matrix", data=camera["intrinsics"])
            group.create_dataset("extrinsics_matrix", data=camera["extrinsics"])
        if not {"cam_head", "cam_left_wrist", "cam_right_wrist"} <= set(f["vision"]):
            raise ValueError("SAME collection requires head and both wrist cameras")
        record = {
            "source_episode_id": folder.as_posix(), "source_episode_index": index, "source_seed": seed,
            "task": task.task_name, "embodiment": cfg["embodiment_dir"], "perturbation": condition,
            "baseline_hdf5": (folder / "baseline.hdf5").as_posix(),
            "hdf5": (folder / output.name).as_posix(), "visual_seed": visual_seed,
            "parameters": parameters, "capture_settings": capture_settings(cfg),
            "trajectory_sha256": trajectory_digest(f),
            "scene_poses_sha256": pose_digest,
        }
        if condition in MATERIAL_CONDITIONS:
            record["material_rgb_check"] = check_material_rgb(baseline, f, masks, condition)
            record["material_render_version"] = MATERIAL_RENDER_VERSION
        f["pairing"].attrs["record"] = json.dumps(record)


def collect_group(task, args, cfg, index, seed, folder, missing):
    target = cfg["root"] / folder
    baseline = target / "baseline.hdf5"
    random.seed(seed)
    task.setup_demo(now_ep_num=index, seed=seed, **args)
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
            try:
                info = task.play_once()
            finally:
                task.after_simulation_step = None
            if not task.plan_success or not task.check_success() or not task.planned_joints_legal()[0]:
                return False
            if scene_layout(task.scene) != trace.layout:
                raise ValueError(f"{task.task_name} changed the scene entity layout during the demonstration")
            instructions = episode_instructions(args, info, index, seed)["seen"]
            baseline = stage / "baseline.hdf5"
            trace.save_baseline(baseline, instructions)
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


def collect_task(cfg, name):
    base_dir = (cfg["root"] / source_directory(cfg, name, 0)).parent
    base_dir.mkdir(parents=True, exist_ok=True)
    args = {
        "task_name": name, "embodiment": cfg["embodiment"], "camera": cfg["camera"],
        "render_freq": 0, "save_freq": None, "domain_randomization": {},
        "data_type": {"qpos": True, "endpose": True}, "save_path": str(base_dir.parent),
    }
    configure_embodiment(args)
    task = class_decorator(name)
    next_seed = cfg["seed"]
    with (base_dir.parent / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for index in range(cfg["episode_num"]):
            folder = source_directory(cfg, name, index)
            existing = (cfg["root"] / folder).is_dir()
            seed = next_seed
            missing = []
            if existing:
                source = read_member(cfg, name, index, "baseline", verify=True)
                seed = source["source_seed"]
                for condition in cfg["conditions"][1:]:  # baseline was verified above
                    if not (cfg["root"] / folder / f"{condition}.hdf5").exists():
                        missing.append(condition)
                        continue
                    record = read_member(cfg, name, index, condition, verify=True)
                    if any(record[k] != source[k] for k in ("trajectory_sha256", "scene_poses_sha256", "source_seed")):
                        raise ValueError(f"Inconsistent pair in {folder}/{condition}.hdf5")
                    if needs_material_refresh(record):
                        missing.append(condition)
            else:
                missing = cfg["conditions"]
            while missing:
                print(f"{name} episode {index} (seed {seed})", flush=True)
                try:
                    if collect_group(task, args, cfg, index, seed, folder, missing):
                        break
                except (UnStableError, NoLayoutSpace) as exc:
                    if existing:
                        raise
                    print(str(exc), flush=True)
                finally:
                    task.close_env(clear_cache=True)
                print(f"Skipping unsuccessful seed {seed}", flush=True)
                seed += 1
            next_seed = max(next_seed, seed + 1)


def collect_benchmark(config):
    cfg = load_config(config)
    print(f"{cfg['episode_num']} source trajectories per task, conditions: {', '.join(cfg['conditions'])}", flush=True)
    for name in cfg["gen_task"]:
        collect_task(cfg, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default=CONFIG)
    collect_benchmark(parser.parse_args().config)


if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
