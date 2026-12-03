"""Convert RoboTwin HDF5 trajectories to LeRobot v3 with Cartesian actions and episode pairing."""

import argparse
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME

from XPolicyLab.scripts.transform_lerobot_v30_format import (
    CAMERA_CANDIDATES,
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_NAME,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    DatasetConfig,
    _build_motor_names_from_dims,
    _choose_instruction,
    _collect_target_input_files,
    _dims_from_robot_action_info,
    _discover_conversion_targets,
    _ensure_2d_float32,
    _extract_action,
    _extract_qpos,
    _find_camera_array,
    _find_instructions,
    _get_nested,
    _pad_state_to_target_dims,
    _print_matched_targets,
    _resolve_image_hw,
    configure_video_encoding,
)
from XPolicyLab.utils.data_loader import load
from XPolicyLab.utils.load_file import load_yaml
from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_robot_state_schema

ENV_CFG_ROOT = PROJECT_ROOT / "env_cfg"
GRIPPER_BINARIZE_THRESHOLD = 0.5


def _binarize_gripper(values, threshold=GRIPPER_BINARIZE_THRESHOLD):
    return (np.asarray(values, dtype=np.float32) >= threshold).astype(np.float32)


def _binarize_joint_grippers(array, robot_action_dim_info):
    arr = np.asarray(array, dtype=np.float32).copy()
    offset = 0
    for arm_dim, ee_dim in zip(
        robot_action_dim_info["arm_dim"],
        robot_action_dim_info["ee_dim"],
        strict=True,
    ):
        offset += arm_dim
        arr[:, offset : offset + ee_dim] = _binarize_gripper(arr[:, offset : offset + ee_dim])
        offset += ee_dim
    return arr


def _load_env_metadata(env_cfg_type):
    env_cfg = load_yaml(str(ENV_CFG_ROOT / f"{env_cfg_type}.yml"))

    robot_name = env_cfg["config"]["robot"]
    robot_action_dim_info = get_robot_action_dim_info(env_cfg_type)

    fps = env_cfg.get("observation", {}).get("collect_freq", 50)

    return robot_name, robot_action_dim_info, fps


def _plan_target_metadata(targets):
    max_per_arm_dims = []
    max_gripper_dims = []
    metadata = {}
    max_fps = 0

    for bench_name, task_name, env_cfg_type in targets:

        robot_name, robot_action_dim_info, fps = _load_env_metadata(
            env_cfg_type
        )

        per_arm_dims = _dims_from_robot_action_info(
            robot_action_dim_info
        )

        gripper_dims = robot_action_dim_info["ee_dim"]
        if any(dim not in (1, 2) for dim in gripper_dims):
            raise ValueError(
                f"{env_cfg_type}: expected one or two values per gripper, got {gripper_dims}"
            )

        if len(max_per_arm_dims) < len(per_arm_dims):
            extra_arms = len(per_arm_dims) - len(max_per_arm_dims)
            max_per_arm_dims.extend([0] * extra_arms)
            max_gripper_dims.extend([0] * extra_arms)

        for index, (joint_dim, gripper_dim) in enumerate(
            zip(per_arm_dims, gripper_dims, strict=True)
        ):
            max_per_arm_dims[index] = max(max_per_arm_dims[index], joint_dim)
            max_gripper_dims[index] = max(max_gripper_dims[index], gripper_dim)

        max_fps = max(max_fps, fps)

        metadata[(bench_name, task_name, env_cfg_type)] = {
            "robot_name": robot_name,
            "robot_action_dim_info": robot_action_dim_info,
            "fps": fps,
            "per_arm_dims": per_arm_dims,
        }

    return metadata, max_per_arm_dims, max_gripper_dims, max_fps


def _build_cartesian_names(gripper_dims, pose_names):
    arm_names = ("arm",) if len(gripper_dims) == 1 else ("left", "right")
    names = []
    for arm, gripper_dim in zip(arm_names, gripper_dims, strict=True):
        names.extend(f"{arm}_{name}" for name in pose_names)
        if gripper_dim == 1:
            names.append(f"{arm}_gripper")
        else:
            names.extend((f"{arm}_gripper_left", f"{arm}_gripper_right"))
    return names


def _read_cartesian_inputs(data, group, schema, num_frames):
    arrays = []
    for key, width in schema.items():
        field = f"/{group}/{key}"
        values = _get_nested(data, group, key)
        if values is None and len(schema) == 2:
            # Older single-arm episodes use the same left-side keys as dual-arm episodes.
            values = _get_nested(data, group, f"left_{key}")
        if values is None:
            raise ValueError(f"Missing HDF5 dataset {field}")
        array = _ensure_2d_float32(values, field)
        expected_shape = (num_frames, width)
        if array.shape != expected_shape:
            raise ValueError(f"{field} expected shape {expected_shape}, got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{field} contains non-finite values")
        if key.endswith("ee_poses"):
            norms = np.linalg.norm(array[:, 3:7], axis=1)
            if not np.allclose(norms, 1, atol=1e-3, rtol=0):
                raise ValueError(f"{field} contains non-unit quaternions")
        arrays.append(array)
    return arrays


def _extract_cartesian_state_action(data, robot_action_dim_info, num_frames):
    """Use same-row current/target poses and world-frame rotation increments."""
    schema = get_robot_state_schema("ee", robot_action_dim_info, source_type="dataset")
    current = _read_cartesian_inputs(data, "state", schema, num_frames)
    target = _read_cartesian_inputs(data, "action", schema, num_frames)
    state_parts = []
    action_parts = []

    for current_pose, current_gripper, target_pose, target_gripper in zip(
        current[::2], current[1::2], target[::2], target[1::2], strict=True,
    ):
        # The stored pose is XYZ + WXYZ. SciPy expects XYZW.
        current_rotation = Rotation.from_quat(current_pose[:, [4, 5, 6, 3]])
        target_rotation = Rotation.from_quat(target_pose[:, [4, 5, 6, 3]])
        delta_rotation = target_rotation * current_rotation.inv()
        current_gripper = _binarize_gripper(current_gripper)
        target_gripper = _binarize_gripper(target_gripper)
        state_parts.extend((current_pose[:, :3], current_rotation.as_rotvec(), current_gripper))
        action_parts.extend(
            (target_pose[:, :3] - current_pose[:, :3], delta_rotation.as_rotvec(), target_gripper)
        )

    return (
        np.concatenate(state_parts, axis=1).astype(np.float32),
        np.concatenate(action_parts, axis=1).astype(np.float32),
    )


def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    motors: list[str],
    fps: int,
    mode: Literal["video", "image"] = "video",
    *,
    gripper_dims: list[int],
    image_height: int = DEFAULT_IMAGE_HEIGHT,
    image_width: int = DEFAULT_IMAGE_WIDTH,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    root: Path | None = None,
) -> Any:

    state_names = _build_cartesian_names(gripper_dims, ("x", "y", "z", "rx", "ry", "rz"))
    action_names = _build_cartesian_names(gripper_dims, ("dx", "dy", "dz", "drx", "dry", "drz"))
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(state_names),),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(action_names),),
            "names": action_names,
        },
        "observation.state.joints": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": motors,
        },
        "action.joints": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": motors,
        },
    }

    for cam in CAMERA_CANDIDATES.keys():

        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": (
                3,
                image_height,
                image_width,
            ),
            "names": [
                "channels",
                "height",
                "width",
            ],
        }

    dataset_root = Path(HF_LEROBOT_HOME) / repo_id

    if root is None and dataset_root.exists():
        shutil.rmtree(dataset_root)

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        fps=fps,
        robot_type=robot_type,
        features=features,

        use_videos=dataset_config.use_videos,

        tolerance_s=dataset_config.tolerance_s,

        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,

        streaming_encoding=dataset_config.streaming_encoding,
        video_backend=dataset_config.video_backend,
        vcodec=dataset_config.vcodec,
    )


def finalize_dataset(dataset: Any) -> None:

    if hasattr(dataset, "stop_image_writer"):
        dataset.stop_image_writer()

    if hasattr(dataset, "finalize"):
        dataset.finalize()
        return

    meta = getattr(dataset, "meta", None)

    if meta is not None and hasattr(meta, "_close_writer"):
        meta._close_writer()


def convert_one(
    input_path,
    dataset,
    data_type,
    data_version,
    current_dims,
    target_dims,
    image_height,
    image_width,
    *,
    robot_action_dim_info,
    target_gripper_dims,
    paired=False,
):

    data = load(
        str(input_path),
        data_type=data_type,
        data_version=data_version,
    )

    joint_state = _binarize_joint_grippers(_extract_qpos(data), robot_action_dim_info)
    joint_action = _binarize_joint_grippers(_extract_action(data), robot_action_dim_info)

    if joint_state.shape != joint_action.shape:
        raise ValueError(
            f"state/action mismatch: "
            f"{joint_state.shape} vs {joint_action.shape}"
        )

    joint_state = _pad_state_to_target_dims(
        joint_state, current_dims, target_dims, "observation.state.joints",
    )
    joint_action = _pad_state_to_target_dims(
        joint_action, current_dims, target_dims, "action.joints",
    )

    state, action = _extract_cartesian_state_action(
        data, robot_action_dim_info, joint_state.shape[0],
    )
    current_cartesian_dims = [6 + dim for dim in robot_action_dim_info["ee_dim"]]
    target_cartesian_dims = [6 + dim for dim in target_gripper_dims]
    state = _pad_state_to_target_dims(
        state, current_cartesian_dims, target_cartesian_dims, "observation.state",
    )
    action = _pad_state_to_target_dims(
        action, current_cartesian_dims, target_cartesian_dims, "action",
    )

    instruction = next(iter(_find_instructions(data)), "") if paired else _choose_instruction(data)

    if not instruction:
        raise ValueError("No instruction found")

    images = {}

    for camera_name in CAMERA_CANDIDATES:

        image_array = _find_camera_array(
            data,
            camera_name,
            image_height,
            image_width,
        )

        if image_array is not None:
            images[camera_name] = image_array

    num_frames = state.shape[0]

    # Every episode carries the full declared camera feature set, matching the
    # v2.1 converter: a camera absent from the source is filled with black
    # frames, and a camera shorter than the state sequence is corrupt data.
    # Extra trailing frames are tolerated (only the first num_frames are used).
    for camera_name in CAMERA_CANDIDATES:

        image_array = images.get(camera_name)

        if image_array is None:
            if paired:
                raise ValueError(f"Missing paired camera stream {camera_name}")
            images[camera_name] = np.zeros(
                (num_frames, image_height, image_width, 3),
                dtype=np.uint8,
            )
        elif len(image_array) < num_frames:
            raise ValueError(
                f"Camera '{camera_name}' has {len(image_array)} frames but the "
                f"state sequence has {num_frames}"
            )

    for index in range(num_frames):

        frame = {
            "observation.state": state[index],
            "action": action[index],
            "observation.state.joints": joint_state[index],
            "action.joints": joint_action[index],
            "task": instruction,
        }

        for image_name, image_array in images.items():
            frame[f"observation.images.{image_name}"] = image_array[index]

        dataset.add_frame(frame)

    dataset.save_episode()


def main():

    parser = argparse.ArgumentParser(
        description="Convert RoboTwin HDF5 trajectories to LeRobot v3.0."
    )

    parser.add_argument(
        "patterns",
        nargs="*",
        help='Match expressions like "RoboDojo.*.arx_x5"',
    )
    parser.add_argument("--config", type=Path, help="Default benchmark YAML when no dataset pattern is supplied")
    parser.add_argument("--bench-same-config", type=Path, help="Convert all source groups selected in this YAML")

    parser.add_argument(
        "--repo_id",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--data_type",
        type=str,
        default=DEFAULT_DATASET_NAME,
    )

    parser.add_argument(
        "--data_version",
        type=str,
        default="v1.0",
    )

    parser.add_argument(
        "--max_episode",
        type=int,
        default=None,
        help="Maximum episodes per task and embodiment, counting complete source groups for the paired benchmark.",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default=None,
        help="Target image size as HxW, e.g. 240x320 or 480x640. "
        "Default: auto-detect from the first source frame.",
    )
    parser.add_argument(
        "--image_height",
        type=int,
        default=None,
        help="Override target image height (use with --image_width).",
    )
    parser.add_argument(
        "--image_width",
        type=int,
        default=None,
        help="Override target image width (use with --image_height).",
    )

    args = parser.parse_args()
    if args.patterns and args.patterns[0].endswith((".yml", ".yaml")):
        args.bench_same_config = Path(args.patterns.pop(0))
    elif not args.patterns and args.bench_same_config is None:
        args.bench_same_config = args.config

    records = {}
    if args.bench_same_config:
        from scripts.bench_same import benchmark_name, conversion_inputs, export_directory, load_config
        if args.patterns:
            parser.error("Use gen_task in the benchmark YAML to select tasks for paired conversion")
        if args.max_episode is not None and args.max_episode < 1:
            parser.error("--max_episode must be at least 1 for paired conversion")
        cfg = load_config(args.bench_same_config)
        if args.max_episode is not None:
            cfg["episode_num"] = min(cfg["episode_num"], args.max_episode)
        target_inputs, records = conversion_inputs(cfg)
        targets = [row[:3] for row in target_inputs]
    else:
        if not args.patterns:
            parser.error("Provide dataset patterns or --bench-same-config")
        targets = _discover_conversion_targets(args.patterns)
        target_inputs = _collect_target_input_files(targets)
        if args.max_episode is None:
            args.max_episode = 200

    if not targets:
        raise FileNotFoundError(
            f"No matching targets found: {args.patterns}"
        )

    metadata_by_target, target_dims, target_gripper_dims, max_fps = (
        _plan_target_metadata(targets)
    )

    _print_matched_targets(target_inputs)

    image_height, image_width = _resolve_image_hw(args, target_inputs)
    print(f"Image size: {image_height}x{image_width}")

    repo_id = (
        args.repo_id
        or (f"robotwin_{benchmark_name(cfg)}_v30"
            if records else
            f"unified_{'_'.join(pattern.replace('*', 'all').replace('.', '_') for pattern in args.patterns)}".lower())
    )

    motors = _build_motor_names_from_dims(target_dims)
    destination = Path(HF_LEROBOT_HOME) / repo_id
    with export_directory(destination) if records else nullcontext(None) as root:
        convert_targets(args, repo_id, root, target_inputs, metadata_by_target, target_dims, motors,
                        target_gripper_dims, cfg["fps"] if records else max_fps, image_height, image_width, records)
    print(f"Saved dataset to {destination}")


def convert_targets(args, repo_id, root, target_inputs, metadata_by_target, target_dims, motors,
                    target_gripper_dims, fps, image_height, image_width, records):
    dataset = create_empty_dataset(
        repo_id=repo_id,
        robot_type="unified_robot",
        motors=motors,
        fps=fps or 50,
        root=root,

        # IMPORTANT
        mode="video",
        gripper_dims=target_gripper_dims,
        image_height=image_height,
        image_width=image_width,

        dataset_config=DEFAULT_DATASET_CONFIG,
    )

    failures = []
    total_success = 0
    total_files = 0
    episode_limit = None if records else args.max_episode
    pairing = []
    baselines = {}
    try:
        configure_video_encoding(dataset, DEFAULT_DATASET_CONFIG)
        for (
            bench_name,
            task_name,
            env_cfg_type,
            input_dir,
            input_files,
        ) in target_inputs:

            task_success = 0

            if not input_files:

                failures.append(
                    (
                        str(input_dir),
                        "No .hdf5 or .h5 files found",
                    )
                )

                continue

            metadata = metadata_by_target[(bench_name, task_name, env_cfg_type)]
            current_dims = metadata["per_arm_dims"]

            for input_path in tqdm(
                input_files,
                desc=f"Converting {bench_name}/{task_name}/{env_cfg_type}",
            ):

                total_files += 1

                if episode_limit is not None and task_success >= episode_limit:

                    print(
                        "Reached "
                        f"max_episode={episode_limit} "
                        f"for {bench_name}/{task_name}/{env_cfg_type}"
                    )

                    break

                try:

                    convert_one(
                        input_path,
                        dataset,
                        args.data_type,
                        args.data_version,
                        current_dims,
                        target_dims,
                        image_height,
                        image_width,
                        robot_action_dim_info=metadata["robot_action_dim_info"],
                        target_gripper_dims=target_gripper_dims,
                        paired=bool(records),
                    )

                    if records:
                        record = records[input_path]
                        index = dataset.meta.total_episodes - 1
                        source_id = record["source_episode_id"]
                        if record["perturbation"] == "baseline":
                            baselines[source_id] = index
                        pairing.append(dict(record, episode_index=index, baseline_episode_index=baselines[source_id]))
                    task_success += 1
                    total_success += 1

                except Exception as exc:

                    if records:
                        raise RuntimeError(f"Paired conversion failed at {input_path}") from exc
                    print(exc)

                    failures.append(
                        (
                            str(input_path),
                            str(exc),
                        )
                    )

    finally:

        finalize_dataset(dataset)

    if records:
        if len(pairing) != len(records) or len(pairing) != dataset.meta.total_episodes:
            raise ValueError("Incomplete paired export")
        from scripts.bench_same import verify_inputs, write_episode_pairing
        verify_inputs(records)
        write_episode_pairing(root, pairing)
    print(f"Unified target dims per arm: {target_dims}")

    print(
        f"Converted {total_success}/{total_files} "
        f"files to {Path(HF_LEROBOT_HOME) / repo_id}"
    )

    if failures:

        print("Failed files:")

        for file_path, reason in failures:
            print(f"  - {file_path}: {reason}")

    if total_success == 0:
        raise RuntimeError("No episodes were converted. Check the source HDF5 paths and fields above.")


if __name__ == "__main__":
    main()
