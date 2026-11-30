"""Single-factor and compositional interventions on SAPIEN's renderer during pose replay."""
from contextlib import ExitStack, contextmanager
import hashlib
from pathlib import Path

import numpy as np
import sapien

from ._GLOBAL_CONFIGS import ASSETS_PATH, TEXTURES_PATH


COLOR_BOUND_TASKS = frozenset({"handover_block", "stack_blocks_two"})
TASK_EXCLUDED_DISTRACTORS = {
    "handover_block": frozenset({"086_woodenblock"}),
    "stack_blocks_two": frozenset({"086_woodenblock"}),
}
DEFAULT_LAYOUT_OBJECTS = ("047_mouse", "048_stapler", "073_rubikscube", "086_woodenblock", "107_soap")
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})

DEFAULT_VISUAL_OPTIONS = {
    "texture_split": "seen",
    "layout_objects": list(DEFAULT_LAYOUT_OBJECTS),
    "layout_max_props": 3,
    "appearance_mode": "auto",  # "auto", "tint", or "texture"
    "preserve_color_semantics": True,
    "lighting_move_lights": True,
    "camera_yaw_deg": [18.0, 32.0],
    "camera_pitch_deg": [-5.0, 5.0],
    "camera_distance_scale": [0.93, 1.07],
    "camera_visibility_margin": 0.04,
}


class NoLayoutSpace(Exception):
    """A source trajectory has no visible, unoccupied place for a distractor."""


def resolve_visual_options(overrides=None):
    options = dict(DEFAULT_VISUAL_OPTIONS)
    options["layout_objects"] = list(DEFAULT_VISUAL_OPTIONS["layout_objects"])
    options["camera_yaw_deg"] = list(DEFAULT_VISUAL_OPTIONS["camera_yaw_deg"])
    options["camera_pitch_deg"] = list(DEFAULT_VISUAL_OPTIONS["camera_pitch_deg"])
    options["camera_distance_scale"] = list(DEFAULT_VISUAL_OPTIONS["camera_distance_scale"])
    if not overrides:
        return options
    for key, value in overrides.items():
        if key not in DEFAULT_VISUAL_OPTIONS:
            raise ValueError(f"Unknown visual_options key: {key}")
        options[key] = value
    if options["texture_split"] not in ("seen", "unseen", "all"):
        raise ValueError(f"Invalid texture_split: {options['texture_split']}")
    if options["appearance_mode"] not in ("auto", "tint", "texture"):
        raise ValueError(f"Invalid appearance_mode: {options['appearance_mode']}")
    if not isinstance(options["layout_max_props"], int) or options["layout_max_props"] < 1:
        raise ValueError(f"Invalid layout_max_props: {options['layout_max_props']}")
    return options


def _materials(bodies):
    # pybind may return different wrappers for the same underlying material.
    # RenderMaterial implements value/handle equality but is unhashable.
    materials = []
    for body in bodies:
        for shape in body.render_shapes:
            for part in shape.parts:
                material = part.material
                if material not in materials:
                    materials.append(material)
    return materials


def _refresh_render_bodies(bodies):
    # SAPIEN 3.0.0b1 rebuilds RT material/texture bindings on scene changes.
    # Re-register just the visual components. Entity IDs and PhysX stay intact.
    for body in bodies:
        body.disable()
        body.enable()


@contextmanager
def _edit_materials(task, entities, restore, *, allowed_shared=None):
    bodies = list(task.scene.render_system.render_bodies)
    targets = [body for body in bodies if body.entity in entities and body.render_shapes]
    selected = _materials(targets)
    excluded_entities = entities if allowed_shared is None else (entities | allowed_shared)
    others = _materials(b for b in bodies if b.entity not in excluded_entities)
    selected = [material for material in selected if material not in others]
    if not selected:
        raise ValueError("No independently editable render materials found for this condition")
    # The stack restores the properties first, then refreshes the original look.
    restore.callback(_refresh_render_bodies, targets)
    yield selected
    _refresh_render_bodies(targets)


def _change(stack, obj, name, value):
    stack.callback(setattr, obj, name, getattr(obj, name))
    setattr(obj, name, value)


def _scene_entities(task):
    robot = {link.entity for arm in (task.robot.left_entity, task.robot.right_entity)
             for link in arm.get_links()}
    scenery = {task.table, task.wall.actor}
    objects = {entity for entity in task.scene.get_all_actors()
               if entity not in scenery and entity not in robot and entity.get_name() != "ground"}
    return robot, objects


def _texture_pool(split="seen"):
    root = Path(TEXTURES_PATH)
    if split == "all":
        candidates = []
        for sub in ("seen", "unseen"):
            folder = root / sub
            if folder.is_dir():
                candidates.extend(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not candidates and root.is_dir():
            candidates = [p for p in root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        pool = sorted(set(candidates))
    else:
        folder = root / split
        pool = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if folder.is_dir() else []
    if not pool:
        raise FileNotFoundError(f"No background textures found in {root} for split '{split}'")
    return pool


def _background(task, rng, stack, options):
    split = options["texture_split"]
    pool = _texture_pool(split)
    params = {
        "texture_split": split,
        "target_entity_ids": [task.table.per_scene_id, task.wall.actor.per_scene_id],
    }
    for name, entity in (("table", task.table), ("wall", task.wall.actor)):
        file = pool[rng.integers(len(pool))]
        texture = sapien.render.RenderTexture2D(str(file))
        with _edit_materials(task, {entity}, stack) as materials:
            for material in materials:
                _change(stack, material, "base_color_texture", texture)
                _change(stack, material, "base_color", [1, 1, 1, 1])
        params[name] = file.relative_to(TEXTURES_PATH).as_posix()
    return params


def _rotation_matrix_axis_angle(axis, radians):
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.eye(3)
    x, y, z = axis / norm
    c, s = np.cos(radians), np.sin(radians)
    t = 1.0 - c
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])


def _lighting(task, rng, stack, options):
    ambient = rng.uniform(0.13, 0.42, 3).tolist()
    stack.callback(task.scene.set_ambient_light, list(task.scene.ambient_light))
    task.scene.set_ambient_light(ambient)
    colors = []
    direction_offsets = []
    point_positions = []
    move_lights = bool(options["lighting_move_lights"])

    for light in task.direction_light_lst:
        color = rng.uniform(0.2, 1.15, 3).tolist()
        stack.callback(light.set_color, light.get_color().copy())
        light.set_color(color)
        colors.append(color)
        if move_lights and hasattr(light, "entity") and light.entity is not None:
            orig_pose = light.entity.get_pose()
            stack.callback(light.entity.set_pose, orig_pose)
            yaw = float(rng.uniform(-35.0, 35.0))
            pitch = float(rng.uniform(-15.0, 15.0))
            rot = (_rotation_matrix_axis_angle([0, 0, 1], np.deg2rad(yaw))
                   @ _rotation_matrix_axis_angle([0, 1, 0], np.deg2rad(pitch)))
            mat = orig_pose.to_transformation_matrix().copy()
            mat[:3, :3] = rot @ mat[:3, :3]
            light.entity.set_pose(sapien.Pose(mat))
            direction_offsets.append({"yaw_deg": yaw, "pitch_deg": pitch})

    for light in task.point_light_lst:
        color = rng.uniform(0.2, 1.15, 3).tolist()
        stack.callback(light.set_color, light.get_color().copy())
        light.set_color(color)
        colors.append(color)
        if move_lights and hasattr(light, "entity") and light.entity is not None:
            orig_pose = light.entity.get_pose()
            stack.callback(light.entity.set_pose, orig_pose)
            delta = rng.uniform([-0.35, -0.35, -0.20], [0.35, 0.35, 0.25])
            new_p = np.asarray(orig_pose.p, dtype=np.float64) + delta
            new_p[2] = max(float(new_p[2]), 1.2)
            light.entity.set_pose(sapien.Pose(new_p, orig_pose.q))
            point_positions.append(new_p.tolist())

    params = {"ambient": ambient, "lights": colors}
    if direction_offsets:
        params["direction_light_rotations"] = direction_offsets
    if point_positions:
        params["point_light_positions"] = point_positions
    return params


def _tint_rgb(rgb, tint, robot_skin):
    if robot_skin:
        return 0.4 * rgb + 0.6 * tint
    # Keep markings and the dominant hues of task cues such as red/green blocks.
    # A small lift also makes the finish visible on dark objects.
    return rgb * (0.30 + 0.50 * tint) + 0.12 * tint


def _tinted_texture(texture, tint, robot_skin, *, preserve_base_color=None):
    # In SAPIEN's rt/camera.rchit, diffuse texels override the material's
    # base_color. Recolour a private copy so shared textures and alpha survive.
    pixels = texture.download().copy(order="C")
    integer = np.issubdtype(pixels.dtype, np.integer)
    scale = np.iinfo(pixels.dtype).max if integer else 1.0
    rgb = pixels[..., :3].astype(np.float32) / scale
    if preserve_base_color is not None:
        # Modulate the original cue color with surface luminance so blocks gain
        # rich material texture while staying faithful to color-bound prompts.
        base = np.asarray(preserve_base_color[:3], dtype=np.float32)
        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        gain = 0.45 + 0.70 * luma[..., None]
        tinted = np.clip(base * gain + 0.06 * tint, 0.0, 1.0)
    else:
        tinted = np.empty_like(rgb)
        for channel, gain in enumerate(tint[:3]):
            tinted[..., channel] = _tint_rgb(rgb[..., channel], gain, robot_skin)
        tinted = np.clip(tinted, 0.0, 1.0)
    pixels[..., :3] = np.rint(tinted * scale) if integer else tinted
    return sapien.render.RenderTexture2D(
        pixels, texture.format, mipmap_levels=texture.mipmap_levels,
        filter_mode=texture.filter_mode, address_mode=texture.address_mode,
        srgb=texture.is_srgb and pixels.dtype == np.uint8,
    )


def _sample_tint(rng):
    return rng.permutation(rng.uniform([0.08, 0.35, 0.80], [0.20, 0.55, 0.98])).astype(np.float32)


def _appearance(task, rng, stack, robot_skin, options):
    robot, objects = _scene_entities(task)
    targets = robot if robot_skin else objects
    if robot_skin:
        tint = _sample_tint(rng)
        roughness = float(rng.uniform(0.15, 0.45))
        metallic = float(rng.uniform(0.3, 0.65))
        textures = []
        with _edit_materials(task, targets, stack) as materials:
            for material in materials:
                texture = material.base_color_texture
                if texture is None:
                    color = np.array(material.base_color, dtype=np.float32)
                    color[:3] = _tint_rgb(color[:3], tint, True)
                    _change(stack, material, "base_color", color.tolist())
                else:
                    tinted = next((result for source, result in textures if source == texture), None)
                    if tinted is None:
                        tinted = _tinted_texture(texture, tint, True)
                        textures.append((texture, tinted))
                    _change(stack, material, "base_color_texture", tinted)
                _change(stack, material, "roughness", roughness)
                _change(stack, material, "metallic", metallic)
        return {
            "tint": tint.tolist(),
            "roughness": roughness,
            "metallic": metallic,
            "target_entity_ids": sorted(entity.per_scene_id for entity in targets),
        }

    # For task objects, perturb each entity independently so multi-object tasks
    # get distinct per-object surface changes instead of a uniform global tint.
    mode = options["appearance_mode"]
    preserve_cue = bool(options["preserve_color_semantics"]) and (task.task_name in COLOR_BOUND_TASKS)
    texture_pool = None
    if mode in ("auto", "texture"):
        try:
            texture_pool = _texture_pool(options["texture_split"])
        except FileNotFoundError:
            texture_pool = None

    sorted_targets = sorted(targets, key=lambda entity: entity.per_scene_id)
    per_entity_params = []
    mutated_materials = []
    color_shifted = False

    with _edit_materials(task, targets, stack) as allowed_materials:
        all_bodies = list(task.scene.render_system.render_bodies)
        for entity in sorted_targets:
            entity_bodies = [b for b in all_bodies if b.entity == entity and b.render_shapes]
            entity_mats = [m for m in _materials(entity_bodies)
                           if m in allowed_materials and m not in mutated_materials]
            if not entity_mats:
                continue

            tint = _sample_tint(rng)
            roughness = float(rng.uniform(0.15, 0.55))
            metallic = float(rng.uniform(0.15, 0.65))
            textures_cache = []
            applied_texture = None

            for material in entity_mats:
                mutated_materials.append(material)
                texture = material.base_color_texture
                use_surface_tex = (
                    texture is None
                    and texture_pool is not None
                    and (mode == "texture" or (mode == "auto" and rng.random() < 0.7))
                )
                if use_surface_tex:
                    file = texture_pool[rng.integers(len(texture_pool))]
                    raw_tex = sapien.render.RenderTexture2D(str(file))
                    if preserve_cue:
                        orig_color = np.array(material.base_color, dtype=np.float32)
                        surface_tex = _tinted_texture(raw_tex, tint, False, preserve_base_color=orig_color)
                    else:
                        surface_tex = raw_tex
                        color_shifted = True
                    _change(stack, material, "base_color_texture", surface_tex)
                    _change(stack, material, "base_color", [1, 1, 1, 1])
                    applied_texture = file.relative_to(TEXTURES_PATH).as_posix()
                elif texture is None:
                    color = np.array(material.base_color, dtype=np.float32)
                    if preserve_cue:
                        # Subtle brightness/saturation modulation without flipping hue.
                        gain = float(rng.uniform(0.60, 0.85))
                        color[:3] = np.clip(color[:3] * gain + 0.08 * tint, 0.0, 1.0)
                    else:
                        color[:3] = _tint_rgb(color[:3], tint, False)
                        color_shifted = True
                    _change(stack, material, "base_color", color.tolist())
                else:
                    # Keep existing UV markings (e.g. QR codes, scale displays) legible.
                    tinted = next((result for source, result in textures_cache if source == texture), None)
                    if tinted is None:
                        tinted = _tinted_texture(texture, tint, False)
                        textures_cache.append((texture, tinted))
                    _change(stack, material, "base_color_texture", tinted)
                    if not preserve_cue:
                        color_shifted = True
                _change(stack, material, "roughness", roughness)
                _change(stack, material, "metallic", metallic)

            entry = {
                "entity_id": entity.per_scene_id,
                "entity_name": entity.get_name(),
                "tint": tint.tolist(),
                "roughness": roughness,
                "metallic": metallic,
            }
            if applied_texture is not None:
                entry["surface_texture"] = applied_texture
            per_entity_params.append(entry)

    return {
        "appearance_mode": mode,
        "color_semantic_preserved": preserve_cue,
        "color_semantic_shifted": color_shifted,
        "per_entity": per_entity_params,
        "target_entity_ids": [entity.per_scene_id for entity in sorted_targets],
    }


def _camera_visibility_ratio(task, head, object_bodies, poses, candidate_pose, margin):
    if not object_bodies or len(poses) == 0:
        return 1.0
    sample_indices = np.linspace(0, max(len(poses) - 2, 0), min(5, max(len(poses) - 1, 1)), dtype=int)
    visible, total = 0, 0
    for idx in sample_indices:
        task.scene.unpack_poses(poses[int(idx)].tobytes())
        head.entity.set_pose(candidate_pose)
        task.scene.update_render()
        projection = head.get_intrinsic_matrix() @ head.get_extrinsic_matrix()[:3]
        for body in object_bodies:
            aabb = body.get_global_aabb_fast()
            center = 0.5 * (np.asarray(aabb[0], dtype=np.float64) + np.asarray(aabb[1], dtype=np.float64))
            u, v, z = projection @ np.r_[center, 1.0]
            total += 1
            if z > 0:
                nx = u / (z * head.width)
                ny = v / (z * head.height)
                if margin < nx < (1.0 - margin) and margin < ny < (1.0 - margin):
                    visible += 1
    return float(visible / total) if total else 1.0


def _camera(task, rng, poses, stack, options):
    cameras = task.cameras
    head = cameras.static_camera_list[cameras.static_camera_name.index("head_camera")]
    original_pose = head.entity.get_pose()
    stack.callback(head.entity.set_pose, original_pose)

    _, objects = _scene_entities(task)
    object_bodies = [b for b in task.scene.render_system.render_bodies
                     if b.entity in objects and b.render_shapes]

    yaw_lo, yaw_hi = options["camera_yaw_deg"]
    pitch_lo, pitch_hi = options["camera_pitch_deg"]
    dist_lo, dist_hi = options["camera_distance_scale"]
    margin = float(options["camera_visibility_margin"])

    pivot = np.array([*task.table_xy_bias, 0.84 + task.table_z_bias], dtype=np.float64)
    base_matrix = original_pose.to_transformation_matrix().copy()

    best = None
    for attempt in range(16):
        yaw = float(rng.choice([-1, 1]) * rng.uniform(yaw_lo, yaw_hi))
        pitch = float(rng.uniform(pitch_lo, pitch_hi))
        dist_scale = float(rng.uniform(dist_lo, dist_hi))

        rot_yaw = _rotation_matrix_axis_angle([0, 0, 1], np.deg2rad(yaw))
        matrix = base_matrix.copy()
        matrix[:3, 3] = pivot + dist_scale * (rot_yaw @ (matrix[:3, 3] - pivot))
        matrix[:3, :3] = rot_yaw @ matrix[:3, :3]
        # Pitch around camera's local left axis (+Y in SAPIEN camera frame).
        left_axis = matrix[:3, 1]
        rot_pitch = _rotation_matrix_axis_angle(left_axis, np.deg2rad(pitch))
        matrix[:3, 3] = pivot + rot_pitch @ (matrix[:3, 3] - pivot)
        matrix[:3, :3] = rot_pitch @ matrix[:3, :3]

        pose = sapien.Pose(matrix)
        ratio = _camera_visibility_ratio(task, head, object_bodies, poses, pose, margin)
        candidate = (ratio, yaw, pitch, dist_scale, matrix, pose, attempt + 1)
        if best is None or ratio > best[0]:
            best = candidate
        if ratio >= 1.0:
            break

    ratio, yaw, pitch, dist_scale, matrix, pose, attempts = best
    # Restore poses[0] and original pose cleanly after visibility probing.
    if len(poses) > 0:
        task.scene.unpack_poses(poses[0].tobytes())
    head.entity.set_pose(original_pose)
    task.scene.update_render()

    params = {
        "yaw_degrees": yaw,
        "pitch_degrees": pitch,
        "distance_scale": dist_scale,
        "visibility_ratio": ratio,
        "visibility_attempts": attempts,
        "camera_to_world_sapien": matrix.tolist(),
    }
    return params, lambda: head.entity.set_pose(pose)


def _excluded_distractors(task, task_object_names):
    excluded = set(task_object_names)
    excluded.update(TASK_EXCLUDED_DISTRACTORS.get(getattr(task, "task_name", ""), ()))
    if any("block" in name.lower() or "box" in name.lower() for name in task_object_names):
        excluded.add("086_woodenblock")
    return excluded


def _layout(task, rng, poses, stack, options, *, set_camera=None):
    robot, objects = _scene_entities(task)
    protected_entities = robot | objects
    protected = [b for b in task.scene.render_system.render_bodies
                 if b.entity in protected_entities and b.render_shapes]
    head = task.cameras.static_camera_list[cameras_index(task.cameras, "head_camera")]
    if len(poses) > 0:
        task.scene.unpack_poses(poses[0].tobytes())
    if set_camera is not None:
        set_camera()
    task.scene.update_render()
    projection = head.get_intrinsic_matrix() @ head.get_extrinsic_matrix()[:3]
    bounds = []
    for frame in poses:
        task.scene.unpack_poses(frame.tobytes())
        bounds.extend(b.get_global_aabb_fast() for b in protected)
    bounds = np.asarray(bounds)

    root = Path(ASSETS_PATH) / "objects"
    pool = []
    task_objects = {entity.get_name() for entity in objects}
    excluded = _excluded_distractors(task, task_objects)
    for name in options["layout_objects"]:
        if name in excluded:
            continue
        folder = root / name
        if not folder.is_dir():
            continue
        visuals = folder / "visual" if (folder / "visual").is_dir() else folder
        pool.extend(sorted([*visuals.glob("base*.glb"), *visuals.glob("textured*.obj")]))
    if not pool:
        raise FileNotFoundError(f"No RoboTwin distractor meshes found under {root} for {options['layout_objects']}")

    body = sapien.render.RenderBodyComponent()
    table_pose = task.table.get_pose()
    max_props = int(options["layout_max_props"])
    # Candidate centers are in table coordinates. Reject intersections with
    # any robot link/task actor at ANY recorded frame, and with other props.
    centers = [(x, y) for x in np.linspace(-0.49, 0.49, 11) for y in np.linspace(-0.25, 0.25, 7)]
    props = []
    for idx in rng.permutation(len(centers)):
        location = table_pose.p.copy()
        location[:2] += centers[idx]
        u, v, z = projection @ np.r_[location + [0, 0, 0.03], 1]
        if z <= 0 or not (0.03 < u / (z * head.width) < 0.97 and 0.03 < v / (z * head.height) < 0.97):
            continue
        lower = location + [-0.055, -0.055, -0.004]
        upper = location + [0.055, 0.055, 0.105]
        if np.any(np.all((bounds[:, 0] <= upper) & (bounds[:, 1] >= lower), axis=1)):
            continue
        file = pool[rng.integers(len(pool))]
        shape = sapien.render.RenderShapeTriangleMesh(str(file))
        vertices = np.concatenate([part.vertices for part in shape.parts])
        # RoboTwin's everyday-object meshes use Y up. Fit their visible bounds
        # onto the tabletop, including meshes with an offset origin.
        vertices = vertices[:, [0, 2, 1]].copy()
        vertices[:, 1] *= -1
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        scale = float(rng.uniform(0.055, 0.09) / np.max(hi - lo))
        shape.scale = [scale] * 3
        origin = location - scale * np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        pose = sapien.Pose(origin, [2 ** -0.5, 2 ** -0.5, 0, 0])
        shape.local_pose = table_pose.inv() * pose
        body.attach(shape)
        props.append({"asset": file.relative_to(root).as_posix(), "scale": scale,
                      "position": origin.tolist(), "quaternion_wxyz": pose.q.tolist()})
        bounds = np.concatenate([bounds, [[lower, upper]]])
        if len(props) == max_props:
            break
    if not props:
        raise NoLayoutSpace("No free visible tabletop location on this trajectory")
    # Add a render component to an existing static entity. The PhysX scene
    # and the ordered entity array consumed by unpack_poses stay intact.
    task.table.add_component(body)
    stack.callback(task.table.remove_component, body)
    return {"props": props}


def cameras_index(cameras, name):
    return cameras.static_camera_name.index(name)


def _derive_seed(base_seed, component):
    payload = f"{base_seed}:{component}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _apply_atomic(task, component, rng, poses, stack, options, *, set_camera=None):
    if component == "background":
        return _background(task, rng, stack, options), None
    if component == "lighting":
        return _lighting(task, rng, stack, options), None
    if component == "camera_static":
        return _camera(task, rng, poses, stack, options)
    if component in ("appearance", "robot"):
        return _appearance(task, rng, stack, component == "robot", options), None
    if component == "layout":
        return _layout(task, rng, poses, stack, options, set_camera=set_camera), None
    raise ValueError(f"Unknown condition component: {component}")


@contextmanager
def render_condition(task, condition, visual_seed, poses, *, components=None, visual_options=None):
    options = resolve_visual_options(visual_options)
    if components is None:
        components = () if condition == "baseline" else (condition,)
    else:
        components = tuple(components)

    # Order camera_static before layout so distractors are checked against the
    # active (possibly rotated) head camera frustum.
    ordered = sorted(components, key=lambda name: (0 if name == "camera_static" else 1, components.index(name)))

    with ExitStack() as stack:
        if not ordered:
            yield {}, None
            return

        if len(ordered) == 1:
            rng = np.random.default_rng(visual_seed)
            params, per_frame = _apply_atomic(task, ordered[0], rng, poses, stack, options)
            yield params, per_frame
            return

        per_frame_hooks = []
        component_params = {}
        target_ids = set()
        active_camera_hook = None
        for component in ordered:
            comp_rng = np.random.default_rng(_derive_seed(visual_seed, component))
            c_params, hook = _apply_atomic(
                task, component, comp_rng, poses, stack, options, set_camera=active_camera_hook,
            )
            component_params[component] = c_params
            if "target_entity_ids" in c_params:
                target_ids.update(c_params["target_entity_ids"])
            if hook is not None:
                per_frame_hooks.append(hook)
                if component == "camera_static":
                    active_camera_hook = hook

        params = {
            "components": list(components),
            "component_params": component_params,
        }
        if target_ids:
            params["target_entity_ids"] = sorted(target_ids)

        if not per_frame_hooks:
            per_frame = None
        elif len(per_frame_hooks) == 1:
            per_frame = per_frame_hooks[0]
        else:
            def per_frame():
                for hook in per_frame_hooks:
                    hook()
        yield params, per_frame
