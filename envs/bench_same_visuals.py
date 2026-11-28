"""Single-factor interventions on SAPIEN's renderer during pose replay."""
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import sapien

from ._GLOBAL_CONFIGS import ASSETS_PATH, TEXTURES_PATH


class NoLayoutSpace(Exception):
    """A source trajectory has no visible, unoccupied place for a distractor."""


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
def _edit_materials(task, entities, restore):
    bodies = list(task.scene.render_system.render_bodies)
    targets = [body for body in bodies if body.entity in entities and body.render_shapes]
    selected = _materials(targets)
    others = _materials(b for b in bodies if b.entity not in entities)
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


def _background(task, rng, stack):
    pool = sorted(p for p in (Path(TEXTURES_PATH) / "seen").iterdir()
                  if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not pool:
        raise FileNotFoundError(f"No background textures in {TEXTURES_PATH}/seen")
    params = {"target_entity_ids": [task.table.per_scene_id, task.wall.actor.per_scene_id]}
    for name, entity in (("table", task.table), ("wall", task.wall.actor)):
        file = pool[rng.integers(len(pool))]
        texture = sapien.render.RenderTexture2D(str(file))
        with _edit_materials(task, {entity}, stack) as materials:
            for material in materials:
                _change(stack, material, "base_color_texture", texture)
                _change(stack, material, "base_color", [1, 1, 1, 1])
        params[name] = file.relative_to(TEXTURES_PATH).as_posix()
    return params


def _lighting(task, rng, stack):
    ambient = rng.uniform(0.13, 0.42, 3).tolist()
    stack.callback(task.scene.set_ambient_light, list(task.scene.ambient_light))
    task.scene.set_ambient_light(ambient)
    colors = []
    for light in task.direction_light_lst + task.point_light_lst:
        color = rng.uniform(0.2, 1.15, 3).tolist()
        stack.callback(light.set_color, light.get_color().copy())
        light.set_color(color)
        colors.append(color)
    return {"ambient": ambient, "lights": colors}


def _tint_rgb(rgb, tint, robot_skin):
    if robot_skin:
        return 0.4 * rgb + 0.6 * tint
    # Keep markings and the dominant hues of task cues such as red/green blocks.
    # A small lift also makes the finish visible on dark objects.
    return rgb * (0.30 + 0.50 * tint) + 0.12 * tint


def _tinted_texture(texture, tint, robot_skin):
    # In SAPIEN's rt/camera.rchit, diffuse texels override the material's
    # base_color. Recolour a private copy so shared textures and alpha survive.
    pixels = texture.download().copy(order="C")
    integer = np.issubdtype(pixels.dtype, np.integer)
    scale = np.iinfo(pixels.dtype).max if integer else 1.0
    for channel, gain in enumerate(tint[:pixels.shape[-1]]):
        values = pixels[..., channel]
        tinted = _tint_rgb(values.astype(np.float32) / scale, gain, robot_skin)
        values[:] = np.rint(np.clip(tinted, 0, 1) * scale) if integer else tinted
    return sapien.render.RenderTexture2D(
        pixels, texture.format, mipmap_levels=texture.mipmap_levels,
        filter_mode=texture.filter_mode, address_mode=texture.address_mode,
        srgb=texture.is_srgb and pixels.dtype == np.uint8,
    )


def _appearance(task, rng, stack, robot_skin):
    robot, objects = _scene_entities(task)
    targets = robot if robot_skin else objects
    tint = rng.permutation(rng.uniform([0.08, 0.35, 0.80], [0.20, 0.55, 0.98])).astype(np.float32)
    roughness = float(rng.uniform(0.15, 0.45))
    metallic = float(rng.uniform(0.3, 0.65))
    textures = []
    with _edit_materials(task, targets, stack) as materials:
        for material in materials:
            texture = material.base_color_texture
            if texture is None:
                color = np.array(material.base_color, dtype=np.float32)
                color[:3] = _tint_rgb(color[:3], tint, robot_skin)
                _change(stack, material, "base_color", color.tolist())
            else:
                tinted = next((result for source, result in textures if source == texture), None)
                if tinted is None:
                    tinted = _tinted_texture(texture, tint, robot_skin)
                    textures.append((texture, tinted))
                _change(stack, material, "base_color_texture", tinted)
            _change(stack, material, "roughness", roughness)
            _change(stack, material, "metallic", metallic)
    return {"tint": tint.tolist(), "roughness": roughness, "metallic": metallic,
            "target_entity_ids": sorted(entity.per_scene_id for entity in targets)}


def _camera(task, rng):
    cameras = task.cameras
    head = cameras.static_camera_list[cameras.static_camera_name.index("head_camera")]
    yaw = float(rng.choice([-1, 1]) * rng.uniform(18, 32))
    angle = np.deg2rad(yaw)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pivot = np.array([*task.table_xy_bias, 0.84 + task.table_z_bias])
    matrix = head.entity.get_pose().to_transformation_matrix().copy()
    matrix[:3, 3] = pivot + rotation @ (matrix[:3, 3] - pivot)
    matrix[:3, :3] = rotation @ matrix[:3, :3]
    pose = sapien.Pose(matrix)
    return {"yaw_degrees": yaw, "camera_to_world_sapien": matrix.tolist()}, lambda: head.entity.set_pose(pose)


def _layout(task, rng, poses, stack):
    robot, objects = _scene_entities(task)
    protected_entities = robot | objects
    protected = [b for b in task.scene.render_system.render_bodies
                 if b.entity in protected_entities and b.render_shapes]
    head = task.cameras.static_camera_list[task.cameras.static_camera_name.index("head_camera")]
    projection = head.get_intrinsic_matrix() @ head.get_extrinsic_matrix()[:3]
    bounds = []
    for frame in poses:
        task.scene.unpack_poses(frame.tobytes())
        bounds.extend(b.get_global_aabb_fast() for b in protected)
    bounds = np.asarray(bounds)
    root = Path(ASSETS_PATH) / "objects"
    pool = []
    task_objects = {entity.get_name() for entity in objects}
    for name in ("047_mouse", "048_stapler", "073_rubikscube", "086_woodenblock", "107_soap"):
        if name in task_objects:
            continue
        folder = root / name
        visuals = folder / "visual" if (folder / "visual").is_dir() else folder
        pool.extend(sorted([*visuals.glob("base*.glb"), *visuals.glob("textured*.obj")]))
    if not pool:
        raise FileNotFoundError(f"No RoboTwin distractor meshes found under {root}")

    body = sapien.render.RenderBodyComponent()
    table_pose = task.table.get_pose()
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
        if len(props) == 3:
            break
    if not props:
        raise NoLayoutSpace("No free visible tabletop location on this trajectory")
    # Add a render component to an existing static entity. The PhysX scene
    # and the ordered entity array consumed by unpack_poses stay intact.
    task.table.add_component(body)
    stack.callback(task.table.remove_component, body)
    return {"props": props}


@contextmanager
def render_condition(task, condition, visual_seed, poses):
    rng = np.random.default_rng(visual_seed)
    per_frame = None
    with ExitStack() as stack:
        if condition == "baseline":
            params = {}
        elif condition == "background":
            params = _background(task, rng, stack)
        elif condition == "lighting":
            params = _lighting(task, rng, stack)
        elif condition == "camera_static":
            params, per_frame = _camera(task, rng)
        elif condition in ("appearance", "robot"):
            params = _appearance(task, rng, stack, condition == "robot")
        elif condition == "layout":
            params = _layout(task, rng, poses, stack)
        else:
            raise ValueError(f"Unknown condition {condition}")
        yield params, per_frame
