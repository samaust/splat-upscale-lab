"""Render a Microsoft Rocketbox character as a multi-view test set with known cameras.

Produces, in OUT_DIR:
  train/  full-body views used to fit a splat
  test/   full-body views never used for fitting
  face/   face close-ups never used for fitting
  closeup/  other face close-ups, standing in for real photos; the first 1, 3 or 8 are meant to be used
  mixed/  only with --sets: like train, but half of the views are taken from nearer, of the upper body or the head
  transforms_{train,test,face,closeup}.json   cameras in the NeRF/Blender convention
All images are RGBA with a transparent background. Needs `pip install bpy numpy`.

Lighting is a fixed soft gradient computed from the surface direction. It has no noise and does not
change with the camera, so a difference between two renders comes from the splat, not the lighting.
"""
import argparse
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

BODY_FOV = math.radians(30)
FACE_FOV = math.radians(12)
SETS = ["train", "test", "face", "closeup"]
UPPER_BODY, HEAD = 0.9, 0.5  # how many metres are visible in the nearer views of `mixed`


def load_character(folder):
    folder = Path(folder)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    fbx = folder / "Export" / f"{folder.name}.fbx"
    bpy.ops.import_scene.fbx(filepath=str(fbx), use_anim=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    for mesh in meshes:
        for slot in mesh.material_slots:
            slot.material = make_material(folder / "Textures", slot.material.name.split(".")[0])
    corners = [m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box]
    low = np.min(corners, axis=0)
    high = np.max(corners, axis=0)
    bones = armature.data.bones
    nose = np.array(armature.matrix_world @ bones["Bip01 MNose"].head_local)
    head = np.array(armature.matrix_world @ bones["Bip01 Head"].head_local)
    return low, high, head, nose


def make_material(textures, name):
    """Unlit colour texture times a soft light from above, using the normal map for fine relief."""
    material = bpy.data.materials.new(name + "_soft")
    if hasattr(material, "use_nodes"):
        material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()

    def image(kind, data=False):
        path = textures / f"{name}_{kind}.tga"
        if not path.exists():
            return None
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(path), check_existing=True)
        if data:
            node.image.colorspace_settings.name = "Non-Color"
        return node

    color = image("color")
    if color is None:
        raise FileNotFoundError(f"No colour texture for material {name} in {textures}")

    normal_image = image("normal", data=True)
    if normal_image:
        normal = nodes.new("ShaderNodeNormalMap")
        links.new(normal_image.outputs["Color"], normal.inputs["Color"])
    else:
        normal = nodes.new("ShaderNodeNewGeometry")
    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = Vector((0.25, -0.45, 0.85)).normalized()
    links.new(normal.outputs["Normal"], dot.inputs[0])
    light = nodes.new("ShaderNodeMapRange")
    light.inputs["From Min"].default_value = -1
    light.inputs["To Min"].default_value = 0.55
    light.inputs["To Max"].default_value = 1.05
    links.new(dot.outputs["Value"], light.inputs["Value"])

    emission = nodes.new("ShaderNodeEmission")
    links.new(color.outputs["Color"], emission.inputs["Color"])
    links.new(light.outputs["Result"], emission.inputs["Strength"])
    output = nodes.new("ShaderNodeOutputMaterial")
    if name.endswith("_opacity"):  # hair cards and lashes: transparency is in the colour's alpha
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        links.new(color.outputs["Alpha"], mix.inputs["Fac"])
        links.new(transparent.outputs["BSDF"], mix.inputs[1])
        links.new(emission.outputs["Emission"], mix.inputs[2])
        links.new(mix.outputs["Shader"], output.inputs["Surface"])
    else:
        links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def use_gpu():
    """Turns on the first kind of GPU that works, and says whether there is one."""
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            preferences.compute_device_type = kind
            preferences.get_devices()
        except (TypeError, RuntimeError):
            continue
        found = [d for d in preferences.devices if d.type == kind]
        for device in preferences.devices:
            device.use = device in found
        if found:
            return True
    return False


def setup_render(samples, threads, gpu=False):
    scene = bpy.context.scene
    if threads:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = threads
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU" if gpu and use_gpu() else "CPU"
    print(f"Rendering on the {scene.cycles.device}")
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.transparent_max_bounces = 16
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, camera


def spiral(count, low, high, phase=0.0):
    """Directions spread evenly around the subject, between two heights (degrees)."""
    z = np.linspace(math.sin(math.radians(low)), math.sin(math.radians(high)), count)
    turn = np.arange(count) * math.pi * (3 - math.sqrt(5)) + phase
    ring = np.sqrt(1 - z**2)
    return np.stack([ring * np.cos(turn), ring * np.sin(turn), z], axis=1)


def face_directions():
    """In front of the face (he looks along -Y): left to right at three heights."""
    return np.array(
        [
            (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))
            for e in map(math.radians, (-10, 5, 20))
            for a in map(math.radians, (-60, -30, 0, 30, 60))
        ]
    )


def closeup_directions():
    """Like photos someone might take: front first, then both sides, then profiles and other heights.

    None of them is a `face` view. The nearest is 12 degrees away.
    """
    angles = [(10, -2), (-45, 5), (45, 12), (-85, 5), (85, 5), (-15, 32), (15, -22), (-40, 30)]
    return np.array(
        [
            (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))
            for a, e in ((math.radians(a), math.radians(e)) for a, e in angles)
        ]
    )


def mixed_views(count, center, body_distance, face_center):
    """Directions, targets and distances: half full body, a quarter upper body, a quarter head, all with one zoom."""
    near = count // 4
    chest = face_center - [0, 0, 0.24]
    parts = [
        (spiral(count - 2 * near, -35, 65), center, body_distance),
        (spiral(near, -20, 45, phase=0.5), chest, UPPER_BODY / 2 / math.tan(BODY_FOV / 2)),
        (spiral(near, -25, 45, phase=2.0), face_center, HEAD / 2 / math.tan(BODY_FOV / 2)),
    ]
    directions = np.concatenate([d for d, _, _ in parts])
    targets = np.concatenate([np.tile(t, (len(d), 1)) for d, t, _ in parts])
    distances = np.concatenate([np.full(len(d), far) for d, _, far in parts])
    return directions, targets, distances


def render_set(scene, camera, out, name, directions, target, distance, fov, size):
    """`target` and `distance` are the same for all directions, or one for each."""
    targets, distances = np.broadcast_to(target, (len(directions), 3)), np.broadcast_to(distance, len(directions))
    camera.data.angle = fov
    camera.data.clip_start = 0.01
    scene.render.resolution_x = scene.render.resolution_y = size
    frames = []
    for i, direction in enumerate(directions):
        camera.location = Vector(targets[i] + direction * distances[i])
        camera.rotation_euler = Vector(-direction).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        path = f"{name}/{i:03d}.png"
        scene.render.filepath = str(out / path)
        bpy.ops.render.render(write_still=True)
        frames.append({"file_path": path, "transform_matrix": [list(r) for r in camera.matrix_world]})
    info = {"camera_angle_x": fov, "w": size, "h": size, "frames": frames}
    (out / f"transforms_{name}.json").write_text(json.dumps(info, indent=1))


def picture_options(parser):
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--threads", type=int, default=0,
                        help="CPU threads; set it in a container that shows more cores than it grants")
    parser.add_argument("--gpu", action="store_true", help="render on an NVIDIA GPU if there is one; for large pictures")
    parser.add_argument("--train", type=int, default=120)
    parser.add_argument("--test", type=int, default=20)
    parser.add_argument("--mixed", type=int, default=120)
    parser.add_argument("--sets", nargs="+", default=SETS, choices=[*SETS, "mixed"])


def render_all(args, low, high, face_center):
    """All sets of someone who looks along -Y, from the corners of their box and the middle of the face."""
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene, camera = setup_render(args.samples, args.threads, args.gpu)

    center = (low + high) / 2
    radius = np.linalg.norm(high - low) / 2
    body_distance = radius / math.sin(BODY_FOV / 2) * 1.02
    views = {
        "train": (spiral(args.train, -35, 65), center, body_distance, BODY_FOV),
        "test": (spiral(args.test, -25, 55, phase=1.0), center, body_distance, BODY_FOV),
        "face": (face_directions(), face_center, 1.7, FACE_FOV),
        "closeup": (closeup_directions(), face_center, 1.7, FACE_FOV),
        "mixed": (*mixed_views(args.mixed, center, body_distance, face_center), BODY_FOV),
    }
    for name in args.sets:
        directions, target, distance, fov = views[name]
        render_set(scene, camera, out, name, directions, target, distance, fov, args.size)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character", help="Rocketbox folder, e.g. .../Avatars/Adults/Male_Adult_13")
    parser.add_argument("out_dir")
    picture_options(parser)
    args = parser.parse_args()
    low, high, head, nose = load_character(args.character)
    render_all(args, low, high, np.array([nose[0], (nose[1] + head[1]) / 2, nose[2]]))


if __name__ == "__main__":
    main()
