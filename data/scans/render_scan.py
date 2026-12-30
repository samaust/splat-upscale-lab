"""Render a 3D scan of a real person as a multi-view test set with known cameras.

    python data/scans/render_scan.py SCAN_DIR OUT_DIR

SCAN_DIR is an unpacked "Scan" or "Scan-LOD" file of HSRD-100, see README.md. people.json says which way each person
looks and where the face is. The sets and cameras are the same as for the computer-generated people, see
data/rocketbox/render.py. No light is added: the texture already holds the light of the studio.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rocketbox"))
from render import picture_options, render_all  # noqa: E402

PEOPLE = json.loads((Path(__file__).parent / "people.json").read_text())


def load_scan(folder, turn):
    """The person standing on the floor in metres, turned by some degrees so that the face looks along -Y."""
    folder = Path(folder)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(next(folder.glob("*.obj"))), forward_axis="Y", up_axis="Z")
    person = next(o for o in bpy.data.objects if o.type == "MESH")
    person.matrix_world = Matrix.Rotation(math.radians(turn), 4, "Z") @ person.matrix_world
    bpy.context.view_layer.update()

    material = bpy.data.materials.new("texture")
    if hasattr(material, "use_nodes"):
        material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(next(folder.glob("*_diffuse.png"))))
    emission, output = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    links.new(texture.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    person.data.materials.clear()
    person.data.materials.append(material)
    corners = np.array([person.matrix_world @ Vector(v.co) for v in person.data.vertices])
    return corners.min(axis=0), corners.max(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan")
    parser.add_argument("out_dir")
    parser.add_argument("--name", help="who it is in people.json (default: from the name of the .obj file)")
    picture_options(parser)
    args = parser.parse_args()
    name = args.name or next(Path(args.scan).glob("*.obj")).stem.split("_")[0]
    if name not in PEOPLE:
        parser.error(f"{name} is not in people.json")
    low, high = load_scan(args.scan, PEOPLE[name]["turn"])
    render_all(args, low, high, np.array(PEOPLE[name]["face"]))


if __name__ == "__main__":
    main()
