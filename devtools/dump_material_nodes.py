import argparse
import json
import sys
from pathlib import Path

import bpy


def serialize_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "name"):
        return value.name
    if hasattr(value, "to_list"):
        return value.to_list()
    try:
        return list(value)
    except TypeError:
        return str(value)


def serialize_tree(tree, active_trees=None):
    if active_trees is None:
        active_trees = set()
    pointer = tree.as_pointer()
    if pointer in active_trees:
        return {"name": tree.name, "recursive": True}

    active_trees.add(pointer)
    nodes = []
    for node in tree.nodes:
        item = {
            "name": node.name,
            "label": node.label,
            "type": node.bl_idname,
            "location": list(node.location),
            "mute": node.mute,
            "inputs": [],
        }
        for socket in node.inputs:
            input_data = {
                "name": socket.name,
                "identifier": socket.identifier,
                "enabled": socket.enabled,
            }
            if hasattr(socket, "default_value"):
                input_data["default"] = serialize_value(socket.default_value)
            item["inputs"].append(input_data)

        for attribute in (
            "operation",
            "blend_type",
            "data_type",
            "interpolation",
            "extension",
            "projection",
            "uv_map",
            "space",
            "distribution",
        ):
            if hasattr(node, attribute):
                item[attribute] = serialize_value(getattr(node, attribute))

        if getattr(node, "image", None):
            image = node.image
            item["image"] = {
                "name": image.name,
                "filepath": image.filepath,
                "colorspace": image.colorspace_settings.name,
            }
        if getattr(node, "node_tree", None):
            item["node_tree"] = serialize_tree(node.node_tree, active_trees)
        nodes.append(item)

    links = [
        {
            "from_node": link.from_node.name,
            "from_socket": link.from_socket.name,
            "to_node": link.to_node.name,
            "to_socket": link.to_socket.name,
        }
        for link in tree.links
    ]
    active_trees.remove(pointer)
    return {"name": tree.name, "nodes": nodes, "links": links}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Export matching Blender material node trees as JSON."
    )
    parser.add_argument(
        "--match",
        default="GP_Torso",
        help="case-insensitive substring to match material names",
    )
    parser.add_argument("--output", required=True, help="destination JSON filepath")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    match = args.match.casefold()
    materials = [
        material
        for material in bpy.data.materials
        if match in material.name.casefold()
    ]
    if not materials:
        raise RuntimeError(f"No materials matched {args.match!r}")

    material_names = {material.name for material in materials}
    object_slots = []
    for obj in bpy.data.objects:
        slots = [
            slot.name
            for slot in obj.material_slots
            if slot.material and slot.material.name in material_names
        ]
        if slots:
            object_slots.append({"object": obj.name, "slots": slots})

    result = {
        "blend": bpy.data.filepath,
        "objects": object_slots,
        "materials": [
            {
                "name": material.name,
                "diffuse_color": serialize_value(material.diffuse_color),
                "node_tree": serialize_tree(material.node_tree)
                if material.use_nodes
                else None,
            }
            for material in materials
        ],
    }

    output = Path(bpy.path.abspath(args.output))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Exported {len(materials)} material(s) to {output}")


if __name__ == "__main__":
    main()
