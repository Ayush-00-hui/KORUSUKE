"""Blender 5.3 procedural sculptor for the KORUSUKE 3D companion robot.

Run headless:
    "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python scripts/build_3d_robot.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_MODELS_DIR = REPO_ROOT / "assets" / "models"
OUT_UI_DIR = REPO_ROOT / "assets" / "ui"


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(
    name: str,
    base_color: tuple[float, float, float],
    *,
    metallic: float = 0.0,
    roughness: float = 0.4,
    emission_color: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    coat_weight: float = 0.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat_weight
        if emission_color is not None and emission_strength > 0.0:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = emission_strength
    mat["korusuke_rgb"] = [int(c * 255) for c in base_color]
    mat["korusuke_emissive"] = bool(emission_strength > 0.5)
    mat["korusuke_metallic"] = float(metallic)
    mat["korusuke_roughness"] = float(roughness)
    return mat


def add_beveled_capsule(
    name: str,
    *,
    location: tuple[float, float, float],
    scale: tuple[float, float, float],
    segments: int = 24,
    rings: int = 16,
    mat=None,
    part_tag: str = "body",
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, radius=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if mat is not None:
        obj.data.materials.append(mat)
    obj["part_tag"] = part_tag
    return obj


def add_cylinder(
    name: str,
    *,
    location: tuple[float, float, float],
    radius: float,
    depth: float,
    vertices: int = 28,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_width: float = 0.015,
    mat=None,
    part_tag: str = "body",
):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    if bevel_width > 0:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = bevel_width
        bev.segments = 2
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if mat is not None:
        obj.data.materials.append(mat)
    obj["part_tag"] = part_tag
    return obj


def add_torus_ring(
    name: str,
    *,
    location: tuple[float, float, float],
    major_radius: float,
    minor_radius: float,
    major_segments: int = 36,
    minor_segments: int = 10,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mat=None,
    part_tag: str = "body",
):
    bpy.ops.mesh.primitive_torus_add(
        major_segments=major_segments,
        minor_segments=minor_segments,
        major_radius=major_radius,
        minor_radius=minor_radius,
        location=location,
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = Euler(rotation, "XYZ")
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if mat is not None:
        obj.data.materials.append(mat)
    obj["part_tag"] = part_tag
    return obj


def build_robot() -> list[bpy.types.Object]:
    clear_scene()

    # Sleek PBR Materials
    mat_titanium = make_material("ObsidianTitanium", (0.09, 0.12, 0.16), metallic=0.88, roughness=0.26, coat_weight=0.3)
    mat_armor_accent = make_material("GunmetalTrim", (0.17, 0.22, 0.28), metallic=0.92, roughness=0.22)
    mat_visor = make_material("SmokedVisorGlass", (0.015, 0.025, 0.038), metallic=0.15, roughness=0.06, coat_weight=1.0)
    mat_cyan_glow = make_material(
        "CyanCoreGlow",
        (0.0, 0.90, 1.0),
        metallic=0.0,
        roughness=0.1,
        emission_color=(0.0, 0.90, 1.0),
        emission_strength=4.5,
    )
    mat_dark_joint = make_material("CarbonJoint", (0.04, 0.05, 0.07), metallic=0.35, roughness=0.55)

    objs: list[bpy.types.Object] = []

    # ------------------------------------------------------------------
    # HEAD ASSEMBLY (pivots around neck origin (0, 0, 0.25))
    # ------------------------------------------------------------------
    # Main sculpted cranium helmet (higher resolution for silky smooth studio shading)
    objs.append(
        add_beveled_capsule(
            "HeadShell",
            location=(0.0, 0.04, 0.62),
            scale=(0.66, 0.46, 0.45),
            segments=30,
            rings=16,
            mat=mat_titanium,
            part_tag="head",
        )
    )
    # Recessed dark smoked curved OLED glass visor protruding cleanly in front (zero intersection with HeadShell)
    objs.append(
        add_beveled_capsule(
            "OLEDVisor",
            location=(0.0, -0.25, 0.62),
            scale=(0.51, 0.26, 0.31),
            segments=28,
            rings=14,
            mat=mat_visor,
            part_tag="visor",
        )
    )
    # Sleek gunmetal bezel rim framing the visor
    objs.append(
        add_torus_ring(
            "VisorFrameRing",
            location=(0.0, -0.34, 0.62),
            major_radius=0.33,
            minor_radius=0.018,
            major_segments=28,
            minor_segments=8,
            rotation=(math.radians(90), 0.0, 0.0),
            scale=(1.42, 0.88, 1.0),
            mat=mat_armor_accent,
            part_tag="bezel",
        )
    )
    # Twin Studio-Only Glowing Eyes (shown in .blend/.glb/studio PNG; Pygame draws live dynamic OLED eyes!)
    for side in (-1, 1):
        objs.append(
            add_beveled_capsule(
                f"StudioEye_{side}",
                location=(side * 0.165, -0.495, 0.635),
                scale=(0.075, 0.032, 0.115),
                segments=14,
                rings=8,
                mat=mat_cyan_glow,
                part_tag="studio_eye",
            )
        )
    # Crown forehead seam glow arc
    objs.append(
        add_torus_ring(
            "CrownTrimGlow",
            location=(0.0, 0.02, 0.94),
            major_radius=0.35,
            minor_radius=0.015,
            major_segments=24,
            minor_segments=6,
            rotation=(math.radians(10), 0.0, 0.0),
            scale=(1.12, 0.86, 1.0),
            mat=mat_cyan_glow,
            part_tag="head",
        )
    )

    # Left & right acoustic ear pods + emissive halo telemetry rings + micro antennas
    for side in (-1, 1):
        objs.append(
            add_cylinder(
                f"EarPod_{side}",
                location=(side * 0.66, 0.04, 0.62),
                radius=0.145,
                depth=0.10,
                vertices=20,
                rotation=(0.0, math.radians(90), 0.0),
                bevel_width=0.018,
                mat=mat_armor_accent,
                part_tag="head",
            )
        )
        objs.append(
            add_torus_ring(
                f"EarGlowRing_{side}",
                location=(side * 0.71, 0.04, 0.62),
                major_radius=0.105,
                minor_radius=0.016,
                major_segments=22,
                minor_segments=6,
                rotation=(0.0, math.radians(90), 0.0),
                mat=mat_cyan_glow,
                part_tag="head",
            )
        )
        stalk_rot = (math.radians(24), side * math.radians(-16), 0.0)
        stalk_loc = Vector((side * 0.56, 0.16, 0.94))
        tip_offset = Euler(stalk_rot, "XYZ").to_matrix() @ Vector((0.0, 0.0, 0.17))
        tip_loc = stalk_loc + tip_offset
        objs.append(
            add_cylinder(
                f"AntennaStalk_{side}",
                location=tuple(stalk_loc),
                radius=0.022,
                depth=0.34,
                vertices=10,
                rotation=stalk_rot,
                bevel_width=0.004,
                mat=mat_armor_accent,
                part_tag="head",
            )
        )
        objs.append(
            add_beveled_capsule(
                f"AntennaTip_{side}",
                location=tuple(tip_loc),
                scale=(0.038, 0.038, 0.044),
                segments=10,
                rings=6,
                mat=mat_cyan_glow,
                part_tag="head",
            )
        )

    # Articulated Neck Core
    objs.append(
        add_cylinder(
            "NeckCollar",
            location=(0.0, 0.02, 0.18),
            radius=0.155,
            depth=0.18,
            vertices=18,
            bevel_width=0.015,
            mat=mat_dark_joint,
            part_tag="body",
        )
    )

    # ------------------------------------------------------------------
    # CHASSIS / TORSO ASSEMBLY
    # ------------------------------------------------------------------
    objs.append(
        add_beveled_capsule(
            "TorsoCore",
            location=(0.0, 0.02, -0.22),
            scale=(0.45, 0.36, 0.38),
            segments=26,
            rings=14,
            mat=mat_titanium,
            part_tag="body",
        )
    )
    objs.append(
        add_torus_ring(
            "ChestReactorRing",
            location=(0.0, -0.345, -0.17),
            major_radius=0.115,
            minor_radius=0.017,
            major_segments=22,
            minor_segments=6,
            rotation=(math.radians(82), 0.0, 0.0),
            mat=mat_cyan_glow,
            part_tag="body",
        )
    )
    objs.append(
        add_cylinder(
            "ChestReactorCore",
            location=(0.0, -0.355, -0.17),
            radius=0.064,
            depth=0.022,
            vertices=16,
            rotation=(math.radians(82), 0.0, 0.0),
            bevel_width=0.004,
            mat=mat_cyan_glow,
            part_tag="body",
        )
    )
    # Hovering Shoulder / Fin Caps
    for side in (-1, 1):
        objs.append(
            add_beveled_capsule(
                f"ShoulderCap_{side}",
                location=(side * 0.50, 0.0, -0.14),
                scale=(0.13, 0.16, 0.22),
                segments=16,
                rings=10,
                rotation=(0.0, side * math.radians(16), 0.0),
                mat=mat_armor_accent,
                part_tag="body",
            )
        )

    # Anti-gravity floating base halo ring
    objs.append(
        add_torus_ring(
            "HoverBaseRing",
            location=(0.0, 0.02, -0.72),
            major_radius=0.40,
            minor_radius=0.022,
            major_segments=28,
            minor_segments=6,
            mat=mat_cyan_glow,
            part_tag="body",
        )
    )
    return objs


def export_lod_mesh_json(objs: list[bpy.types.Object], out_path: Path) -> None:
    """Export lightweight world-space triangulated mesh separated by head/visor/body for 60 FPS Pygame."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    parts: dict[str, dict[str, list]] = {}

    for obj in objs:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.normal_update()

        mat = obj.data.materials[0] if obj.data.materials else None
        rgb = list(mat["korusuke_rgb"]) if (mat and "korusuke_rgb" in mat) else [180, 200, 210]
        emissive = bool(mat["korusuke_emissive"]) if (mat and "korusuke_emissive" in mat) else False
        metallic = float(mat["korusuke_metallic"]) if (mat and "korusuke_metallic" in mat) else 0.5
        part_tag = str(obj.get("part_tag", "body"))
        if part_tag == "studio_eye":
            continue

        # Pivot head around neck (0, 0, 0.25) cleanly so head tilt/nod feels natural!
        pivot = Vector((0.0, 0.0, 0.25)) if part_tag in {"head", "visor", "bezel"} else Vector((0.0, 0.0, 0.0))

        verts = []
        v_map = {}
        for idx, v in enumerate(bm.verts):
            wco = (obj.matrix_world @ v.co) - pivot
            # Convert Blender Z-up, -Y-forward into Renderer Y-up, +Z-forward!
            verts.append([round(wco.x, 4), round(wco.z, 4), round(-wco.y, 4)])
            v_map[v.index] = idx

        faces = []
        for f in bm.faces:
            if len(f.verts) == 3:
                faces.append([v_map[f.verts[0].index], v_map[f.verts[1].index], v_map[f.verts[2].index]])

        parts.setdefault(part_tag, {"chunks": []})
        parts[part_tag]["chunks"].append(
            {
                "name": obj.name,
                "pivot": [round(pivot.x, 4), round(pivot.z, 4), round(-pivot.y, 4)],
                "color": rgb,
                "emissive": emissive,
                "metallic": round(metallic, 2),
                "verts": verts,
                "faces": faces,
            }
        )

        bm.free()
        eval_obj.to_mesh_clear()

    total_tris = sum(len(ch["faces"]) for p in parts.values() for ch in p["chunks"])
    payload = {
        "version": 1,
        "generator": f"Blender {bpy.app.version_string}",
        "total_triangles": total_tris,
        "parts": parts,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported LOD JSON: {out_path} ({total_tris} triangles)")


def setup_studio_and_render(hero_png: Path) -> None:
    scene = bpy.context.scene
    # Camera hero three-quarter angle
    cam_data = bpy.data.cameras.new("HeroCam")
    cam_data.lens = 42
    cam_obj = bpy.data.objects.new("HeroCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((1.75, -3.55, 0.55))
    direction = Vector((0.0, 0.0, 0.24)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    # Dark moody studio world + cyan & cool white rim lights
    world = bpy.data.worlds.new("StudioWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.012, 0.018, 0.026, 1.0)
        bg.inputs[1].default_value = 0.7
    scene.world = world

    def _add_light(name: str, ltype: str, loc: tuple[float, float, float], energy: float, color: tuple[float, float, float], size: float = 1.5):
        ldata = bpy.data.lights.new(name=name, type=ltype)
        ldata.energy = energy
        ldata.color = color
        if hasattr(ldata, "size"):
            ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        scene.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        d = Vector((0.0, 0.0, 0.2)) - lobj.location
        lobj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

    _add_light("KeyLight", "AREA", (2.4, -2.2, 2.5), 140.0, (0.85, 0.94, 1.0), size=2.2)
    _add_light("CyanRimLeft", "AREA", (-2.2, 1.4, 1.1), 160.0, (0.0, 0.9, 1.0), size=1.4)
    _add_light("CyanRimBack", "AREA", (0.2, 2.4, 0.4), 120.0, (0.0, 0.75, 1.0), size=1.8)

    # Render fast studio hero PNG using Blender EEVEE
    for engine_candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
        try:
            scene.render.engine = engine_candidate
            break
        except Exception:
            continue
    scene.render.resolution_x = 960
    scene.render.resolution_y = 640
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(hero_png)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered studio hero PNG: {hero_png}")


def main() -> None:
    OUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_UI_DIR.mkdir(parents=True, exist_ok=True)

    objs = build_robot()

    # Apply modifiers cleanly before exporting
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        if o.type == "MESH":
            bpy.context.view_layer.objects.active = o
            for m in list(o.modifiers):
                try:
                    bpy.ops.object.modifier_apply(modifier=m.name)
                except Exception:
                    pass

    blend_path = OUT_MODELS_DIR / "korusuke_robot.blend"
    glb_path = OUT_MODELS_DIR / "korusuke_robot.glb"
    lod_path = OUT_MODELS_DIR / "korusuke_mesh_lod.json"
    hero_png = OUT_UI_DIR / "korusuke_studio_hero.png"

    export_lod_mesh_json(objs, lod_path)
    setup_studio_and_render(hero_png)

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved master blend: {blend_path}")

    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", use_selection=False)
    print(f"Exported GLB: {glb_path}")


if __name__ == "__main__":
    main()
