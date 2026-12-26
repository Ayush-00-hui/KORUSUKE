"""Blender 5.3 high-detail sculptor & rig hierarchy builder for KORUSUKE 3D companion.

Builds:
  - assets/models/korusuke_robot.glb  (smooth high-poly rigged GLB for WebGL2 Three.js PBR + Bloom)
  - assets/models/korusuke_mesh_lod.json (lightweight fallback LOD)
  - assets/models/korusuke_robot.blend
  - assets/ui/korusuke_studio_hero.png

Run headless:
    "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python scripts/build_3d_robot.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Vector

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
    roughness: float = 0.3,
    emission_color: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.08,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat_weight
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = coat_roughness
        if emission_color is not None and emission_strength > 0.0:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = emission_strength
    mat["korusuke_rgb"] = [int(c * 255) for c in base_color]
    mat["korusuke_emissive"] = bool(emission_strength > 0.5)
    mat["korusuke_metallic"] = float(metallic)
    return mat


def add_smooth_sphere(
    name: str,
    *,
    location: tuple[float, float, float],
    scale: tuple[float, float, float],
    segments: int = 48,
    rings: int = 28,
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


def add_beveled_cylinder(
    name: str,
    *,
    location: tuple[float, float, float],
    radius: float,
    depth: float,
    vertices: int = 40,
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
        bev.segments = 3
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if mat is not None:
        obj.data.materials.append(mat)
    obj["part_tag"] = part_tag
    return obj


def add_torus(
    name: str,
    *,
    location: tuple[float, float, float],
    major_radius: float,
    minor_radius: float,
    major_segments: int = 48,
    minor_segments: int = 16,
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


def create_curved_oled_screen(
    name: str,
    *,
    center: tuple[float, float, float],
    radius_x: float,
    radius_z: float,
    visor_center_y: float = -0.25,
    visor_rx: float = 0.53,
    visor_ry: float = 0.27,
    visor_rz: float = 0.32,
    proud_offset: float = 0.014,
    mat=None,
) -> bpy.types.Object:
    """Create an elliptical OLED surface hugging the exact visor ellipsoid + `proud_offset` mm."""
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    def _ellipsoid_y(px: float, pz: float) -> float:
        t = (px / visor_rx) ** 2 + ((pz - center[2]) / visor_rz) ** 2
        under = max(0.02, 1.0 - t)
        return visor_center_y - visor_ry * math.sqrt(under) - proud_offset

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    n_rings = 12
    n_segs = 48

    center_v = bm.verts.new((center[0], _ellipsoid_y(center[0], center[2]), center[2]))
    ring_verts = []
    for r_i in range(1, n_rings + 1):
        rf = r_i / n_rings
        row = []
        for s_i in range(n_segs):
            ang = (s_i / n_segs) * math.tau
            x = center[0] + math.cos(ang) * radius_x * rf
            z = center[2] + math.sin(ang) * radius_z * rf
            row.append(bm.verts.new((x, _ellipsoid_y(x, z), z)))
        ring_verts.append(row)

    for s_i in range(n_segs):
        s_next = (s_i + 1) % n_segs
        f = bm.faces.new((center_v, ring_verts[0][s_next], ring_verts[0][s_i]))
        f.smooth = True

    for r_i in range(n_rings - 1):
        for s_i in range(n_segs):
            s_next = (s_i + 1) % n_segs
            f = bm.faces.new((
                ring_verts[r_i][s_i],
                ring_verts[r_i][s_next],
                ring_verts[r_i + 1][s_next],
                ring_verts[r_i + 1][s_i],
            ))
            f.smooth = True

    bm.normal_update()
    for f in bm.faces:
        for loop in f.loops:
            vx, _, vz = loop.vert.co
            u = 0.5 + (vx - center[0]) / (2.0 * radius_x)
            v = 0.5 + (vz - center[2]) / (2.0 * radius_z)
            loop[uv_layer].uv = (u, v)

    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    obj["part_tag"] = "oled_screen"
    return obj


def build_rigged_robot() -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    clear_scene()

    # Ultra-sleek PBR materials calibrated for Three.js RoomEnvironment + UnrealBloomPass
    mat_obsidian = make_material("ObsidianTitanium", (0.055, 0.075, 0.105), metallic=0.86, roughness=0.22, coat_weight=0.55)
    mat_gunmetal = make_material("BrushedGunmetal", (0.14, 0.18, 0.24), metallic=0.92, roughness=0.18, coat_weight=0.3)
    mat_visor_glass = make_material("SmokedGlassVisor", (0.008, 0.014, 0.022), metallic=0.08, roughness=0.05, coat_weight=1.0)
    mat_oled_canvas = make_material("VisorOLEDCanvas", (0.0, 0.0, 0.0), metallic=0.0, roughness=0.25, emission_color=(0.0, 0.90, 1.0), emission_strength=1.0)
    mat_cyan_emissive = make_material(
        "CyanNeonCore",
        (0.0, 0.90, 1.0),
        metallic=0.0,
        roughness=0.12,
        emission_color=(0.0, 0.92, 1.0),
        emission_strength=3.2,
    )
    mat_dark_servo = make_material("CarbonServo", (0.025, 0.032, 0.045), metallic=0.45, roughness=0.45)

    # Hierarchical Empty Rig for Three.js articulation!
    root_empty = bpy.data.objects.new("KorusukeRoot", None)
    bpy.context.collection.objects.link(root_empty)

    body_pivot = bpy.data.objects.new("BodyGroup", None)
    body_pivot.parent = root_empty
    bpy.context.collection.objects.link(body_pivot)

    head_pivot = bpy.data.objects.new("HeadGroup", None)
    head_pivot.parent = root_empty
    head_pivot.location = Vector((0.0, 0.0, 0.25))  # neck joint origin!
    bpy.context.collection.objects.link(head_pivot)

    all_meshes: list[bpy.types.Object] = []

    def _attach(obj: bpy.types.Object, parent_empty: bpy.types.Object) -> bpy.types.Object:
        # Preserve world position when parenting to pivot empty
        w_pos = obj.location.copy()
        obj.parent = parent_empty
        obj.location = w_pos - parent_empty.location
        all_meshes.append(obj)
        return obj

    # ------------------------------------------------------------------
    # HEAD GROUP (smoothly subdivided at 48x28 for WebGL2 perfection)
    # ------------------------------------------------------------------
    _attach(
        add_smooth_sphere(
            "HeadShell",
            location=(0.0, 0.04, 0.64),
            scale=(0.68, 0.48, 0.46),
            segments=48,
            rings=28,
            mat=mat_obsidian,
            part_tag="head",
        ),
        head_pivot,
    )
    # Dark smoked curved glass visor shell
    _attach(
        add_smooth_sphere(
            "OLEDVisorShell",
            location=(0.0, -0.25, 0.64),
            scale=(0.53, 0.27, 0.32),
            segments=44,
            rings=24,
            mat=mat_visor_glass,
            part_tag="visor",
        ),
        head_pivot,
    )
    # Sleek elliptical curved OLED canvas sitting cleanly proud of smoked visor glass
    _attach(
        create_curved_oled_screen(
            "VisorOLEDScreen",
            center=(0.0, -0.528, 0.64),
            radius_x=0.41,
            radius_z=0.23,
            mat=mat_oled_canvas,
        ),
        head_pivot,
    )
    # Brushed gunmetal visor frame ring
    _attach(
        add_torus(
            "VisorFrameRing",
            location=(0.0, -0.35, 0.64),
            major_radius=0.345,
            minor_radius=0.017,
            major_segments=52,
            minor_segments=14,
            rotation=(math.radians(90), 0.0, 0.0),
            scale=(1.42, 0.88, 1.0),
            mat=mat_gunmetal,
            part_tag="bezel",
        ),
        head_pivot,
    )
    # Forehead sleek neon arc trim
    _attach(
        add_torus(
            "CrownTrimGlow",
            location=(0.0, 0.02, 0.96),
            major_radius=0.36,
            minor_radius=0.012,
            major_segments=44,
            minor_segments=12,
            rotation=(math.radians(10), 0.0, 0.0),
            scale=(1.12, 0.86, 1.0),
            mat=mat_cyan_emissive,
            part_tag="head",
        ),
        head_pivot,
    )

    for side in (-1, 1):
        _attach(
            add_beveled_cylinder(
                f"EarPod_{side}",
                location=(side * 0.68, 0.04, 0.64),
                radius=0.15,
                depth=0.11,
                vertices=36,
                rotation=(0.0, math.radians(90), 0.0),
                bevel_width=0.02,
                mat=mat_gunmetal,
                part_tag="head",
            ),
            head_pivot,
        )
        _attach(
            add_torus(
                f"EarGlowRing_{side}",
                location=(side * 0.736, 0.04, 0.64),
                major_radius=0.105,
                minor_radius=0.013,
                major_segments=36,
                minor_segments=12,
                rotation=(0.0, math.radians(90), 0.0),
                mat=mat_cyan_emissive,
                part_tag="head",
            ),
            head_pivot,
        )
        stalk_rot = (math.radians(24), side * math.radians(-16), 0.0)
        stalk_loc = Vector((side * 0.57, 0.16, 0.96))
        tip_offset = Euler(stalk_rot, "XYZ").to_matrix() @ Vector((0.0, 0.0, 0.18))
        tip_loc = stalk_loc + tip_offset
        _attach(
            add_beveled_cylinder(
                f"AntennaStalk_{side}",
                location=tuple(stalk_loc),
                radius=0.02,
                depth=0.36,
                vertices=16,
                rotation=stalk_rot,
                bevel_width=0.004,
                mat=mat_gunmetal,
                part_tag="head",
            ),
            head_pivot,
        )
        _attach(
            add_smooth_sphere(
                f"AntennaTip_{side}",
                location=tuple(tip_loc),
                scale=(0.038, 0.038, 0.042),
                segments=18,
                rings=12,
                mat=mat_cyan_emissive,
                part_tag="head",
            ),
            head_pivot,
        )

    # ------------------------------------------------------------------
    # BODY GROUP (Torso, Chest Reactor, Micro Arms, Hover Halo Ring)
    # ------------------------------------------------------------------
    _attach(
        add_beveled_cylinder(
            "NeckServo",
            location=(0.0, 0.02, 0.19),
            radius=0.155,
            depth=0.18,
            vertices=32,
            bevel_width=0.015,
            mat=mat_dark_servo,
            part_tag="body",
        ),
        body_pivot,
    )
    _attach(
        add_smooth_sphere(
            "TorsoCore",
            location=(0.0, 0.02, -0.22),
            scale=(0.46, 0.36, 0.39),
            segments=44,
            rings=26,
            mat=mat_obsidian,
            part_tag="body",
        ),
        body_pivot,
    )
    _attach(
        add_torus(
            "ChestReactorRing",
            location=(0.0, -0.345, -0.17),
            major_radius=0.115,
            minor_radius=0.015,
            major_segments=40,
            minor_segments=12,
            rotation=(math.radians(82), 0.0, 0.0),
            mat=mat_cyan_emissive,
            part_tag="body",
        ),
        body_pivot,
    )
    _attach(
        add_beveled_cylinder(
            "ChestReactorCore",
            location=(0.0, -0.355, -0.17),
            radius=0.062,
            depth=0.022,
            vertices=28,
            rotation=(math.radians(82), 0.0, 0.0),
            bevel_width=0.004,
            mat=mat_cyan_emissive,
            part_tag="body",
        ),
        body_pivot,
    )
    for side in (-1, 1):
        _attach(
            add_smooth_sphere(
                f"FloatingFin_{side}",
                location=(side * 0.52, -0.02, -0.15),
                scale=(0.115, 0.145, 0.23),
                segments=28,
                rings=18,
                rotation=(math.radians(8), side * math.radians(18), 0.0),
                mat=mat_gunmetal,
                part_tag="body",
            ),
            body_pivot,
        )
    _attach(
        add_torus(
            "HoverBaseRing",
            location=(0.0, 0.02, -0.73),
            major_radius=0.42,
            minor_radius=0.02,
            major_segments=56,
            minor_segments=14,
            mat=mat_cyan_emissive,
            part_tag="body",
        ),
        body_pivot,
    )
    return root_empty, all_meshes


def main() -> None:
    OUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_UI_DIR.mkdir(parents=True, exist_ok=True)

    _root, objs = build_rigged_robot()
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

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", use_selection=False)
    print(f"Saved rigged high-poly GLB -> {glb_path} ({glb_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
