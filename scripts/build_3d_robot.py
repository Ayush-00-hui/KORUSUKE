"""Blender 5.3 high-detail sculptor & rig hierarchy builder for KORUSUKE 3D companion.

Industrial-design ceramic & brushed-metal desktop companion inspired by the
Midnight Studio aesthetic:
  - Warm matte ceramic rounded squircle head (`CeramicShell`)
  - Recessed satin bezel + glossy obsidian OLED screen (`OLEDVisor` / `VisorOLEDScreen`)
  - Tactile champagne-brass ear hubs (`EarPod_-1`, `EarPod_1`) with spring pivots
  - Dark brushed-gunmetal servo chassis, side wheel hubs, and chamfered pedestal
  - Precision brass pedestal inlay ring (`PedestalInlayRing`)

Builds:
  - assets/models/korusuke_robot.glb
  - assets/models/korusuke_robot.blend

Run headless:
    "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python scripts/build_3d_robot.py
"""

from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_MODELS_DIR = REPO_ROOT / "assets" / "models"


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
    return mat


def _rounded_rect_points(width: float, height: float, radius: float, segs_per_corner: int = 10) -> list[tuple[float, float]]:
    """2D counter-clockwise rounded-rectangle perimeter points centered at (0, 0)."""
    hx = width * 0.5
    hz = height * 0.5
    r = min(radius, hx * 0.9, hz * 0.9)
    cx = hx - r
    cz = hz - r
    corners = [
        (cx, cz, 0.0, math.pi * 0.5),
        (-cx, cz, math.pi * 0.5, math.pi),
        (-cx, -cz, math.pi, math.pi * 1.5),
        (cx, -cz, math.pi * 1.5, math.tau),
    ]
    pts: list[tuple[float, float]] = []
    for ox, oz, a0, a1 in corners:
        for i in range(segs_per_corner):
            ang = a0 + (a1 - a0) * (i / segs_per_corner)
            pts.append((ox + math.cos(ang) * r, oz + math.sin(ang) * r))
    return pts


def create_ceramic_squircle_head(
    name: str,
    *,
    location: tuple[float, float, float],
    size: tuple[float, float, float],
    mat,
) -> bpy.types.Object:
    """Create an ultra-smooth pillowed ceramic squircle head shell."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    bev = obj.modifiers.new(name="CornerBevel", type="BEVEL")
    bev.width = min(size) * 0.24
    bev.segments = 5
    bev.limit_method = "NONE"

    sub = obj.modifiers.new(name="CeramicSmooth", type="SUBSURF")
    sub.levels = 2
    sub.render_levels = 2

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier="CornerBevel")
    bpy.ops.object.modifier_apply(modifier="CeramicSmooth")

    for poly in obj.data.polygons:
        poly.use_smooth = True

    obj.location = Vector(location)
    obj.data.materials.append(mat)
    obj["part_tag"] = "head"
    return obj


def create_rounded_visor_assembly(
    *,
    center: tuple[float, float, float],
    outer_w: float,
    outer_h: float,
    bezel_thickness: float,
    depth: float,
    corner_r: float,
    mat_bezel,
    mat_glass,
    mat_oled,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Create recessed rounded-rect bezel frame, glossy obsidian glass, and UV-mapped OLED canvas."""
    # 1. Outer Bezel Frame (ring extruded along Y)
    outer_pts = _rounded_rect_points(outer_w, outer_h, corner_r, segs_per_corner=10)
    inner_w = outer_w - bezel_thickness * 2.0
    inner_h = outer_h - bezel_thickness * 2.0
    inner_r = max(0.02, corner_r - bezel_thickness * 0.7)
    inner_pts = _rounded_rect_points(inner_w, inner_h, inner_r, segs_per_corner=10)

    n = len(outer_pts)
    bm_bez = bmesh.new()
    front_out = [bm_bez.verts.new((x, -depth * 0.5, z)) for x, z in outer_pts]
    front_in = [bm_bez.verts.new((x, -depth * 0.5 + 0.012, z)) for x, z in inner_pts]
    back_out = [bm_bez.verts.new((x, depth * 0.5, z)) for x, z in outer_pts]
    back_in = [bm_bez.verts.new((x, depth * 0.5, z)) for x, z in inner_pts]

    for i in range(n):
        j = (i + 1) % n
        # Front chamfer lip (facing -Y)
        f1 = bm_bez.faces.new((front_out[i], front_in[i], front_in[j], front_out[j]))
        f1.smooth = True
        # Outer perimeter wall
        f2 = bm_bez.faces.new((front_out[i], front_out[j], back_out[j], back_out[i]))
        f2.smooth = True
        # Inner perimeter lip
        f3 = bm_bez.faces.new((front_in[j], front_in[i], back_in[i], back_in[j]))
        f3.smooth = True

    bm_bez.normal_update()
    bmesh.ops.recalc_face_normals(bm_bez, faces=bm_bez.faces)
    mesh_bez = bpy.data.meshes.new("VisorBezel_Mesh")
    bm_bez.to_mesh(mesh_bez)
    bm_bez.free()
    obj_bezel = bpy.data.objects.new("VisorBezel", mesh_bez)
    bpy.context.collection.objects.link(obj_bezel)
    obj_bezel.location = Vector(center)
    obj_bezel.data.materials.append(mat_bezel)
    obj_bezel["part_tag"] = "bezel"

    # 2. Glossy Obsidian Visor Glass recessed cleanly behind the bezel lip
    glass_pts = _rounded_rect_points(inner_w + 0.008, inner_h + 0.008, inner_r, segs_per_corner=10)
    bm_glass = bmesh.new()
    v_center = bm_glass.verts.new((0.0, -depth * 0.5 + 0.014, 0.0))
    v_ring = [bm_glass.verts.new((x, -depth * 0.5 + 0.014, z)) for x, z in glass_pts]
    for i in range(len(v_ring)):
        j = (i + 1) % len(v_ring)
        f = bm_glass.faces.new((v_center, v_ring[j], v_ring[i]))
        f.smooth = True
    bm_glass.normal_update()
    mesh_glass = bpy.data.meshes.new("OLEDVisor_Mesh")
    bm_glass.to_mesh(mesh_glass)
    bm_glass.free()
    obj_glass = bpy.data.objects.new("OLEDVisor", mesh_glass)
    bpy.context.collection.objects.link(obj_glass)
    obj_glass.location = Vector(center)
    obj_glass.data.materials.append(mat_glass)
    obj_glass["part_tag"] = "visor"

    # 3. Crisp UV-mapped 2D OLED Canvas plane sitting 2mm proud of obsidian glass
    oled_w = inner_w * 0.94
    oled_h = inner_h * 0.93
    bm_oled = bmesh.new()
    uv_layer = bm_oled.loops.layers.uv.new("UVMap")
    y_plane = -depth * 0.5 + 0.011
    # CCW facing -Y (front camera in glTF +Z): bottom-left -> top-left -> top-right -> bottom-right
    bl = bm_oled.verts.new((-oled_w * 0.5, y_plane, -oled_h * 0.5))
    tl = bm_oled.verts.new((-oled_w * 0.5, y_plane, oled_h * 0.5))
    tr = bm_oled.verts.new((oled_w * 0.5, y_plane, oled_h * 0.5))
    br = bm_oled.verts.new((oled_w * 0.5, y_plane, -oled_h * 0.5))
    face = bm_oled.faces.new((bl, br, tr, tl))
    face.smooth = False
    # UVs for CanvasTexture with flipY = False: (0,0)=top-left, (1,1)=bottom-right
    uv_coords = {
        bl: (0.0, 1.0),
        br: (1.0, 1.0),
        tr: (1.0, 0.0),
        tl: (0.0, 0.0),
    }
    for loop in face.loops:
        loop[uv_layer].uv = uv_coords[loop.vert]
    bm_oled.normal_update()
    mesh_oled = bpy.data.meshes.new("VisorOLEDScreen_Mesh")
    bm_oled.to_mesh(mesh_oled)
    bm_oled.free()
    obj_oled = bpy.data.objects.new("VisorOLEDScreen", mesh_oled)
    bpy.context.collection.objects.link(obj_oled)
    obj_oled.location = Vector(center)
    obj_oled.data.materials.append(mat_oled)
    obj_oled["part_tag"] = "oled_screen"

    return obj_bezel, obj_glass, obj_oled


def add_beveled_cylinder(
    name: str,
    *,
    location: tuple[float, float, float],
    radius: float,
    depth: float,
    vertices: int = 48,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_width: float = 0.015,
    bevel_segments: int = 4,
    mat=None,
    part_tag: str = "body",
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    if bevel_width > 0:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = bevel_width
        bev.segments = bevel_segments
    bpy.context.view_layer.objects.active = obj
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.location = Vector(location)
    if mat is not None:
        obj.data.materials.append(mat)
    obj["part_tag"] = part_tag
    return obj


def add_tapered_frustum(
    name: str,
    *,
    location: tuple[float, float, float],
    radius1: float,
    radius2: float,
    depth: float,
    vertices: int = 56,
    bevel_width: float = 0.02,
    mat=None,
    part_tag: str = "body",
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cone_add(
        vertices=vertices,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
        location=(0.0, 0.0, 0.0),
    )
    obj = bpy.context.active_object
    obj.name = name
    if bevel_width > 0:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = bevel_width
        bev.segments = 4
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=bev.name)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.location = Vector(location)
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
    major_segments: int = 56,
    minor_segments: int = 16,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mat=None,
    part_tag: str = "body",
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_torus_add(
        major_segments=major_segments,
        minor_segments=minor_segments,
        major_radius=major_radius,
        minor_radius=minor_radius,
        location=(0.0, 0.0, 0.0),
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = Euler(rotation, "XYZ")
    obj.scale = Vector(scale)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.location = Vector(location)
    if mat is not None:
        obj.data.materials.append(mat)
    obj["part_tag"] = part_tag
    return obj


def create_ear_assembly(
    side: int,
    *,
    mount_loc: tuple[float, float, float],
    mat_collar,
    mat_brass,
) -> bpy.types.Object:
    """Create champagne-brass ear cup + dark inner collar with origin at temple mount."""
    # Inner dark collar cylinder offset slightly outward along X*side
    collar = add_beveled_cylinder(
        f"EarCollar_{side}",
        location=(side * 0.02, 0.0, 0.0),
        radius=0.165,
        depth=0.055,
        vertices=36,
        rotation=(0.0, math.radians(90), 0.0),
        bevel_width=0.012,
        mat=mat_collar,
        part_tag="ear",
    )
    # Outer champagne-brass ear hub extending outward
    brass_cap = add_beveled_cylinder(
        f"EarPod_{side}",
        location=(side * 0.068, 0.0, 0.0),
        radius=0.138,
        depth=0.085,
        vertices=40,
        rotation=(0.0, math.radians(90), 0.0),
        bevel_width=0.028,
        bevel_segments=5,
        mat=mat_brass,
        part_tag="ear",
    )

    # Join collar into brass_cap while keeping origin at (0, 0, 0) mount point!
    bpy.ops.object.select_all(action="DESELECT")
    brass_cap.select_set(True)
    collar.select_set(True)
    bpy.context.view_layer.objects.active = brass_cap
    bpy.ops.object.join()

    # Cursor at (0,0,0) -> set origin cleanly to pivot right against the ceramic head side!
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)
    bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    brass_cap.location = Vector(mount_loc)
    brass_cap.name = f"EarPod_{side}"
    return brass_cap


def build_rigged_robot() -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    clear_scene()

    # Midnight Studio material palette matching Ayush's portfolio companion aesthetic
    mat_ceramic = make_material(
        "CeramicShell",
        (0.84, 0.825, 0.785),  # linear-ish warm ivory ceramic (#ebe9e1 in sRGB)
        metallic=0.04,
        roughness=0.44,
        coat_weight=0.12,
        coat_roughness=0.22,
    )
    mat_brushed_base = make_material(
        "BrushedBase",
        (0.055, 0.060, 0.072),  # rich brushed gunmetal (#23262f-ish sRGB)
        metallic=0.80,
        roughness=0.35,
        coat_weight=0.20,
    )
    mat_brass_trim = make_material(
        "AmberTrim",
        (0.68, 0.46, 0.24),  # champagne brushed brass/amber (#c49a62)
        metallic=0.78,
        roughness=0.28,
        coat_weight=0.25,
    )
    mat_pedestal = make_material(
        "PedestalSteel",
        (0.032, 0.035, 0.042),
        metallic=0.52,
        roughness=0.48,
    )
    mat_bezel = make_material(
        "VisorBezelMat",
        (0.012, 0.014, 0.018),
        metallic=0.25,
        roughness=0.22,
    )
    mat_oled_glass = make_material(
        "OLEDVisor",
        (0.004, 0.005, 0.008),
        metallic=0.08,
        roughness=0.07,
        coat_weight=0.90,
        coat_roughness=0.04,
    )
    mat_oled_canvas = make_material(
        "VisorOLEDCanvas",
        (0.0, 0.0, 0.0),
        metallic=0.0,
        roughness=0.20,
        emission_color=(0.96, 0.76, 0.48),
        emission_strength=1.0,
    )

    root_empty = bpy.data.objects.new("KorusukeRoot", None)
    bpy.context.collection.objects.link(root_empty)

    body_pivot = bpy.data.objects.new("BodyGroup", None)
    body_pivot.parent = root_empty
    bpy.context.collection.objects.link(body_pivot)

    head_pivot = bpy.data.objects.new("HeadGroup", None)
    head_pivot.parent = root_empty
    head_pivot.location = Vector((0.0, 0.0, -0.22))  # neck gimbal pivot
    bpy.context.collection.objects.link(head_pivot)

    all_meshes: list[bpy.types.Object] = []

    def _attach(obj: bpy.types.Object, parent_empty: bpy.types.Object) -> bpy.types.Object:
        w_pos = obj.location.copy()
        obj.parent = parent_empty
        obj.location = w_pos - parent_empty.location
        all_meshes.append(obj)
        return obj

    # ------------------------------------------------------------------
    # PEDESTAL & SERVO BASE (BodyGroup)
    # ------------------------------------------------------------------
    _attach(
        add_tapered_frustum(
            "PedestalDisk",
            location=(0.0, 0.0, -0.72),
            radius1=1.04,
            radius2=0.96,
            depth=0.09,
            vertices=64,
            bevel_width=0.02,
            mat=mat_pedestal,
            part_tag="pedestal",
        ),
        body_pivot,
    )
    _attach(
        add_torus(
            "PedestalInlayRing",
            location=(0.0, 0.0, -0.674),
            major_radius=0.88,
            minor_radius=0.015,
            major_segments=72,
            minor_segments=12,
            scale=(1.0, 1.0, 0.35),
            mat=mat_brass_trim,
            part_tag="pedestal_trim",
        ),
        body_pivot,
    )
    _attach(
        add_tapered_frustum(
            "ServoChassis",
            location=(0.0, 0.0, -0.52),
            radius1=0.63,
            radius2=0.56,
            depth=0.29,
            vertices=56,
            bevel_width=0.035,
            mat=mat_brushed_base,
            part_tag="body",
        ),
        body_pivot,
    )
    _attach(
        add_torus(
            "WaistBrassCollar",
            location=(0.0, 0.0, -0.37),
            major_radius=0.45,
            minor_radius=0.024,
            major_segments=56,
            minor_segments=14,
            mat=mat_brass_trim,
            part_tag="body_trim",
        ),
        body_pivot,
    )
    _attach(
        add_beveled_cylinder(
            "NeckServo",
            location=(0.0, 0.0, -0.29),
            radius=0.26,
            depth=0.14,
            vertices=36,
            bevel_width=0.012,
            mat=mat_bezel,
            part_tag="neck",
        ),
        body_pivot,
    )
    # Two symmetrical matte gunmetal side wheel/servo stabilizer pods
    for side in (-1, 1):
        _attach(
            add_beveled_cylinder(
                f"ServoWheel_{side}",
                location=(side * 0.58, -0.02, -0.51),
                radius=0.165,
                depth=0.13,
                vertices=36,
                rotation=(0.0, math.radians(90), 0.0),
                bevel_width=0.025,
                mat=mat_brushed_base,
                part_tag="body",
            ),
            body_pivot,
        )

    # ------------------------------------------------------------------
    # ARTICULATED CERAMIC SQUIRCLE HEAD (HeadGroup)
    # ------------------------------------------------------------------
    head_z = 0.23
    _attach(
        create_ceramic_squircle_head(
            "CeramicHeadShell",
            location=(0.0, 0.02, head_z),
            size=(1.32, 0.94, 0.98),
            mat=mat_ceramic,
        ),
        head_pivot,
    )

    obj_bez, obj_glass, obj_oled = create_rounded_visor_assembly(
        center=(0.0, -0.445, head_z + 0.01),
        outer_w=1.02,
        outer_h=0.66,
        bezel_thickness=0.045,
        depth=0.08,
        corner_r=0.085,
        mat_bezel=mat_bezel,
        mat_glass=mat_oled_glass,
        mat_oled=mat_oled_canvas,
    )
    _attach(obj_bez, head_pivot)
    _attach(obj_glass, head_pivot)
    _attach(obj_oled, head_pivot)

    for side in (-1, 1):
        ear = create_ear_assembly(
            side,
            mount_loc=(side * 0.64, 0.02, head_z + 0.02),
            mat_collar=mat_bezel,
            mat_brass=mat_brass_trim,
        )
        _attach(ear, head_pivot)

    return root_empty, all_meshes


def main() -> None:
    OUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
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
    print(f"Built Ceramic Companion GLB -> {glb_path} ({glb_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
