"""Real-time vectorized 3D Blender-mesh rasterizer with Blinn-Phong + Cyan rim lighting."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pygame
from pygame import gfxdraw

from korusuke.animation.engine import FaceState
from korusuke.models import Emotion


def _default_lod_path() -> Path:
    return Path(__file__).resolve().parents[3] / "assets" / "models" / "korusuke_mesh_lod.json"


def _rot_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build 3x3 rotation matrix (Y-yaw, X-pitch, Z-roll) matching Blender export axes."""
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)

    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return ry @ rx @ rz


@dataclass
class MeshChunkBuffers:
    """Vectorized NumPy triangle buffers for one robot mesh part."""

    part_tag: str
    pivot: np.ndarray  # shape (3,)
    tri_verts: np.ndarray  # shape (T, 3, 3)
    tri_normals: np.ndarray  # shape (T, 3)
    base_rgb: np.ndarray  # shape (T, 3) float32
    emissive: np.ndarray  # shape (T,) bool
    metallic: np.ndarray  # shape (T,) float32


class BlenderRobotMesh:
    """Loads exported Blender 5.3 LOD triangles for smooth hardware-lightweight rendering."""

    def __init__(self, lod_path: Path | None = None) -> None:
        path = lod_path or _default_lod_path()
        self.loaded = False
        self.total_triangles = 0
        self.parts: dict[str, MeshChunkBuffers] = {}
        if path.is_file():
            self._load_json(path)

    def _load_json(self, path: Path) -> None:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        raw_parts = data.get("parts") or {}

        for tag, pdata in raw_parts.items():
            verts_list: list[np.ndarray] = []
            cols_list: list[np.ndarray] = []
            emi_list: list[np.ndarray] = []
            met_list: list[np.ndarray] = []
            pivot = np.zeros(3, dtype=np.float32)

            for ch in pdata.get("chunks") or []:
                v_arr = np.asarray(ch["verts"], dtype=np.float32)
                f_arr = np.asarray(ch["faces"], dtype=np.int32)
                if f_arr.size == 0:
                    continue
                pivot = np.asarray(ch.get("pivot", [0.0, 0.0, 0.0]), dtype=np.float32)
                tris = v_arr[f_arr]  # (T, 3, 3)
                n_t = tris.shape[0]
                rgb = np.asarray(ch.get("color", [160, 180, 200]), dtype=np.float32)
                verts_list.append(tris)
                cols_list.append(np.tile(rgb, (n_t, 1)))
                emi_list.append(np.full(n_t, bool(ch.get("emissive", False)), dtype=bool))
                met_list.append(np.full(n_t, float(ch.get("metallic", 0.5)), dtype=np.float32))

            if not verts_list:
                continue
            all_tris = np.concatenate(verts_list, axis=0)
            e1 = all_tris[:, 1, :] - all_tris[:, 0, :]
            e2 = all_tris[:, 2, :] - all_tris[:, 0, :]
            cross = np.cross(e1, e2)
            norms = np.linalg.norm(cross, axis=1, keepdims=True) + 1e-8
            tri_normals = (cross / norms).astype(np.float32)

            self.parts[tag] = MeshChunkBuffers(
                part_tag=tag,
                pivot=pivot,
                tri_verts=all_tris,
                tri_normals=tri_normals,
                base_rgb=np.concatenate(cols_list, axis=0),
                emissive=np.concatenate(emi_list, axis=0),
                metallic=np.concatenate(met_list, axis=0),
            )
            self.total_triangles += all_tris.shape[0]

        self.loaded = self.total_triangles > 0


class Robot3DRenderer:
    """Real-time interactive 3D companion robot renderer with dynamic visor projection."""

    def __init__(self, accent_rgb: tuple[int, int, int] = (0, 229, 255)) -> None:
        self.mesh = BlenderRobotMesh()
        self.accent_rgb = np.asarray(accent_rgb, dtype=np.float32)
        self.cam_yaw: float = -14.0  # slight heroic three-quarter default angle
        self.cam_pitch: float = 6.0
        self.cam_zoom: float = 1.0
        self._dragging: bool = False
        self._last_mouse: tuple[int, int] = (0, 0)
        self._hover_gx: float = 0.0
        self._hover_gy: float = 0.0

        # Pre-normalized studio directional lights (in camera/world frame)
        key = np.array([0.55, 0.72, -0.42], dtype=np.float32)
        self._key_dir = key / (np.linalg.norm(key) + 1e-8)
        rim = np.array([-0.82, 0.25, 0.52], dtype=np.float32)
        self._rim_dir = rim / (np.linalg.norm(rim) + 1e-8)
        fill = np.array([0.15, -0.45, -0.88], dtype=np.float32)
        self._fill_dir = fill / (np.linalg.norm(fill) + 1e-8)

    @property
    def is_available(self) -> bool:
        return self.mesh.loaded

    def reset_camera(self) -> None:
        self.cam_yaw = -14.0
        self.cam_pitch = 6.0
        self.cam_zoom = 1.0

    def handle_event(self, event: pygame.event.Event, viewport_rect: pygame.Rect) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if viewport_rect.collidepoint(event.pos):
                self._dragging = True
                self._last_mouse = event.pos
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self._dragging:
                self._dragging = False
                return True
        elif event.type == pygame.MOUSEMOTION:
            if viewport_rect.collidepoint(event.pos):
                nx = (event.pos[0] - viewport_rect.centerx) / max(1.0, viewport_rect.width * 0.5)
                ny = (event.pos[1] - viewport_rect.centery) / max(1.0, viewport_rect.height * 0.5)
                self._hover_gx = max(-1.0, min(1.0, nx))
                self._hover_gy = max(-1.0, min(1.0, ny))
            if self._dragging:
                dx = event.pos[0] - self._last_mouse[0]
                dy = event.pos[1] - self._last_mouse[1]
                self._last_mouse = event.pos
                self.cam_yaw = ((self.cam_yaw + dx * 0.45 + 180.0) % 360.0) - 180.0
                self.cam_pitch = max(-35.0, min(38.0, self.cam_pitch + dy * 0.35))
                return True
        elif event.type == pygame.MOUSEWHEEL and viewport_rect.collidepoint(pygame.mouse.get_pos()):
            self.cam_zoom = max(0.75, min(1.45, self.cam_zoom + event.y * 0.06))
            return True
        return False

    def _emotion_rig(self, state: FaceState) -> tuple[float, float, float, float, np.ndarray]:
        """Compute (head_yaw, head_pitch, head_roll, emissive_boost, emotion_tint_rgb)."""
        emo = state.emotion
        yaw = self._hover_gx * 9.0 + state.gaze_x * 7.0
        pitch = -self._hover_gy * 6.0 - state.gaze_y * 5.0
        roll = 0.0
        boost = 0.85
        tint = self.accent_rgb.copy()

        if emo == Emotion.CURIOUS:
            roll += 11.5
            pitch += 4.0
            boost = 1.05
        elif emo == Emotion.CONFUSED:
            roll -= 12.0
            yaw -= 6.0
            boost = 0.78
        elif emo == Emotion.THINKING:
            yaw += 10.0
            pitch += 8.0
            boost = 0.82 + 0.25 * math.sin(state.thinking_phase * 4.0)
        elif emo == Emotion.SLEEPING:
            pitch -= 16.0
            boost = 0.35
        elif emo == Emotion.LISTENING:
            pitch += 3.5
            boost = 1.0 + min(0.65, state.listening_level * 1.4)
        elif emo == Emotion.SPEAKING:
            pitch += math.sin(state.pulse * 12.0) * (2.5 + 4.5 * state.speaking_level)
            boost = 1.0 + min(0.7, state.speaking_level * 1.3)
        elif emo in {Emotion.HAPPY, Emotion.EXCITED, Emotion.TASK_COMPLETE}:
            pitch += 4.0 + 3.0 * state.pulse
            boost = 1.15
        elif emo == Emotion.ERROR:
            tint = np.array([255.0, 92.0, 92.0], dtype=np.float32)
            boost = 1.1
        elif emo == Emotion.CONCERNED:
            tint = np.array([255.0, 195.0, 77.0], dtype=np.float32)
            pitch -= 4.0
            boost = 0.9

        return yaw, pitch, roll, boost, tint

    def render_robot(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        state: FaceState,
        draw_visor_eyes_fn,
    ) -> None:
        """Render illuminated 3D Blender robot + projected dynamic OLED eyes inside `rect`."""
        if not self.mesh.loaded or rect.width < 120 or rect.height < 120:
            return

        head_yaw, head_pitch, head_roll, glow_boost, tint = self._emotion_rig(state)
        bob_y = state.breath * 0.032

        cam_rot = _rot_matrix(self.cam_yaw, self.cam_pitch, 0.0)
        head_rot = cam_rot @ _rot_matrix(head_yaw, head_pitch, head_roll)

        cam_dist = 4.35
        scale_px = min(rect.width, rect.height) * 1.48 * self.cam_zoom
        cx = rect.centerx
        cy = rect.centery + int(rect.height * 0.04)

        all_pts2d: list[np.ndarray] = []
        all_z: list[np.ndarray] = []
        all_cols: list[np.ndarray] = []

        for tag, buf in self.mesh.parts.items():
            is_head = tag in {"head", "visor", "bezel"}
            rot = head_rot if is_head else cam_rot
            rot_t = rot.T

            # Rotate normals and vertices cleanly around part pivot
            n_rot = buf.tri_normals @ rot_t  # (T, 3)

            # Local -> rotated + pivot offset + anti-grav hover bob
            v_rot = buf.tri_verts @ rot_t + buf.pivot @ cam_rot.T
            v_rot[:, :, 1] += bob_y * (1.15 if is_head else 0.75)

            # Camera-space perspective: +Z is forward toward camera (cam sits at z = +cam_dist)
            depth = cam_dist - v_rot[:, :, 2]  # (T, 3)
            depth_safe = np.maximum(0.8, depth)

            # Fast screen-space winding/backface cull (or normal Z > -0.05)
            facing = n_rot[:, 2] > -0.06
            if not np.any(facing):
                continue

            v_f = v_rot[facing]
            n_f = n_rot[facing]
            d_f = depth_safe[facing]
            rgb_f = buf.base_rgb[facing]
            emi_f = buf.emissive[facing]
            met_f = buf.metallic[facing]

            # Project to 2D pixel space
            px = cx + (v_f[:, :, 0] / d_f) * scale_px
            py = cy - (v_f[:, :, 1] / d_f) * scale_px
            pts2d = np.stack([px, py], axis=-1).astype(np.int32)  # (F, 3, 2)
            z_mean = np.mean(v_f[:, :, 2], axis=1)

            # Satin Titanium Blinn-Phong + Cyan Studio Rim Lighting (softens facets cleanly)
            l_key = np.maximum(0.0, n_f @ (-self._key_dir)) ** 0.85
            l_fill = np.maximum(0.0, n_f @ (-self._fill_dir))
            l_rim = np.maximum(0.0, 1.0 - np.abs(n_f[:, 2])) ** 2.4 * np.maximum(0.30, n_f @ (-self._rim_dir) + 0.5)

            half_vec = np.array([0.32, 0.42, 0.85], dtype=np.float32)
            half_vec /= np.linalg.norm(half_vec)
            spec_power = np.where(tag == "visor", 24.0, 11.0)
            spec = (np.maximum(0.0, n_f @ half_vec) ** spec_power) * (0.28 + 0.40 * met_f)

            shaded = (
                rgb_f * (0.42 + 0.65 * l_key[:, None] + 0.22 * l_fill[:, None])
                + tint[None, :] * (0.58 * l_rim[:, None])
                + np.array([215.0, 240.0, 255.0], dtype=np.float32)[None, :] * (0.45 * spec[:, None])
            )
            if np.any(emi_f):
                emi_col = tint * min(1.35, glow_boost)
                shaded[emi_f] = np.clip(emi_col, 0.0, 255.0)

            shaded = np.clip(shaded, 0, 255).astype(np.uint8)
            all_pts2d.append(pts2d)
            all_z.append(z_mean)
            all_cols.append(shaded)

        if not all_pts2d:
            return

        pts_cat = np.concatenate(all_pts2d, axis=0)
        z_cat = np.concatenate(all_z, axis=0)
        cols_cat = np.concatenate(all_cols, axis=0)

        # Sort back-to-front (lowest world Z first -> highest Z toward camera last)
        order = np.argsort(z_cat, kind="mergesort")
        pts_sorted = pts_cat[order].tolist()
        cols_sorted = cols_cat[order].tolist()

        # Draw visor OLED eyes ONLY after visor draws or compute exact front-facing visor screen center
        visor_buf = self.mesh.parts.get("visor")
        eye_center_world = np.array([0.0, 0.37, 0.48], dtype=np.float32) @ head_rot.T + (
            visor_buf.pivot @ cam_rot.T if visor_buf is not None else np.array([0.0, 0.25, 0.0], dtype=np.float32) @ cam_rot.T
        )
        eye_center_world[1] += bob_y * 1.15
        visor_facing_camera = bool((np.array([0.0, 0.0, 1.0], dtype=np.float32) @ head_rot.T)[2] > 0.12)

        # Draw triangles back-to-front cleanly via filled + anti-aliased polygon seam blend
        for tri, col in zip(pts_sorted, cols_sorted):
            c_tuple = (col[0], col[1], col[2])
            gfxdraw.filled_polygon(surface, tri, c_tuple)
            gfxdraw.aapolygon(surface, tri, c_tuple)

        # Overlay living glowing OLED eyes mapped right onto the 3D curved smoked glass visor!
        if visor_facing_camera and draw_visor_eyes_fn is not None:
            v_depth = max(0.8, cam_dist - float(eye_center_world[2]))
            vx = int(cx + (float(eye_center_world[0]) / v_depth) * scale_px)
            vy = int(cy - (float(eye_center_world[1]) / v_depth) * scale_px)
            visor_scale = (scale_px / v_depth) * 0.62
            draw_visor_eyes_fn(
                surface,
                center=(vx, vy),
                visor_scale=visor_scale,
                head_roll_deg=head_roll,
                head_yaw_deg=head_yaw + self.cam_yaw,
                state=state,
                tint=tuple(int(x) for x in tint),
            )
