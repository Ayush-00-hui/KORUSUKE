"""Minimal black-and-cyan Pygame robot face renderer (pure 2D primitives, low CPU/RAM)."""

from __future__ import annotations

import math

import pygame

from korusuke.animation.engine import FaceState
from korusuke.config import ThemeSettings
from korusuke.models import Emotion


def hex_to_rgb(value: str, fallback: tuple[int, int, int] = (0, 229, 255)) -> tuple[int, int, int]:
    s = value.strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


class RobotFaceRenderer:
    """Draws expressive glowing cyan eyes on a minimal black canvas without heavy shaders."""

    def __init__(self, theme: ThemeSettings) -> None:
        self.bg = hex_to_rgb(theme.background, (4, 6, 8))
        self.cyan = hex_to_rgb(theme.cyan, (0, 229, 255))
        self.cyan_soft = hex_to_rgb(theme.cyan_soft, (0, 122, 140))
        self.text_muted = hex_to_rgb(theme.text_muted, (107, 139, 148))
        self._ambient_cache: tuple[tuple[int, int], pygame.Surface] | None = None
        self._z_font: pygame.font.Font | None = None

    def _get_z_font(self, size: int) -> pygame.font.Font:
        if self._z_font is None or self._z_font.get_height() != size:
            self._z_font = pygame.font.SysFont("consolas,dejavusansmono,monospace", size, bold=True)
        return self._z_font

    def _get_ambient_glow(self, size: tuple[int, int]) -> pygame.Surface:
        if self._ambient_cache is not None and self._ambient_cache[0] == size:
            return self._ambient_cache[1]
        w, h = size
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        cx, cy = w // 2, h // 2
        max_r = int(min(w, h) * 0.56)
        steps = 8
        for i in range(steps, 0, -1):
            frac = i / steps
            rx = int(max_r * 1.45 * frac)
            ry = int(max_r * 0.92 * frac)
            alpha = int(12 * (1.0 - frac * 0.78))
            rect = pygame.Rect(cx - rx, cy - ry, rx * 2, ry * 2)
            pygame.draw.ellipse(surf, (*self.cyan, alpha), rect)
        self._ambient_cache = (size, surf)
        return surf

    def draw(self, surface: pygame.Surface, rect: pygame.Rect, state: FaceState, privacy_mic_active: bool = False) -> None:
        """Render the robot face inside `rect`."""
        surface.fill(self.bg, rect)
        if rect.width < 60 or rect.height < 60:
            return

        prev_clip = surface.get_clip()
        surface.set_clip(rect)

        pose = state.pose
        cx = rect.centerx
        cy = rect.centery + int(state.breath * rect.height * 0.012)

        ambient = self._get_ambient_glow((rect.width, rect.height))
        surface.blit(ambient, rect.topleft)

        face_w = min(rect.width * 0.86, rect.height * 1.65)
        face_h = min(rect.height * 0.78, face_w * 0.62)

        # Listening pulse rings (react to live microphone RMS level).
        if state.emotion == Emotion.LISTENING:
            mic_boost = min(0.18, state.listening_level * 0.45)
            for idx in range(2):
                p = (state.pulse * 0.5 + idx * 0.5) % 1.0
                ring_rx = int(face_w * (0.40 + 0.14 * p + mic_boost))
                ring_ry = int(face_h * (0.48 + 0.18 * p + mic_boost * 0.8))
                ring_alpha = int((85 + int(mic_boost * 320)) * (1.0 - p))
                if ring_alpha > 4:
                    ring_surf = pygame.Surface((ring_rx * 2 + 4, ring_ry * 2 + 4), pygame.SRCALPHA)
                    pygame.draw.ellipse(
                        ring_surf,
                        (*self.cyan, min(200, ring_alpha)),
                        (2, 2, ring_rx * 2, ring_ry * 2),
                        width=2,
                    )
                    surface.blit(ring_surf, (cx - ring_rx - 2, cy - ring_ry - 2))

        eye_w = max(24, int(face_w * pose.width))
        base_eye_h = max(10, int(face_h * pose.height))
        blink_scale = max(0.08, 1.0 - state.blink_factor * 0.94)
        eye_h = max(6, int(base_eye_h * blink_scale))

        gap_px = int(face_w * pose.gap)
        gaze_ox = int(state.gaze_x * face_w * 0.045)
        gaze_oy = int(state.gaze_y * face_h * 0.045)
        offset_y_px = int(pose.offset_y * face_h)

        glow_intensity = max(0.2, min(1.1, pose.glow))
        if state.emotion == Emotion.LISTENING:
            glow_intensity = min(1.1, glow_intensity + 0.12 * state.pulse)

        eye_tint = self.cyan
        if state.emotion == Emotion.ERROR:
            eye_tint = (255, 92, 92)
        elif state.emotion == Emotion.CONCERNED:
            eye_tint = (255, 195, 77)

        for side in (-1, 1):
            ex = cx + side * gap_px + gaze_ox
            ey = cy + offset_y_px + gaze_oy
            # Subtle asymmetric curiosity/confusion expression on right eye.
            h_mod = eye_h
            tilt_mod = pose.tilt_deg * side
            if state.emotion == Emotion.CURIOUS and side == 1:
                h_mod = int(eye_h * 1.12)
            elif state.emotion == Emotion.CONFUSED and side == 1:
                tilt_mod = -pose.tilt_deg
            self._draw_eye(
                surface=surface,
                center=(ex, ey),
                width=eye_w,
                height=h_mod,
                corner_ratio=pose.corner_radius,
                top_lid=pose.top_lid,
                bottom_lid=pose.bottom_lid,
                tilt_deg=tilt_mod,
                curve_arch=pose.curve_arch,
                glow_intensity=glow_intensity,
                blink_factor=state.blink_factor,
                eye_color=eye_tint,
            )

        accent_y = cy + int(face_h * 0.36)
        if state.emotion == Emotion.SPEAKING:
            self._draw_speaking_bar(surface, cx, accent_y, int(face_w * 0.24), state.speaking_level)
        elif state.emotion == Emotion.THINKING:
            self._draw_thinking_dots(surface, cx, accent_y, int(face_w * 0.045), state.thinking_phase)
        elif state.emotion == Emotion.CONFUSED:
            font = self._get_z_font(18)
            q_surf = font.render("?", True, self.cyan)
            surface.blit(q_surf, (cx + gap_px + eye_w // 2 + 8, cy - int(face_h * 0.24)))
        elif state.emotion == Emotion.TASK_COMPLETE:
            self._draw_complete_arc(surface, cx, accent_y, int(face_w * 0.08))
        elif state.emotion == Emotion.SLEEPING:
            self._draw_sleep_zs(surface, cx + gap_px + int(eye_w * 0.65), cy - int(face_h * 0.18), state.sleep_phase)

        # Privacy microphone hardware/active indicator dot (top-right of face viewport)
        ind_x = rect.right - 16
        ind_y = rect.top + 14
        ind_col = self.cyan if privacy_mic_active else (40, 62, 70)
        pygame.draw.circle(surface, ind_col, (ind_x, ind_y), 4)

        surface.set_clip(prev_clip)

    def _draw_eye(
        self,
        surface: pygame.Surface,
        center: tuple[int, int],
        width: int,
        height: int,
        corner_ratio: float,
        top_lid: float,
        bottom_lid: float,
        tilt_deg: float,
        curve_arch: float,
        glow_intensity: float,
        blink_factor: float,
        eye_color: tuple[int, int, int] | None = None,
    ) -> None:
        base_col = eye_color or self.cyan
        pad = int(max(width, height) * 0.55) + 12
        surf_w = width + pad * 2
        surf_h = height + pad * 2
        eye_surf = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)

        ex = pad
        ey = pad
        radius = max(3, int(min(width, height) * max(0.08, min(0.5, corner_ratio))))

        glow_surf = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)
        for step in range(9, 0, -1):
            frac = step / 9.0
            grow = int(2 + frac * 22)
            alpha = max(1, int((1.0 - frac) ** 1.9 * 50 * glow_intensity))
            g_rect = pygame.Rect(ex - grow, ey - grow, width + grow * 2, height + grow * 2)
            pygame.draw.rect(glow_surf, (*base_col, alpha), g_rect, border_radius=radius + grow)

        core_color = (
            min(255, int(base_col[0] * (0.85 + 0.15 * glow_intensity))),
            min(255, int(base_col[1] * (0.85 + 0.15 * glow_intensity))),
            min(255, int(base_col[2] * (0.85 + 0.15 * glow_intensity))),
            255,
        )
        core_rect = pygame.Rect(ex, ey, width, height)
        pygame.draw.rect(eye_surf, core_color, core_rect, border_radius=radius)

        if height > 20 and blink_factor < 0.55:
            sheen_w = max(10, int(width * 0.34))
            sheen_h = max(4, int(height * 0.13))
            sheen_rect = pygame.Rect(
                ex + int(width * 0.18),
                ey + int(height * 0.16),
                sheen_w,
                sheen_h,
            )
            sheen_color = (
                min(255, int(core_color[0] * 0.45 + 255 * 0.55)),
                min(255, int(core_color[1] * 0.45 + 255 * 0.55)),
                min(255, int(core_color[2] * 0.45 + 255 * 0.55)),
                255,
            )
            pygame.draw.rect(eye_surf, sheen_color, sheen_rect, border_radius=sheen_h // 2)

        mask_clear = (0, 0, 0, 0)
        if bottom_lid > 0.04 and height > 10:
            cut_w = int(width * 1.32)
            cut_h = int(height * (0.85 + 0.55 * bottom_lid))
            arch_shift = int(height * (1.06 - bottom_lid * 0.65))
            cut_rect = pygame.Rect(
                ex + width // 2 - cut_w // 2,
                ey + arch_shift - int(curve_arch * height * 0.10),
                cut_w,
                cut_h,
            )
            pygame.draw.ellipse(eye_surf, mask_clear, cut_rect)
            pygame.draw.ellipse(glow_surf, mask_clear, cut_rect)

        if top_lid > 0.04 and height > 10:
            lid_drop = int(height * top_lid * 0.90)
            tilt_rad = math.radians(tilt_deg)
            dy = int(math.tan(tilt_rad) * (width * 0.5))
            poly = [
                (0, 0),
                (surf_w, 0),
                (surf_w, ey + lid_drop - dy),
                (0, ey + lid_drop + dy),
            ]
            pygame.draw.polygon(eye_surf, mask_clear, poly)
            pygame.draw.polygon(glow_surf, mask_clear, poly)

        dest = (center[0] - surf_w // 2, center[1] - surf_h // 2)
        surface.blit(glow_surf, dest)
        surface.blit(eye_surf, dest)

    def _draw_speaking_bar(self, surface: pygame.Surface, cx: int, cy: int, total_w: int, level: float) -> None:
        bars = 7
        bar_w = max(4, total_w // (bars * 2))
        spacing = max(6, total_w // bars)
        start_x = cx - ((bars - 1) * spacing) // 2
        for i in range(bars):
            dist = abs(i - (bars - 1) / 2.0) / ((bars - 1) / 2.0)
            envelope = 1.0 - dist * 0.65
            h = max(4, int((6 + 22 * level) * envelope))
            x = start_x + i * spacing - bar_w // 2
            y = cy - h // 2
            rect = pygame.Rect(x, y, bar_w, h)
            pygame.draw.rect(surface, self.cyan, rect, border_radius=bar_w // 2)

    def _draw_thinking_dots(self, surface: pygame.Surface, cx: int, cy: int, spacing: int, phase: float) -> None:
        spacing = max(14, spacing)
        for i in range(3):
            wave = 0.5 + 0.5 * math.sin(phase * 4.6 - i * 0.9)
            r = int(3 + 3.2 * wave)
            alpha = int(85 + 165 * wave)
            dot_surf = pygame.Surface((r * 2 + 2, r * 2 + 2), pygame.SRCALPHA)
            pygame.draw.circle(dot_surf, (*self.cyan, alpha), (r + 1, r + 1), r)
            x = cx + (i - 1) * spacing - r - 1
            y = cy - int(wave * 5) - r - 1
            surface.blit(dot_surf, (x, y))

    def _draw_complete_arc(self, surface: pygame.Surface, cx: int, cy: int, size: int) -> None:
        r = max(8, size)
        pts = [(cx - r // 2, cy), (cx - r // 8, cy + r // 3), (cx + r // 2, cy - r // 3)]
        pygame.draw.lines(surface, self.cyan, False, pts, 3)

    def _draw_sleep_zs(self, surface: pygame.Surface, base_x: int, base_y: int, phase: float) -> None:
        for i in range(3):
            cycle = (phase * 0.55 + i * 0.33) % 1.0
            x = base_x + int(cycle * 34 + math.sin(cycle * math.pi * 2) * 5)
            y = base_y - int(cycle * 48)
            size = 13 + i * 4
            alpha = int(220 * math.sin(cycle * math.pi))
            if alpha <= 10:
                continue
            font = self._get_z_font(size)
            glyph = font.render("Z" if i == 2 else "z", True, self.cyan)
            glyph.set_alpha(alpha)
            surface.blit(glyph, (x, y))
