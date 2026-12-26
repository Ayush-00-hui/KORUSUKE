"""Sleek Cyber-Studio 3D + Holographic Visor Pygame Renderer (with 2D fallback)."""

from __future__ import annotations

import math

import pygame

from korusuke.animation.engine import FaceState
from korusuke.config import ThemeSettings
from korusuke.models import Emotion
from korusuke.ui.mesh_3d import Robot3DRenderer


def hex_to_rgb(value: str, fallback: tuple[int, int, int] = (0, 229, 255)) -> tuple[int, int, int]:
    s = value.strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


class RobotFaceRenderer:
    """Draws the interactive 3D Blender companion robot + HUD visor telemetry (with 2D fallback)."""

    def __init__(self, theme: ThemeSettings) -> None:
        self.bg = hex_to_rgb(theme.background, (4, 6, 8))
        self.cyan = hex_to_rgb(theme.cyan, (0, 229, 255))
        self.cyan_soft = hex_to_rgb(theme.cyan_soft, (0, 122, 140))
        self.text_muted = hex_to_rgb(theme.text_muted, (107, 139, 148))
        self._ambient_cache: tuple[tuple[int, int], pygame.Surface] | None = None
        self._grid_cache: tuple[tuple[int, int], pygame.Surface] | None = None
        self._z_font: pygame.font.Font | None = None
        self._hud_font: pygame.font.Font | None = None
        self.renderer_3d = Robot3DRenderer(self.cyan)
        self.use_3d: bool = self.renderer_3d.is_available
        self._t_acc: float = 0.0

    def _get_z_font(self, size: int) -> pygame.font.Font:
        if self._z_font is None or self._z_font.get_height() != size:
            self._z_font = pygame.font.SysFont("consolas,dejavusansmono,monospace", size, bold=True)
        return self._z_font

    def _get_hud_font(self) -> pygame.font.Font:
        if self._hud_font is None:
            self._hud_font = pygame.font.SysFont("consolas,dejavusansmono,monospace", 11, bold=True)
        return self._hud_font

    def handle_event(self, event: pygame.event.Event, viewport_rect: pygame.Rect) -> bool:
        if not self.use_3d:
            return False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_r and (event.mod & pygame.KMOD_CTRL):
            self.renderer_3d.reset_camera()
            return True
        return self.renderer_3d.handle_event(event, viewport_rect)

    def _get_ambient_glow(self, size: tuple[int, int]) -> pygame.Surface:
        if self._ambient_cache is not None and self._ambient_cache[0] == size:
            return self._ambient_cache[1]
        w, h = size
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        cx, cy = w // 2, int(h * 0.46)
        max_r = int(min(w, h) * 0.62)
        steps = 12
        for i in range(steps, 0, -1):
            frac = i / steps
            rx = int(max_r * 1.4 * frac)
            ry = int(max_r * 1.0 * frac)
            alpha = int(14 * (1.0 - frac * 0.78))
            rect = pygame.Rect(cx - rx, cy - ry, rx * 2, ry * 2)
            pygame.draw.ellipse(surf, (*self.cyan, alpha), rect)
        # Subtle radial cyber-floor rings beneath floating pedestal
        floor_y = int(h * 0.84)
        for r_scale, a in ((0.46, 36), (0.34, 52), (0.22, 72)):
            frx = max(24, int(min(w, h) * r_scale))
            fry = max(8, int(frx * 0.22))
            pygame.draw.ellipse(
                surf,
                (*self.cyan_soft, a),
                pygame.Rect(w // 2 - frx, floor_y - fry, frx * 2, fry * 2),
                width=1,
            )
        self._ambient_cache = (size, surf)
        return surf

    def _draw_hud_chrome(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        state: FaceState,
        privacy_mic_active: bool,
    ) -> None:
        # Crisp corner targeting brackets
        b_len = 16
        pad = 12
        col = (*self.cyan_soft, 160)
        l, t, r, b = rect.left + pad, rect.top + pad, rect.right - pad, rect.bottom - pad
        hud = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        # Convert to local coords
        ll, tt, rr, bb = pad, pad, rect.width - pad, rect.height - pad
        for x0, y0, dx, dy in (
            (ll, tt, b_len, b_len),
            (rr, tt, -b_len, b_len),
            (ll, bb, b_len, -b_len),
            (rr, bb, -b_len, -b_len),
        ):
            pygame.draw.line(hud, col, (x0, y0), (x0 + dx, y0), 2)
            pygame.draw.line(hud, col, (x0, y0), (x0, y0 + dy), 2)

        # Radial 24-bar Audio Telemetry Halo around robot center
        audio_amp = max(state.listening_level, state.speaking_level)
        if audio_amp > 0.015 or state.emotion in {Emotion.LISTENING, Emotion.SPEAKING}:
            cx_l, cy_l = rect.width // 2, int(rect.height * 0.50)
            base_r = min(rect.width, rect.height) * 0.37
            bars = 28
            for i in range(bars):
                ang = (i / bars) * math.tau + self._t_acc * 0.55
                wave = 0.45 + 0.55 * math.sin(ang * 3.0 + self._t_acc * 8.0)
                bar_len = 4 + int((22 * audio_amp + 6) * wave)
                x1 = cx_l + int(math.cos(ang) * base_r)
                y1 = cy_l + int(math.sin(ang) * base_r * 0.85)
                x2 = cx_l + int(math.cos(ang) * (base_r + bar_len))
                y2 = cy_l + int(math.sin(ang) * (base_r + bar_len) * 0.85)
                pygame.draw.line(hud, (*self.cyan, 115), (x1, y1), (x2, y2), 2)
        surface.blit(hud, rect.topleft)

        # Top-left sleek emotion + 3D status pill
        font = self._get_hud_font()
        mode_tag = "3D" if self.use_3d else "2D"
        badge_txt = f"{mode_tag} · {state.emotion.value.upper()}"
        txt_surf = font.render(badge_txt, True, self.cyan)
        pill_rect = pygame.Rect(rect.left + 22, rect.top + 18, txt_surf.get_width() + 20, 22)
        pill_surf = pygame.Surface(pill_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(pill_surf, (8, 16, 24, 210), pill_surf.get_rect(), border_radius=11)
        pygame.draw.rect(pill_surf, (*self.cyan_soft, 180), pill_surf.get_rect(), width=1, border_radius=11)
        surface.blit(pill_surf, pill_rect.topleft)
        surface.blit(txt_surf, (pill_rect.left + 10, pill_rect.centery - txt_surf.get_height() // 2))

        # Top-right privacy microphone indicator pill
        mic_label = "MIC LIVE" if privacy_mic_active else "MIC SAFE"
        mic_col = self.cyan if privacy_mic_active else (105, 130, 140)
        mic_txt = font.render(mic_label, True, mic_col)
        m_rect = pygame.Rect(rect.right - mic_txt.get_width() - 52, rect.top + 18, mic_txt.get_width() + 30, 22)
        m_surf = pygame.Surface(m_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(m_surf, (8, 16, 24, 210), m_surf.get_rect(), border_radius=11)
        pygame.draw.rect(m_surf, (*mic_col, 170), m_surf.get_rect(), width=1, border_radius=11)
        pygame.draw.circle(m_surf, mic_col, (11, m_rect.height // 2), 4)
        surface.blit(m_surf, m_rect.topleft)
        surface.blit(mic_txt, (m_rect.left + 20, m_rect.centery - mic_txt.get_height() // 2))

        # Subtle bottom orbit hint
        if self.use_3d and rect.height >= 260:
            hint_s = font.render("DRAG TO ORBIT 3D · SCROLL ZOOM · CTRL+R RESET · F10 VOICE", True, (68, 94, 106))
            surface.blit(hint_s, (rect.centerx - hint_s.get_width() // 2, rect.bottom - 22))

    def _draw_visor_eyes_3d(
        self,
        surface: pygame.Surface,
        *,
        center: tuple[int, int],
        visor_scale: float,
        head_roll_deg: float,
        head_yaw_deg: float,
        state: FaceState,
        tint: tuple[int, int, int],
    ) -> None:
        """Render glowing OLED eyes seated cleanly inside the 3D curved visor plane."""
        pose = state.pose
        scale_w = max(48.0, visor_scale * 1.42)
        scale_h = max(36.0, visor_scale * 0.92)
        yaw_squash = max(0.35, math.cos(math.radians(max(-65.0, min(65.0, head_yaw_deg)))))

        eye_w = max(12, int(scale_w * pose.width * 1.25 * yaw_squash))
        base_eye_h = max(6, int(scale_h * pose.height * 1.25))
        blink_scale = max(0.08, 1.0 - state.blink_factor * 0.94)
        eye_h = max(4, int(base_eye_h * blink_scale))
        gap_px = int(scale_w * pose.gap * 1.32 * yaw_squash)
        glow_intensity = max(0.25, min(1.15, pose.glow))

        roll_rad = math.radians(-head_roll_deg)
        cos_r, sin_r = math.cos(roll_rad), math.sin(roll_rad)

        for side in (-1, 1):
            dx = side * gap_px + int(state.gaze_x * scale_w * 0.05)
            dy = int(pose.offset_y * scale_h * 0.7) + int(state.gaze_y * scale_h * 0.05)
            ex = center[0] + int(dx * cos_r - dy * sin_r)
            ey = center[1] + int(dx * sin_r + dy * cos_r)
            h_mod = int(eye_h * 1.12) if (state.emotion == Emotion.CURIOUS and side == 1) else eye_h
            tilt_mod = (pose.tilt_deg * side) + head_roll_deg
            if state.emotion == Emotion.CONFUSED and side == 1:
                tilt_mod = -pose.tilt_deg + head_roll_deg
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
                eye_color=tint,
            )

        accent_y = center[1] + int(scale_h * 0.34)
        if state.emotion == Emotion.SPEAKING:
            self._draw_speaking_bar(surface, center[0], accent_y, max(28, int(scale_w * 0.28)), state.speaking_level)
        elif state.emotion == Emotion.THINKING:
            self._draw_thinking_dots(surface, center[0], accent_y, max(10, int(scale_w * 0.06)), state.thinking_phase)
        elif state.emotion == Emotion.CONFUSED:
            font = self._get_z_font(15)
            q_surf = font.render("?", True, tint)
            surface.blit(q_surf, (center[0] + gap_px + eye_w // 2 + 6, center[1] - int(scale_h * 0.28)))
        elif state.emotion == Emotion.TASK_COMPLETE:
            self._draw_complete_arc(surface, center[0], accent_y, max(10, int(scale_w * 0.10)))
        elif state.emotion == Emotion.SLEEPING:
            self._draw_sleep_zs(surface, center[0] + gap_px + eye_w // 2 + 8, center[1] - int(scale_h * 0.22), state.sleep_phase)

    def draw(self, surface: pygame.Surface, rect: pygame.Rect, state: FaceState, privacy_mic_active: bool = False) -> None:
        """Render the 3D Blender companion robot (or 2D fallback) inside `rect`."""
        self._t_acc += 1.0 / 30.0
        surface.fill(self.bg, rect)
        if rect.width < 60 or rect.height < 60:
            return

        prev_clip = surface.get_clip()
        surface.set_clip(rect)

        ambient = self._get_ambient_glow((rect.width, rect.height))
        surface.blit(ambient, rect.topleft)

        if self.use_3d and rect.width >= 150 and rect.height >= 150:
            self._draw_hud_chrome(surface, rect, state, privacy_mic_active)
            self.renderer_3d.render_robot(
                surface,
                rect,
                state,
                draw_visor_eyes_fn=self._draw_visor_eyes_3d,
            )
            surface.set_clip(prev_clip)
            return

        # Clean 2D fallback for narrow/compact windows or missing mesh asset
        pose = state.pose
        cx = rect.centerx
        cy = rect.centery + int(state.breath * rect.height * 0.012)
        face_w = min(rect.width * 0.86, rect.height * 1.65)
        face_h = min(rect.height * 0.78, face_w * 0.62)

        eye_w = max(24, int(face_w * pose.width))
        base_eye_h = max(10, int(face_h * pose.height))
        blink_scale = max(0.08, 1.0 - state.blink_factor * 0.94)
        eye_h = max(6, int(base_eye_h * blink_scale))

        gap_px = int(face_w * pose.gap)
        gaze_ox = int(state.gaze_x * face_w * 0.045)
        gaze_oy = int(state.gaze_y * face_h * 0.045)
        offset_y_px = int(pose.offset_y * face_h)
        glow_intensity = max(0.2, min(1.1, pose.glow))

        eye_tint = self.cyan
        if state.emotion == Emotion.ERROR:
            eye_tint = (255, 92, 92)
        elif state.emotion == Emotion.CONCERNED:
            eye_tint = (255, 195, 77)

        for side in (-1, 1):
            ex = cx + side * gap_px + gaze_ox
            ey = cy + offset_y_px + gaze_oy
            h_mod = int(eye_h * 1.12) if (state.emotion == Emotion.CURIOUS and side == 1) else eye_h
            tilt_mod = -pose.tilt_deg if (state.emotion == Emotion.CONFUSED and side == 1) else pose.tilt_deg * side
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

        ind_col = self.cyan if privacy_mic_active else (40, 62, 70)
        pygame.draw.circle(surface, ind_col, (rect.right - 16, rect.top + 14), 4)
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
        for step in range(8, 0, -1):
            frac = step / 8.0
            grow = int(2 + frac * 18)
            alpha = max(1, int((1.0 - frac) ** 1.9 * 48 * glow_intensity))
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

        if height > 16 and blink_factor < 0.55:
            sheen_w = max(8, int(width * 0.34))
            sheen_h = max(3, int(height * 0.13))
            sheen_rect = pygame.Rect(ex + int(width * 0.18), ey + int(height * 0.16), sheen_w, sheen_h)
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
            poly = [(0, 0), (surf_w, 0), (surf_w, ey + lid_drop - dy), (0, ey + lid_drop + dy)]
            pygame.draw.polygon(eye_surf, mask_clear, poly)
            pygame.draw.polygon(glow_surf, mask_clear, poly)

        dest = (center[0] - surf_w // 2, center[1] - surf_h // 2)
        surface.blit(glow_surf, dest)
        surface.blit(eye_surf, dest)

    def _draw_speaking_bar(self, surface: pygame.Surface, cx: int, cy: int, total_w: int, level: float) -> None:
        bars = 7
        bar_w = max(3, total_w // (bars * 2))
        spacing = max(5, total_w // bars)
        start_x = cx - ((bars - 1) * spacing) // 2
        for i in range(bars):
            dist = abs(i - (bars - 1) / 2.0) / ((bars - 1) / 2.0)
            envelope = 1.0 - dist * 0.65
            h = max(3, int((5 + 18 * level) * envelope))
            x = start_x + i * spacing - bar_w // 2
            y = cy - h // 2
            pygame.draw.rect(surface, self.cyan, pygame.Rect(x, y, bar_w, h), border_radius=max(1, bar_w // 2))

    def _draw_thinking_dots(self, surface: pygame.Surface, cx: int, cy: int, spacing: int, phase: float) -> None:
        spacing = max(12, spacing)
        for i in range(3):
            wave = 0.5 + 0.5 * math.sin(phase * 4.6 - i * 0.9)
            r = int(2 + 3.0 * wave)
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
            x = base_x + int(cycle * 28 + math.sin(cycle * math.pi * 2) * 4)
            y = base_y - int(cycle * 38)
            size = 12 + i * 3
            alpha = int(220 * math.sin(cycle * math.pi))
            if alpha <= 10:
                continue
            font = self._get_z_font(size)
            glyph = font.render("Z" if i == 2 else "z", True, self.cyan)
            glyph.set_alpha(alpha)
            surface.blit(glyph, (x, y))
