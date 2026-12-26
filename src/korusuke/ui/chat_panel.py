"""Sleek docked minimal chat panel and status bar for Pygame."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from korusuke.config import ThemeSettings
from korusuke.ui.renderer import hex_to_rgb


@dataclass
class ChatEntry:
    role: str  # "user" | "assistant" | "system"
    text: str
    emotion: str | None = None


def _wrap_text(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
    """Word-wrap text respecting explicit newlines."""
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        words = paragraph.split(" ")
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            if font.size(candidate)[0] <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                # Break extremely long single tokens safely.
                if font.size(word)[0] > max_width:
                    chunk = ""
                    for ch in word:
                        if font.size(chunk + ch)[0] <= max_width:
                            chunk += ch
                        else:
                            lines.append(chunk)
                            chunk = ch
                    current = chunk
                else:
                    current = word
        lines.append(current)
    return lines


class ChatPanel:
    """Minimal dark chat drawer with scrolling history, input box, and command history."""

    def __init__(self, theme: ThemeSettings, robot_name: str = "Korusuke") -> None:
        self.robot_name = robot_name
        self.panel_bg = hex_to_rgb(theme.panel_bg, (10, 15, 20))
        self.border = hex_to_rgb(theme.panel_border, (17, 48, 59))
        self.cyan = hex_to_rgb(theme.cyan, (0, 229, 255))
        self.cyan_soft = hex_to_rgb(theme.cyan_soft, (0, 122, 140))
        self.text_primary = hex_to_rgb(theme.text_primary, (230, 247, 250))
        self.text_muted = hex_to_rgb(theme.text_muted, (107, 139, 148))
        self.user_bubble = hex_to_rgb(theme.user_bubble, (13, 36, 44))
        self.robot_bubble = hex_to_rgb(theme.robot_bubble, (8, 20, 26))

        self.font = pygame.font.SysFont("segoeui,dejavusans,arial,sans-serif", 15)
        self.font_small = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)
        self.font_bold = pygame.font.SysFont("segoeui,dejavusans,arial,sans-serif", 13, bold=True)

        self.entries: list[ChatEntry] = []
        self.input_text: str = ""
        self.input_focused: bool = True
        self.scroll_offset: int = 0
        self._max_scroll: int = 0
        self._sent_history: list[str] = []
        self._history_index: int = 0
        self._cursor_timer: float = 0.0
        self._last_input_rect = pygame.Rect(0, 0, 1, 1)
        self._chip_rects: list[tuple[pygame.Rect, str]] = []
        self._chips: tuple[tuple[str, str], ...] = (
            ("F10 Voice", "__PTT__"),
            ("VRAM", "/vram"),
            ("Hardware", "/hw"),
            ("Settings", "__SETTINGS__"),
        )

    def add_entry(self, role: str, text: str, emotion: str | None = None) -> None:
        self.entries.append(ChatEntry(role=role, text=text, emotion=emotion))
        if len(self.entries) > 120:
            self.entries = self.entries[-120:]
        self.scroll_offset = 0  # stick to latest message on new entry

    def clear_view(self) -> None:
        self.entries.clear()
        self.scroll_offset = 0

    def handle_event(self, event: pygame.event.Event) -> str | None:
        """Process input/scroll events. Returns submitted text on Enter, else None."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for crect, cmd_val in self._chip_rects:
                if crect.collidepoint(event.pos):
                    return cmd_val
            self.input_focused = self._last_input_rect.collidepoint(event.pos)
            return None

        if event.type == pygame.MOUSEWHEEL:
            self.scroll_offset = max(0, min(self._max_scroll, self.scroll_offset + event.y * 36))
            return None

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_TAB:
                self.input_focused = True
                return None

            if not self.input_focused:
                return None

            if event.key == pygame.K_l and (event.mod & pygame.KMOD_CTRL):
                self.clear_view()
                return None

            if event.key == pygame.K_RETURN or event.key == pygame.K_KP_ENTER:
                submitted = self.input_text.strip()
                if submitted:
                    self._sent_history.append(submitted)
                    self._history_index = len(self._sent_history)
                    self.input_text = ""
                    return submitted
                return None

            if event.key == pygame.K_BACKSPACE:
                self.input_text = self.input_text[:-1]
                return None

            if event.key == pygame.K_UP:
                if self._sent_history and self._history_index > 0:
                    self._history_index -= 1
                    self.input_text = self._sent_history[self._history_index]
                return None

            if event.key == pygame.K_DOWN:
                if self._history_index < len(self._sent_history) - 1:
                    self._history_index += 1
                    self.input_text = self._sent_history[self._history_index]
                else:
                    self._history_index = len(self._sent_history)
                    self.input_text = ""
                return None

            if event.key == pygame.K_PAGEUP:
                self.scroll_offset = min(self._max_scroll, self.scroll_offset + 90)
                return None

            if event.key == pygame.K_PAGEDOWN:
                self.scroll_offset = max(0, self.scroll_offset - 90)
                return None

            if event.unicode and event.unicode.isprintable() and not (event.mod & pygame.KMOD_CTRL):
                if len(self.input_text) < 400:
                    self.input_text += event.unicode
        return None

    def draw_status_bar(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        status: dict[str, str],
        fps: float,
    ) -> None:
        surface.fill((6, 10, 16), rect)
        pygame.draw.line(surface, (14, 42, 54), rect.bottomleft, rect.bottomright, 1)

        # Glowing status dot + title
        pygame.draw.circle(surface, self.cyan, (rect.left + 16, rect.centery), 4)
        title = self.font_bold.render(f"{self.robot_name.upper()} · 3D COMPANION", True, self.text_primary)
        surface.blit(title, (rect.left + 26, rect.centery - title.get_height() // 2))

        pills = [
            f"FACE: {status.get('emotion', 'idle').upper()}",
            f"MODE: {status.get('personality', 'friendly').upper()}",
            f"AI: {status.get('provider', 'mock').upper()}",
            f"TTS: {status.get('tts', 'off').upper()}",
            f"MIC: {status.get('mic', 'off').upper()}",
            f"AGENT: {status.get('agent', 'off').upper()}",
        ]
        music_st = status.get("music", "off")
        if music_st in {"play", "pause"}:
            pills.append(f"MUSIC: {music_st.upper()}")
        study_st = status.get("study", "")
        if study_st:
            pills.append(f"STUDY: {study_st}")
        pending_cnt = int(status.get("pending", "0") or 0)
        if pending_cnt > 0:
            pills.append(f"PENDING: {pending_cnt}")
        pills.append(f"{int(fps)} FPS")

        x = rect.right - 12
        for text in reversed(pills):
            active = any(tag in text for tag in ("LIVE", "SPEAK", "PENDING:", "MUSIC: PLAY", "AGENT: ON", "STUDY:", "OLLAMA"))
            fg = self.cyan if active else self.text_muted
            rendered = self.font_small.render(text, True, fg)
            pw = rendered.get_width() + 14
            ph = 22
            x -= pw
            if x <= rect.left + 210:
                break
            p_rect = pygame.Rect(x, rect.centery - ph // 2, pw, ph)
            pygame.draw.rect(surface, (11, 22, 30) if active else (9, 15, 22), p_rect, border_radius=11)
            pygame.draw.rect(surface, self.cyan_soft if active else (20, 42, 52), p_rect, width=1, border_radius=11)
            surface.blit(rendered, (p_rect.left + 7, p_rect.centery - rendered.get_height() // 2))
            x -= 6

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        dt: float,
        busy: bool = False,
        listening: bool = False,
        streaming_text: str = "",
    ) -> None:
        self._cursor_timer += dt
        surface.fill((7, 12, 18), rect)
        pygame.draw.line(surface, (16, 48, 60), rect.topleft, rect.topright, 1)
        pygame.draw.line(surface, (16, 48, 60), rect.topleft, rect.bottomleft, 1)

        pad_x = 16
        chip_row_h = 26
        input_h = 44
        input_rect = pygame.Rect(
            rect.left + pad_x,
            rect.bottom - input_h - 12,
            rect.width - pad_x * 2,
            input_h,
        )
        self._last_input_rect = input_rect

        # Quick-action translucent chips directly above input capsule
        self._chip_rects.clear()
        cx = rect.left + pad_x
        cy = input_rect.top - chip_row_h - 6
        for label, cmd_val in self._chips:
            lbl_s = self.font_small.render(label, True, self.cyan)
            cw = lbl_s.get_width() + 18
            if cx + cw > rect.right - pad_x:
                break
            c_rect = pygame.Rect(cx, cy, cw, 22)
            pygame.draw.rect(surface, (11, 23, 32), c_rect, border_radius=11)
            pygame.draw.rect(surface, (22, 68, 84), c_rect, width=1, border_radius=11)
            surface.blit(lbl_s, (c_rect.left + 9, c_rect.centery - lbl_s.get_height() // 2))
            self._chip_rects.append((c_rect, cmd_val))
            cx += cw + 8

        # History viewport above chips + input box.
        hist_rect = pygame.Rect(
            rect.left + pad_x,
            rect.top + 10,
            rect.width - pad_x * 2,
            max(10, cy - rect.top - 16),
        )
        self._draw_messages(surface, hist_rect, busy, listening, streaming_text)

        # Glowing glass input capsule
        border_color = self.cyan if self.input_focused else (22, 54, 68)
        pygame.draw.rect(surface, (5, 9, 14), input_rect, border_radius=12)
        pygame.draw.rect(surface, border_color, input_rect, width=1, border_radius=12)
        if self.input_focused:
            pygame.draw.line(
                surface,
                self.cyan_soft,
                (input_rect.left + 12, input_rect.top + 1),
                (input_rect.right - 12, input_rect.top + 1),
                1,
            )

        placeholder = "Ask anything (EN / Hinglish), drag 3D robot, or /help ..."
        prompt_text = self.input_text if self.input_text else placeholder
        prompt_color = self.text_primary if self.input_text else self.text_muted

        clip_rect = input_rect.inflate(-22, -6)
        prev_clip = surface.get_clip()
        surface.set_clip(clip_rect)

        rendered = self.font.render(prompt_text, True, prompt_color)
        tx = clip_rect.left
        if self.input_text and rendered.get_width() > clip_rect.width - 8:
            tx = clip_rect.right - rendered.get_width() - 8
        ty = input_rect.centery - rendered.get_height() // 2
        surface.blit(rendered, (tx, ty))

        # Crisp blinking caret.
        if self.input_focused and int(self._cursor_timer * 2.0) % 2 == 0:
            caret_x = tx + rendered.get_width() + 2 if self.input_text else tx - 3
            pygame.draw.line(
                surface,
                self.cyan,
                (caret_x, input_rect.top + 11),
                (caret_x, input_rect.bottom - 11),
                2,
            )

        surface.set_clip(prev_clip)

    def _draw_messages(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        busy: bool,
        listening: bool = False,
        streaming_text: str = "",
    ) -> None:
        line_h = self.font.get_linesize()
        max_bubble_w = int(rect.width * 0.78)
        pad_x = 11
        pad_y = 7
        gap = 8

        blocks: list[tuple[str, list[str], int, int, str | None]] = []
        total_h = 0
        items = list(self.entries)
        if listening:
            items.append(ChatEntry(role="assistant", text="Listening... (press F10 to stop)", emotion="listening"))
        elif streaming_text:
            items.append(ChatEntry(role="assistant", text=streaming_text + " ...", emotion="thinking"))
        elif busy:
            items.append(ChatEntry(role="assistant", text="Thinking...", emotion="thinking"))

        for entry in items:
            lines = _wrap_text(entry.text, self.font, max_bubble_w - pad_x * 2)
            bw = max(90, max(self.font.size(line)[0] for line in lines) + pad_x * 2 + 8)
            bh = len(lines) * line_h + pad_y * 2 + 14
            blocks.append((entry.role, lines, bw, bh, entry.emotion))
            total_h += bh + gap

        self._max_scroll = max(0, total_h - rect.height)
        self.scroll_offset = min(self.scroll_offset, self._max_scroll)

        prev_clip = surface.get_clip()
        surface.set_clip(rect)

        y = rect.bottom - gap + self.scroll_offset
        for role, lines, bw, bh, emo in reversed(blocks):
            y -= bh
            if y + bh < rect.top - 10:
                y -= gap
                continue
            if y <= rect.bottom + 10:
                if role == "user":
                    bx = rect.right - bw
                    bg_color = (14, 34, 46)
                    border_color = self.cyan_soft
                    accent_col = self.cyan
                    tag_text = "YOU"
                    text_color = self.text_primary
                else:
                    bx = rect.left
                    bg_color = (10, 20, 28)
                    border_color = (20, 56, 70)
                    accent_col = self.cyan if emo != "error" else (255, 92, 92)
                    tag_text = f"{self.robot_name.upper()} · {(emo or 'ready').upper()}"
                    text_color = (214, 246, 252)

                b_rect = pygame.Rect(bx, y, bw, bh)
                pygame.draw.rect(surface, bg_color, b_rect, border_radius=10)
                pygame.draw.rect(surface, border_color, b_rect, width=1, border_radius=10)
                strip_x = b_rect.right - 4 if role == "user" else b_rect.left + 1
                pygame.draw.rect(surface, accent_col, pygame.Rect(strip_x, b_rect.top + 6, 3, bh - 12), border_radius=2)

                tag_s = self.font_small.render(tag_text, True, accent_col)
                surface.blit(tag_s, (bx + pad_x + 2, y + pad_y - 2))

                ly = y + pad_y + 14
                for line in lines:
                    surf = self.font.render(line, True, text_color)
                    surface.blit(surf, (bx + pad_x + 2, ly))
                    ly += line_h
            y -= gap

        surface.set_clip(prev_clip)
