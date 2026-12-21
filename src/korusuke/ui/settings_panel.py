"""Minimal black-and-cyan Audio Settings overlay for Pygame (Ctrl+, to toggle)."""

from __future__ import annotations

import threading
from typing import Callable

import pygame

from korusuke.config import ThemeSettings
from korusuke.controller import RobotController
from korusuke.ui.renderer import hex_to_rgb
from korusuke.voice.diagnostics import run_mic_diagnostic
from korusuke.voice.tts import create_tts_backend


class AudioSettingsPanel:
    """Lightweight interactive audio/voice settings panel with local YAML persistence."""

    ENGINES = ("auto", "windows_onecore", "windows_sapi", "piper", "null")

    def __init__(self, theme: ThemeSettings, controller: RobotController) -> None:
        self.bg = hex_to_rgb(theme.panel_bg, (10, 15, 20))
        self.border = hex_to_rgb(theme.cyan_soft, (0, 122, 140))
        self.cyan = hex_to_rgb(theme.cyan, (0, 229, 255))
        self.text_primary = hex_to_rgb(theme.text_primary, (230, 247, 250))
        self.text_muted = hex_to_rgb(theme.text_muted, (107, 139, 148))
        self.btn_bg = (8, 22, 28)

        self.font_title = pygame.font.SysFont("segoeui,dejavusans,arial,sans-serif", 16, bold=True)
        self.font = pygame.font.SysFont("segoeui,dejavusans,arial,sans-serif", 13)
        self.font_small = pygame.font.SysFont("consolas,dejavusansmono,monospace", 11)

        self.controller = controller
        self.visible = False
        self._buttons: list[tuple[pygame.Rect, Callable[[], None]]] = []
        self._status_msg = "Adjust audio settings — changes persist automatically."
        self._testing_mic = False

    def toggle(self) -> None:
        self.visible = not self.visible

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for rect, cb in self._buttons:
                if rect.collidepoint(event.pos):
                    cb()
                    return True
            return True  # consume click on overlay
        return False

    def draw(self, surface: pygame.Surface, area: pygame.Rect) -> None:
        if not self.visible:
            return
        self._buttons.clear()

        panel_w = min(560, area.width - 40)
        panel_h = min(430, area.height - 40)
        panel = pygame.Rect(area.centerx - panel_w // 2, area.centery - panel_h // 2, panel_w, panel_h)

        # Subtle backdrop dim.
        dim = pygame.Surface(area.size, pygame.SRCALPHA)
        dim.fill((0, 0, 0, 175))
        surface.blit(dim, area.topleft)

        pygame.draw.rect(surface, self.bg, panel, border_radius=10)
        pygame.draw.rect(surface, self.border, panel, width=1, border_radius=10)

        title = self.font_title.render("AUDIO & VOICE SETTINGS", True, self.cyan)
        surface.blit(title, (panel.left + 18, panel.top + 14))
        self._draw_btn(surface, pygame.Rect(panel.right - 74, panel.top + 12, 58, 24), "CLOSE", self.toggle)

        vs = self.controller.config_manager.config.voice
        y = panel.top + 52
        row_h = 34
        lx = panel.left + 20
        vx = panel.left + 210
        rx = panel.right - 20

        # 1. Microphone selection
        devs = self.controller.voice_input.list_devices()
        cur_idx = vs.stt_device_index
        cur_mic = "System Default" if cur_idx is None else next((f"[{d.index}] {d.name[:22]}" for d in devs if d.index == cur_idx), f"#{cur_idx}")
        self._draw_row_label(surface, lx, y, "Microphone", cur_mic, vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", lambda: self._cycle_mic(devs))
        y += row_h

        # 2. Live mic level meter
        lbl = self.font.render("Live Mic Level", True, self.text_muted)
        surface.blit(lbl, (lx, y + 4))
        bar_rect = pygame.Rect(vx, y + 6, rx - vx - 92, 12)
        pygame.draw.rect(surface, (15, 30, 36), bar_rect, border_radius=6)
        lvl = min(1.0, self.controller.voice_input.audio_level * 3.5)
        if lvl > 0.01:
            fill = pygame.Rect(bar_rect.left, bar_rect.top, max(6, int(bar_rect.width * lvl)), bar_rect.height)
            pygame.draw.rect(surface, self.cyan, fill, border_radius=6)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "TEST MIC", self._run_mic_test)
        y += row_h

        # 3. TTS engine selection
        self._draw_row_label(surface, lx, y, "Voice Engine", self.controller.speech_output.name, vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", self._cycle_engine)
        y += row_h

        # 4. Voice selection
        voices = self.controller.speech_output.list_voices()
        cur_voice = (self.controller.speech_output.voice or "Default")[:24]
        self._draw_row_label(surface, lx, y, "Voice", cur_voice, vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", lambda: self._cycle_voice(voices))
        y += row_h

        # 5. Speech speed
        self._draw_row_label(surface, lx, y, "Speech Speed", f"{self.controller.speech_output.rate:+d}", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 36, 24), "-", lambda: self._adjust_rate(-1))
        self._draw_btn(surface, pygame.Rect(rx - 36, y, 36, 24), "+", lambda: self._adjust_rate(1))
        y += row_h

        # 6. Speech volume
        self._draw_row_label(surface, lx, y, "Speech Volume", f"{self.controller.speech_output.volume}%", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 36, 24), "-", lambda: self._adjust_vol(-10))
        self._draw_btn(surface, pygame.Rect(rx - 36, y, 36, 24), "+", lambda: self._adjust_vol(10))
        y += row_h

        # 7. Wake-word sensitivity
        sens = self.controller.wake_detector.sensitivity
        self._draw_row_label(surface, lx, y, "Wake Sensitivity", f"{sens:.2f}", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 36, 24), "-", lambda: self._adjust_wake_sens(-0.05))
        self._draw_btn(surface, pygame.Rect(rx - 36, y, 36, 24), "+", lambda: self._adjust_wake_sens(0.05))
        y += row_h

        # 8. Continuous conversation toggle
        cont = self.controller.voice_fsm.continuous_mode
        self._draw_row_label(surface, lx, y, "Continuous Chat", "ON" if cont else "OFF", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "TOGGLE", self._toggle_continuous)
        y += row_h + 6

        # Action row
        self._draw_btn(surface, pygame.Rect(lx, y, 130, 28), "TEST SPEAKER", self._test_speaker)
        mic_label = "UNMUTE MIC" if self.controller.voice_input.is_muted else "MUTE MIC"
        self._draw_btn(surface, pygame.Rect(lx + 144, y, 120, 28), mic_label, self._toggle_mic_mute)
        tts_label = "UNMUTE TTS" if self.controller.speech_output.is_muted else "MUTE TTS"
        self._draw_btn(surface, pygame.Rect(lx + 278, y, 120, 28), tts_label, self._toggle_tts_mute)
        y += 40

        status = self.font_small.render(self._status_msg[:78], True, self.cyan)
        surface.blit(status, (lx, y))

    def _draw_row_label(self, surface: pygame.Surface, lx: int, y: int, label: str, val: str, vx: int) -> None:
        surface.blit(self.font.render(label, True, self.text_muted), (lx, y + 4))
        surface.blit(self.font.render(val, True, self.text_primary), (vx, y + 4))

    def _draw_btn(self, surface: pygame.Surface, rect: pygame.Rect, text: str, cb: Callable[[], None]) -> None:
        pygame.draw.rect(surface, self.btn_bg, rect, border_radius=5)
        pygame.draw.rect(surface, self.border, rect, width=1, border_radius=5)
        surf = self.font_small.render(text, True, self.cyan)
        surface.blit(surf, (rect.centerx - surf.get_width() // 2, rect.centery - surf.get_height() // 2))
        self._buttons.append((rect, cb))

    def _cycle_mic(self, devs) -> None:
        vs = self.controller.config_manager.config.voice
        order: list[int | None] = [None] + [d.index for d in devs]
        try:
            pos = order.index(vs.stt_device_index)
        except ValueError:
            pos = 0
        nxt = order[(pos + 1) % len(order)]
        vs.stt_device_index = nxt
        self.controller.voice_input.select_device(nxt)
        self.controller.config_manager.save()
        self._status_msg = f"Microphone set to {'system default' if nxt is None else f'#{nxt}'} (saved)."

    def _cycle_engine(self) -> None:
        vs = self.controller.config_manager.config.voice
        try:
            pos = self.ENGINES.index(vs.tts_backend)
        except ValueError:
            pos = 0
        nxt = self.ENGINES[(pos + 1) % len(self.ENGINES)]
        vs.tts_backend = nxt
        self.controller.speech_output.stop()
        new_tts = create_tts_backend(vs)
        self.controller.speech_output = new_tts
        new_tts.set_callbacks(
            on_start=self.controller._on_speech_start,
            on_end=self.controller._on_speech_end,
        )
        self.controller.config_manager.save()
        self._status_msg = f"TTS engine -> {new_tts.name} (configured: {nxt})."

    def _cycle_voice(self, voices: list[str]) -> None:
        if not voices:
            self._status_msg = "No selectable voices on current engine."
            return
        vs = self.controller.config_manager.config.voice
        cur = self.controller.speech_output.voice
        try:
            pos = voices.index(cur) if cur else -1
        except ValueError:
            pos = -1
        nxt = voices[(pos + 1) % len(voices)]
        self.controller.speech_output.set_voice(nxt)
        vs.tts_voice = nxt
        self.controller.config_manager.save()
        self._status_msg = f"Voice -> {nxt} (saved)."

    def _adjust_rate(self, delta: int) -> None:
        vs = self.controller.config_manager.config.voice
        self.controller.speech_output.set_rate(self.controller.speech_output.rate + delta)
        vs.tts_rate = self.controller.speech_output.rate
        self.controller.config_manager.save()
        self._status_msg = f"Speech rate -> {vs.tts_rate:+d} (saved)."

    def _adjust_vol(self, delta: int) -> None:
        vs = self.controller.config_manager.config.voice
        self.controller.speech_output.set_volume(self.controller.speech_output.volume + delta)
        vs.tts_volume = self.controller.speech_output.volume
        self.controller.config_manager.save()
        self._status_msg = f"Speech volume -> {vs.tts_volume}% (saved)."

    def _adjust_wake_sens(self, delta: float) -> None:
        vs = self.controller.config_manager.config.voice
        s = max(0.0, min(1.0, round(self.controller.wake_detector.sensitivity + delta, 2)))
        self.controller.wake_detector.sensitivity = s
        vs.wake_sensitivity = s
        self.controller.config_manager.save()
        self._status_msg = f"Wake sensitivity -> {s:.2f} (saved)."

    def _toggle_continuous(self) -> None:
        vs = self.controller.config_manager.config.voice
        nxt = not self.controller.voice_fsm.continuous_mode
        self.controller.voice_fsm.continuous_mode = nxt
        vs.continuous_mode = nxt
        self.controller.config_manager.save()
        self._status_msg = f"Continuous conversation -> {'ON' if nxt else 'OFF'} (saved)."

    def _toggle_mic_mute(self) -> None:
        nxt = not self.controller.voice_input.is_muted
        self.controller.voice_input.set_muted(nxt)
        self._status_msg = "Microphone muted." if nxt else "Microphone unmuted."

    def _toggle_tts_mute(self) -> None:
        nxt = not self.controller.speech_output.is_muted
        self.controller.speech_output.set_muted(nxt)
        self.controller.config_manager.config.voice.tts_muted = nxt
        self.controller.config_manager.save()
        self._status_msg = "TTS muted." if nxt else "TTS unmuted."

    def _test_speaker(self) -> None:
        ok = self.controller.speech_output.speak("Hello! Korusuke speaker test is working smoothly.")
        self._status_msg = "Playing speaker test..." if ok else "TTS muted or unavailable."

    def _run_mic_test(self) -> None:
        if self._testing_mic:
            return
        self._testing_mic = True
        self._status_msg = "Recording 2.0s from mic — speak now..."
        dev = self.controller.config_manager.config.voice.stt_device_index

        def _worker() -> None:
            try:
                rep = run_mic_diagnostic(device_index=dev, duration_seconds=2.0, run_stt=True)
                if rep.transcript:
                    self._status_msg = f"Heard: '{rep.transcript}' (conf={rep.transcript_confidence:.2f}, rms={rep.ac_rms:.3f})"
                elif rep.error:
                    self._status_msg = rep.error[:78]
                else:
                    self._status_msg = f"Mic OK (ac_rms={rep.ac_rms:.4f}, peak={rep.ac_peak*100:.1f}%)"
            except Exception as exc:
                self._status_msg = f"Mic test failed: {exc}"
            finally:
                self._testing_mic = False

        threading.Thread(target=_worker, name="korusuke-mic-test", daemon=True).start()
