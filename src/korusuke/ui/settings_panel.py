"""Minimal black-and-cyan Settings & Diagnostics overlay for Pygame (Ctrl+, to toggle)."""

from __future__ import annotations

import threading
import time
from typing import Callable

import pygame

from korusuke.agent.pc_policy import PermissionProfile
from korusuke.config import ThemeSettings
from korusuke.hardware import PerformanceMode, detect_hardware
from korusuke.ui.renderer import hex_to_rgb
from korusuke.voice.diagnostics import run_mic_diagnostic
from korusuke.voice.tts import create_tts_backend


class AudioSettingsPanel:
    """Minimal tabbed Settings & Diagnostics panel (AI & System | Voice & Mic | Memory & Privacy | PC Access)."""

    TABS = ("AI & SYSTEM", "VOICE & MIC", "MEMORY & PRIVACY", "PC ACCESS")
    PROVIDERS = ("ollama", "mock", "llamacpp", "remote", "dgx_spark", "cloud")
    PERF_MODES = (PerformanceMode.ECO, PerformanceMode.BALANCED, PerformanceMode.PERFORMANCE)
    PC_PROFILES = (PermissionProfile.BASIC, PermissionProfile.STANDARD, PermissionProfile.ADVANCED)
    TOGGLEABLE_TOOLS = ("uia_action", "file_manage", "window_control", "browser_action", "system_control", "power_control", "open_discovered_app")
    TTS_ENGINES = ("auto", "kokoro", "piper", "windows_onecore", "windows_sapi", "null")
    STT_ENGINES = ("auto", "faster_whisper", "windows_speech", "null")

    def __init__(self, theme: ThemeSettings, controller) -> None:
        self.bg = hex_to_rgb(theme.panel_bg, (10, 15, 20))
        self.border = hex_to_rgb(theme.cyan_soft, (0, 122, 140))
        self.cyan = hex_to_rgb(theme.cyan, (0, 229, 255))
        self.text_primary = hex_to_rgb(theme.text_primary, (230, 247, 250))
        self.text_muted = hex_to_rgb(theme.text_muted, (107, 139, 148))
        self.btn_bg = (8, 22, 28)
        self.btn_active_bg = (14, 46, 58)

        self.font_title = pygame.font.SysFont("segoeui,dejavusans,arial,sans-serif", 15, bold=True)
        self.font = pygame.font.SysFont("segoeui,dejavusans,arial,sans-serif", 13)
        self.font_small = pygame.font.SysFont("consolas,dejavusansmono,monospace", 11)

        self.controller = controller
        self.visible = False
        self._active_tab = 0
        self._buttons: list[tuple[pygame.Rect, Callable[[], None]]] = []
        self._status_msg = "Adjust settings — changes persist automatically."
        self._testing_mic = False
        self._hw_cache = None
        self._hw_cache_at = 0.0
        self._cached_models: list[str] = []
        self._models_fetched_at = 0.0
        self._pc_tool_idx = 0
        self._pc_app_idx = 0

    def toggle(self) -> None:
        self.visible = not self.visible
        if self.visible:
            self._hw_cache_at = 0.0

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for rect, cb in self._buttons:
                if rect.collidepoint(event.pos):
                    cb()
                    return True
            return True
        return False

    def _get_hw(self):
        now = time.monotonic()
        if self._hw_cache is None or (now - self._hw_cache_at) > 2.5:
            self._hw_cache = detect_hardware()
            self._hw_cache_at = now
        return self._hw_cache

    def draw(self, surface: pygame.Surface, area: pygame.Rect) -> None:
        if not self.visible:
            return
        self._buttons.clear()

        panel_w = min(650, area.width - 30)
        panel_h = min(490, area.height - 24)
        panel = pygame.Rect(area.centerx - panel_w // 2, area.centery - panel_h // 2, panel_w, panel_h)

        dim = pygame.Surface(area.size, pygame.SRCALPHA)
        dim.fill((0, 0, 0, 180))
        surface.blit(dim, area.topleft)

        pygame.draw.rect(surface, self.bg, panel, border_radius=10)
        pygame.draw.rect(surface, self.border, panel, width=1, border_radius=10)

        title = self.font_title.render("KORUSUKE SETTINGS & DIAGNOSTICS", True, self.cyan)
        surface.blit(title, (panel.left + 18, panel.top + 14))
        self._draw_btn(surface, pygame.Rect(panel.right - 74, panel.top + 12, 58, 24), "CLOSE", self.toggle)

        # Tabs
        tab_y = panel.top + 44
        tab_x = panel.left + 18
        for idx, label in enumerate(self.TABS):
            tw = 148 if idx == 2 else (112 if idx == 3 else 124)
            self._draw_btn(
                surface,
                pygame.Rect(tab_x, tab_y, tw, 26),
                label,
                lambda i=idx: self._set_tab(i),
                active=(self._active_tab == idx),
            )
            tab_x += tw + 8

        content_top = tab_y + 38
        if self._active_tab == 0:
            self._draw_ai_system_tab(surface, panel, content_top)
        elif self._active_tab == 1:
            self._draw_voice_mic_tab(surface, panel, content_top)
        elif self._active_tab == 2:
            self._draw_memory_privacy_tab(surface, panel, content_top)
        else:
            self._draw_pc_access_tab(surface, panel, content_top)

        status = self.font_small.render(self._status_msg[:88], True, self.cyan)
        surface.blit(status, (panel.left + 18, panel.bottom - 24))

    def _set_tab(self, idx: int) -> None:
        self._active_tab = idx

    def _draw_ai_system_tab(self, surface: pygame.Surface, panel: pygame.Rect, y: int) -> None:
        lx = panel.left + 20
        vx = panel.left + 190
        rx = panel.right - 20
        row_h = 33
        cfg = self.controller.config_manager.config
        hw = self._get_hw()

        # 1. AI Provider
        self._draw_row_label(surface, lx, y, "LLM Provider", self.controller.conversation.provider_name.upper(), vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", self._cycle_provider)
        y += row_h

        # 2. Active Model
        cur_model = getattr(self.controller.conversation.provider, "model", cfg.ai.ollama.model)
        self._draw_row_label(surface, lx, y, "Active Model", str(cur_model)[:34], vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", self._cycle_model)
        y += row_h

        # 3. Performance Mode
        self._draw_row_label(surface, lx, y, "Perf Mode", cfg.robot.performance_mode.value.upper(), vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", self._cycle_perf_mode)
        y += row_h

        # 4. GPU & VRAM
        gpu_str = (
            f"{hw.gpu.name[:24]} ({hw.gpu.vram_used_mb}/{hw.gpu.vram_total_mb} MiB)"
            if hw.gpu.available
            else "CPU only (no CUDA GPU)"
        )
        self._draw_row_label(surface, lx, y, "GPU / VRAM", gpu_str, vx)
        y += row_h

        # 5. RAM & Storage
        self._draw_row_label(
            surface,
            lx,
            y,
            "RAM / Storage",
            f"{hw.ram_free_gb:.1f}/{hw.ram_total_gb:.1f} GB RAM | {hw.disk_free_gb:.0f} GB free",
            vx,
        )
        y += row_h

        # 6. Profile & Context
        self._draw_row_label(
            surface,
            lx,
            y,
            "Profile / Ctx",
            f"{hw.detected_profile} (ctx={cfg.ai.ollama.num_ctx})",
            vx,
        )
        y += row_h

        # 7. Desktop Agent Status
        ag_status = self.controller.agent_client.status_label().upper()
        self._draw_row_label(surface, lx, y, "Desktop Agent", f"{ag_status} ({cfg.agent.host}:{cfg.agent.port})", vx)
        self._draw_btn(surface, pygame.Rect(rx - 160, y, 76, 24), "START/STOP", self._toggle_agent)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "E-STOP", self._estop)
        y += row_h + 10

        self._draw_btn(surface, pygame.Rect(lx, y, 136, 28), "HEALTH CHECK", self._health_check)
        self._draw_btn(surface, pygame.Rect(lx + 148, y, 160, 28), "FULLSCREEN FACE", self._toggle_fullscreen_hint)

    def _draw_voice_mic_tab(self, surface: pygame.Surface, panel: pygame.Rect, y: int) -> None:
        lx = panel.left + 20
        vx = panel.left + 190
        rx = panel.right - 20
        row_h = 31
        vs = self.controller.config_manager.config.voice
        vi = self.controller.voice_input

        devs = vi.list_devices()
        cur_idx = vs.stt_device_index
        cur_mic = "System Default" if cur_idx is None else next((f"[{d.index}] {d.name[:24]}" for d in devs if d.index == cur_idx), f"#{cur_idx}")
        self._draw_row_label(surface, lx, y, "Microphone", cur_mic, vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", lambda: self._cycle_mic(devs))
        y += row_h

        # Live input level + listening status
        st_lbl = "LIVE" if vi.is_listening else ("PROC" if vi.is_processing else ("MUTED" if vi.is_muted else "READY"))
        surface.blit(self.font.render(f"Mic [{st_lbl}]", True, self.text_muted), (lx, y + 4))
        bar_rect = pygame.Rect(vx, y + 6, rx - vx - 92, 12)
        pygame.draw.rect(surface, (15, 30, 36), bar_rect, border_radius=6)
        lvl = min(1.0, max(vi.audio_level, self.controller.live_mic_level) * 3.5)
        if lvl > 0.01:
            fill = pygame.Rect(bar_rect.left, bar_rect.top, max(6, int(bar_rect.width * lvl)), bar_rect.height)
            pygame.draw.rect(surface, self.cyan, fill, border_radius=6)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "DIAG MIC", self._run_mic_test)
        y += row_h

        # STT Recognizer + Latency
        stt_lat = getattr(vi, "last_latency_ms", 0.0)
        self._draw_row_label(surface, lx, y, "STT Backend", f"{vs.stt_recognizer} ({stt_lat:.0f} ms)", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", self._cycle_stt)
        y += row_h

        # Last recognized / error
        last_tx = getattr(vi, "last_transcript", "") or ""
        last_err = getattr(vi, "last_error", "") or ""
        diag_str = last_tx[:34] if last_tx else (f"Err: {last_err[:30]}" if last_err else "No speech captured yet")
        self._draw_row_label(surface, lx, y, "Last Speech", diag_str, vx)
        y += row_h

        # Voice Engine & Language preference
        lang_pref = getattr(vs, "tts_language", "auto")
        self._draw_row_label(surface, lx, y, "Voice Engine", f"{self.controller.speech_output.name} | lang={lang_pref}", vx)
        self._draw_btn(surface, pygame.Rect(rx - 160, y, 76, 24), "ENGINE", self._cycle_engine)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "LANG", self._cycle_language)
        y += row_h

        voices = self.controller.speech_output.list_voices()
        cur_voice = self.controller.speech_output.describe_voice()[:30]
        self._draw_row_label(surface, lx, y, "Voice", cur_voice, vx)
        self._draw_btn(surface, pygame.Rect(rx - 160, y, 76, 24), "CYCLE", lambda: self._cycle_voice(voices))
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "PREVIEW", self._preview_voice)
        y += row_h

        # Speed & Volume
        self._draw_row_label(surface, lx, y, "Speed / Vol", f"{self.controller.speech_output.rate:+d}  |  {self.controller.speech_output.volume}%", vx)
        self._draw_btn(surface, pygame.Rect(rx - 160, y, 36, 24), "S-", lambda: self._adjust_rate(-1))
        self._draw_btn(surface, pygame.Rect(rx - 120, y, 36, 24), "S+", lambda: self._adjust_rate(1))
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 36, 24), "V-", lambda: self._adjust_vol(-10))
        self._draw_btn(surface, pygame.Rect(rx - 36, y, 36, 24), "V+", lambda: self._adjust_vol(10))
        y += row_h

        # Wake word & Continuous mode
        sens = self.controller.wake_detector.sensitivity
        cont = self.controller.voice_fsm.continuous_mode
        ww_on = vs.wake_word_enabled
        self._draw_row_label(surface, lx, y, "Wake / Cont", f"Wake={'ON' if ww_on else 'OFF'} ({sens:.2f}) | Cont={'ON' if cont else 'OFF'}", vx)
        self._draw_btn(surface, pygame.Rect(rx - 160, y, 76, 24), "WAKE", self._toggle_wake)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CONT", self._toggle_continuous)
        y += row_h + 8

        self._draw_btn(surface, pygame.Rect(lx, y, 128, 26), "TEST SPEAKER", self._test_speaker)
        mic_label = "UNMUTE MIC" if vi.is_muted else "MUTE MIC"
        self._draw_btn(surface, pygame.Rect(lx + 140, y, 114, 26), mic_label, self._toggle_mic_mute)
        tts_label = "UNMUTE TTS" if self.controller.speech_output.is_muted else "MUTE TTS"
        self._draw_btn(surface, pygame.Rect(lx + 266, y, 114, 26), tts_label, self._toggle_tts_mute)

    def _draw_memory_privacy_tab(self, surface: pygame.Surface, panel: pygame.Rect, y: int) -> None:
        lx = panel.left + 20
        vx = panel.left + 210
        rx = panel.right - 20
        row_h = 34
        stats = self.controller.memory.extended_summary()
        ps = self.controller.privacy.settings
        main_proj = self.controller.memory.get_main_project()

        self._draw_row_label(
            surface,
            lx,
            y,
            "Memory Store",
            f"{stats['conversations']} msgs, {stats['saved_info']} facts, {stats['projects']} projects",
            vx,
        )
        y += row_h

        self._draw_row_label(
            surface,
            lx,
            y,
            "Productivity",
            f"{stats['active_reminders']} reminders, {stats['pending_tasks']} tasks, {stats['routines']} routines",
            vx,
        )
        y += row_h

        self._draw_row_label(
            surface,
            lx,
            y,
            "Main Project",
            main_proj["name"].upper() if main_proj else "Not set",
            vx,
        )
        y += row_h

        self._draw_row_label(surface, lx, y, "Log Conversations", "ON" if ps.log_conversations else "OFF", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "TOGGLE", self._toggle_log)
        y += row_h

        self._draw_row_label(surface, lx, y, "Sensitive Consent", "ON" if ps.require_consent_for_sensitive else "OFF", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "TOGGLE", self._toggle_consent)
        y += row_h

        self._draw_row_label(surface, lx, y, "Secret Redaction", "ON" if ps.secret_redaction else "OFF", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "TOGGLE", self._toggle_redaction)
        y += row_h + 10

        self._draw_btn(surface, pygame.Rect(lx, y, 160, 28), "CLEAR CHAT HISTORY", self._clear_chat)

    def _draw_pc_access_tab(self, surface: pygame.Surface, panel: pygame.Rect, y: int) -> None:
        lx = panel.left + 20
        vx = panel.left + 195
        rx = panel.right - 20
        row_h = 33
        ctrl = self.controller
        prof = ctrl.tool_registry.permission_profile
        apps = ctrl.app_catalog.list_apps()
        approved_apps = [a for a in apps if ctrl.app_catalog.is_approved(a)]
        dirs = ctrl.local_file_assistant.approved_roots
        pending_cnt = len(ctrl.tool_registry.list_pc_pending()) + len(ctrl.tasks.list_pending_confirmations())
        audit_cnt = len(ctrl.memory.list_action_audit(limit=50))

        self._draw_row_label(surface, lx, y, "Permission Profile", prof.value.upper(), vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "CYCLE", self._cycle_pc_profile)
        y += row_h

        self._draw_row_label(surface, lx, y, "Discovered Apps", f"{len(apps)} total ({len(approved_apps)} approved)", vx)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "RESCAN", self._rescan_apps)
        y += row_h

        cur_app = apps[self._pc_app_idx % len(apps)] if apps else None
        app_lbl = f"{cur_app.name[:22]} ({'OK' if ctrl.app_catalog.is_approved(cur_app) else 'LOCK'})" if cur_app else "None"
        self._draw_row_label(surface, lx, y, "App Approval", app_lbl, vx)
        self._draw_btn(surface, pygame.Rect(rx - 160, y, 76, 24), "NEXT", lambda: self._step_pc_app(len(apps)))
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "TOGGLE", lambda: self._toggle_pc_app(cur_app))
        y += row_h

        dir_str = ", ".join(d.name for d in dirs[:3]) + (f" (+{len(dirs)-3})" if len(dirs) > 3 else "")
        self._draw_row_label(surface, lx, y, "Allowed Dirs", dir_str or "None", vx)
        y += row_h

        tname = self.TOGGLEABLE_TOOLS[self._pc_tool_idx % len(self.TOGGLEABLE_TOOLS)]
        t_on = tname not in ctrl.tool_registry.disabled_tools
        self._draw_row_label(surface, lx, y, "Tool Switch", f"{tname} [{'ON' if t_on else 'OFF'}]", vx)
        self._draw_btn(surface, pygame.Rect(rx - 160, y, 76, 24), "NEXT", self._step_pc_tool)
        self._draw_btn(surface, pygame.Rect(rx - 78, y, 78, 24), "TOGGLE", lambda: self._toggle_pc_tool(tname))
        y += row_h

        self._draw_row_label(surface, lx, y, "Confirm / Audit", f"{pending_cnt} pending | {audit_cnt} history", vx)
        y += row_h + 10

        self._draw_btn(surface, pygame.Rect(lx, y, 160, 28), "EMERGENCY STOP", self._estop)

    def _cycle_pc_profile(self) -> None:
        cur = self.controller.tool_registry.permission_profile
        try:
            pos = self.PC_PROFILES.index(cur)
        except ValueError:
            pos = 1
        nxt = self.PC_PROFILES[(pos + 1) % len(self.PC_PROFILES)]
        self._status_msg = self.controller.set_permission_profile(nxt, persist=True)

    def _rescan_apps(self) -> None:
        apps = self.controller.app_catalog.list_apps(refresh=True)
        self._status_msg = f"Rescanned Windows applications: {len(apps)} found."

    def _step_pc_app(self, total: int) -> None:
        if total > 0:
            self._pc_app_idx = (self._pc_app_idx + 1) % total

    def _toggle_pc_app(self, app) -> None:
        if app is None:
            return
        if self.controller.app_catalog.is_approved(app):
            msg = self.controller.handle_input_sync(f"/pc revoke {app.app_id}").reply
        else:
            msg = self.controller.handle_input_sync(f"/pc approve {app.app_id}").reply
        self._status_msg = msg[:84]

    def _step_pc_tool(self) -> None:
        self._pc_tool_idx = (self._pc_tool_idx + 1) % len(self.TOGGLEABLE_TOOLS)

    def _toggle_pc_tool(self, tname: str) -> None:
        self._status_msg = self.controller.handle_input_sync(f"/pc toggle {tname}").reply[:84]

    def _draw_row_label(self, surface: pygame.Surface, lx: int, y: int, label: str, val: str, vx: int) -> None:
        surface.blit(self.font.render(label, True, self.text_muted), (lx, y + 4))
        surface.blit(self.font.render(val, True, self.text_primary), (vx, y + 4))

    def _draw_btn(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        text: str,
        cb: Callable[[], None],
        active: bool = False,
    ) -> None:
        pygame.draw.rect(surface, self.btn_active_bg if active else self.btn_bg, rect, border_radius=5)
        pygame.draw.rect(surface, self.cyan if active else self.border, rect, width=1, border_radius=5)
        surf = self.font_small.render(text, True, self.cyan)
        surface.blit(surf, (rect.centerx - surf.get_width() // 2, rect.centery - surf.get_height() // 2))
        self._buttons.append((rect, cb))

    def _cycle_provider(self) -> None:
        cur = self.controller.conversation.provider_name
        try:
            pos = self.PROVIDERS.index(cur)
        except ValueError:
            pos = 0
        nxt = self.PROVIDERS[(pos + 1) % len(self.PROVIDERS)]
        ok, msg = self.controller.switch_provider(nxt, persist=True)
        self._status_msg = f"Provider -> {nxt} (ready={ok}): {msg}"

    def _cycle_model(self) -> None:
        prov = self.controller.conversation.provider
        now = time.monotonic()
        if not self._cached_models or (now - self._models_fetched_at) > 5.0:
            self._cached_models = prov.list_models()
            self._models_fetched_at = now
        if not self._cached_models:
            self._status_msg = f"No switchable models listed by {prov.name}."
            return
        cur = getattr(prov, "model", "")
        try:
            pos = self._cached_models.index(cur)
        except ValueError:
            pos = -1
        nxt = self._cached_models[(pos + 1) % len(self._cached_models)]
        ok, msg = prov.switch_model(nxt)
        if prov.name == "ollama":
            self.controller.config_manager.config.ai.ollama.model = nxt
            self.controller.config_manager.save()
        self._status_msg = msg if ok else f"Model switch note: {msg}"

    def _cycle_perf_mode(self) -> None:
        cfg = self.controller.config_manager.config
        try:
            pos = self.PERF_MODES.index(cfg.robot.performance_mode)
        except ValueError:
            pos = 1
        nxt = self.PERF_MODES[(pos + 1) % len(self.PERF_MODES)]
        msg = self.controller.set_performance_mode(nxt, persist=True)
        self._status_msg = msg

    def _toggle_agent(self) -> None:
        if self.controller.agent_client.status_label() == "on":
            _, msg = self.controller.stop_local_agent()
        else:
            _, msg = self.controller.start_local_agent()
        self._status_msg = msg

    def _estop(self) -> None:
        self.controller.agent_client.emergency_stop()
        self.controller.music_player.stop()
        self.controller.speech_output.stop()
        self._status_msg = "Emergency stop triggered across agent, music, and speech."

    def _health_check(self) -> None:
        ok, msg = self.controller.conversation.provider.health_check()
        self._status_msg = f"Health ({'OK' if ok else 'WARN'}): {msg}"

    def _toggle_fullscreen_hint(self) -> None:
        self.controller.request_fullscreen_toggle()
        self.visible = False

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
        self._status_msg = f"Microphone -> {'system default' if nxt is None else f'#{nxt}'} (saved)."

    def _cycle_stt(self) -> None:
        vs = self.controller.config_manager.config.voice
        try:
            pos = self.STT_ENGINES.index(vs.stt_recognizer)
        except ValueError:
            pos = 0
        nxt = self.STT_ENGINES[(pos + 1) % len(self.STT_ENGINES)]
        vs.stt_recognizer = nxt
        self.controller.reload_stt_backend()
        self.controller.config_manager.save()
        self._status_msg = f"STT recognizer -> {nxt} (saved)."

    def _cycle_engine(self) -> None:
        vs = self.controller.config_manager.config.voice
        try:
            pos = self.TTS_ENGINES.index(vs.tts_backend)
        except ValueError:
            pos = 0
        nxt = self.TTS_ENGINES[(pos + 1) % len(self.TTS_ENGINES)]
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
        self._status_msg = f"Voice -> {self.controller.speech_output.describe_voice(nxt)} (saved)."

    def _cycle_language(self) -> None:
        vs = self.controller.config_manager.config.voice
        langs = ("auto", "en", "hi", "hinglish")
        cur = getattr(vs, "tts_language", "auto")
        pos = langs.index(cur) if cur in langs else 0
        nxt = langs[(pos + 1) % len(langs)]
        vs.tts_language = nxt
        self.controller.speech_output.set_language(nxt)
        self.controller.config_manager.save()
        self._status_msg = f"Voice language preference -> {nxt} (saved)."

    def _preview_voice(self) -> None:
        ok = self.controller.speech_output.preview_voice()
        self._status_msg = (
            f"Previewing {self.controller.speech_output.describe_voice()}..."
            if ok
            else "TTS muted or unavailable."
        )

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

    def _toggle_wake(self) -> None:
        vs = self.controller.config_manager.config.voice
        nxt = not vs.wake_word_enabled
        res = self.controller.handle_input_sync("/wakeword on" if nxt else "/wakeword off")
        self._status_msg = res.reply[:84]

    def _toggle_continuous(self) -> None:
        vs = self.controller.config_manager.config.voice
        nxt = not self.controller.voice_fsm.continuous_mode
        res = self.controller.handle_input_sync("/continuous on" if nxt else "/continuous off")
        self._status_msg = res.reply[:84]

    def _toggle_mic_mute(self) -> None:
        nxt = not self.controller.voice_input.is_muted
        self.controller.voice_input.set_muted(nxt)
        self.controller.config_manager.config.voice.stt_muted = nxt
        self.controller.config_manager.save()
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
                    self._status_msg = (
                        f"Heard: '{rep.transcript}' (conf={rep.transcript_confidence:.2f}, "
                        f"rms={rep.ac_rms:.3f}, {rep.stt_latency_ms:.0f}ms)"
                    )
                elif rep.error:
                    self._status_msg = f"{rep.error[:64]} (rms={rep.ac_rms:.4f})"
                else:
                    self._status_msg = f"Mic OK (ac_rms={rep.ac_rms:.4f}, peak={rep.ac_peak*100:.1f}%)"
            except Exception as exc:
                self._status_msg = f"Mic test failed: {exc}"
            finally:
                self._testing_mic = False

        threading.Thread(target=_worker, name="korusuke-mic-test", daemon=True).start()

    def _toggle_log(self) -> None:
        ps = self.controller.privacy.settings
        ps.log_conversations = not ps.log_conversations
        self.controller.config_manager.save()
        self._status_msg = f"Conversation logging -> {'ON' if ps.log_conversations else 'OFF'} (saved)."

    def _toggle_consent(self) -> None:
        ps = self.controller.privacy.settings
        ps.require_consent_for_sensitive = not ps.require_consent_for_sensitive
        self.controller.config_manager.save()
        self._status_msg = f"Sensitive consent -> {'ON' if ps.require_consent_for_sensitive else 'OFF'} (saved)."

    def _toggle_redaction(self) -> None:
        ps = self.controller.privacy.settings
        ps.secret_redaction = not ps.secret_redaction
        self.controller.config_manager.save()
        self._status_msg = f"Secret redaction -> {'ON' if ps.secret_redaction else 'OFF'} (saved)."

    def _clear_chat(self) -> None:
        cnt = self.controller.memory.clear_conversations()
        self._status_msg = f"Cleared {cnt} stored conversation messages."
