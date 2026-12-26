"""Top-level GUI and headless CLI runners for Korusuke Phase 2.0."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.logging_setup import setup_logging
from korusuke.models import Emotion

logger = logging.getLogger(__name__)


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_cli(controller: RobotController) -> int:
    """Headless text conversation mode (ideal for SSH, testing, and Raspberry Pi)."""
    name = controller.config_manager.config.robot.name
    print(f"{name} Phase 2.0 (CLI mode) — type /help for commands, /quit to exit.")
    print(
        f"Provider: {controller.conversation.provider.name} | "
        f"perf={controller.config_manager.config.robot.performance_mode.value} | "
        f"personality={controller.personality.mode.value}"
    )
    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            return 0
        if not user_input:
            continue
        if user_input.lower() in {"/quit", "/exit", "exit", "quit"}:
            print(f"{name} > Bye! See you soon.")
            return 0
        result = controller.handle_input_sync(user_input)
        print(f"{name} [{result.emotion.value} | {result.route}] > {result.reply}")


def run_gui(controller: RobotController) -> int:
    """Launch the minimal black-and-cyan Pygame robot face + chat + settings UI."""
    import pygame

    from korusuke.ui.chat_panel import ChatPanel
    from korusuke.ui.renderer import RobotFaceRenderer
    from korusuke.ui.settings_panel import AudioSettingsPanel

    cfg = controller.config_manager.config
    pygame.init()
    try:
        pygame.key.set_repeat(380, 38)
        fullscreen_face = cfg.ui.fullscreen_face_mode

        def _create_screen(full: bool) -> pygame.Surface:
            if full:
                return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            return pygame.display.set_mode((max(1120, cfg.ui.width), max(720, cfg.ui.height)), pygame.RESIZABLE)

        screen = _create_screen(fullscreen_face)
        pygame.display.set_caption(cfg.ui.window_title)

        clock = pygame.time.Clock()
        renderer = RobotFaceRenderer(cfg.ui.theme)
        chat = ChatPanel(cfg.ui.theme, robot_name=cfg.robot.name)
        settings_panel = AudioSettingsPanel(cfg.ui.theme, controller)

        for msg in controller.get_initial_history()[-16:]:
            chat.add_entry(msg.role, msg.content, msg.emotion.value if msg.emotion else None)

        if not chat.entries:
            chat.add_entry(
                "assistant",
                f"Hey! I'm {cfg.robot.name} (Phase 2.0). Running '{cfg.ai.provider}' "
                f"[{cfg.robot.performance_mode.value}]. Say hi in English or Hinglish, press F10 to talk, or Ctrl+, for Settings!",
                emotion="happy",
            )

        show_chat = cfg.ui.show_chat_panel
        show_status = cfg.ui.show_status_bar
        expr_keys = {
            pygame.K_F1: Emotion.IDLE,
            pygame.K_F2: Emotion.HAPPY,
            pygame.K_F3: Emotion.SAD,
            pygame.K_F4: Emotion.ANGRY,
            pygame.K_F5: Emotion.THINKING,
            pygame.K_F6: Emotion.LISTENING,
            pygame.K_F7: Emotion.SPEAKING,
            pygame.K_F8: Emotion.SLEEPING,
        }

        running = True
        last_face_rect = pygame.Rect(0, 38, 600, 420)
        while running:
            dt = clock.tick(cfg.ui.target_fps) / 1000.0

            if controller.consume_fullscreen_toggle():
                fullscreen_face = not fullscreen_face
                screen = _create_screen(fullscreen_face)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if settings_panel.visible:
                            settings_panel.toggle()
                            continue
                        if fullscreen_face:
                            fullscreen_face = False
                            screen = _create_screen(False)
                            continue
                        running = False
                        break
                    if (event.key == pygame.K_f and (event.mod & pygame.KMOD_CTRL)) or (
                        event.key in {pygame.K_RETURN, pygame.K_KP_ENTER} and (event.mod & pygame.KMOD_ALT)
                    ):
                        fullscreen_face = not fullscreen_face
                        screen = _create_screen(fullscreen_face)
                        continue
                    if event.key == pygame.K_COMMA and (event.mod & pygame.KMOD_CTRL):
                        settings_panel.toggle()
                        continue
                    if event.key == pygame.K_3 and (event.mod & pygame.KMOD_CTRL) and renderer.renderer_3d.is_available:
                        renderer.use_3d = not renderer.use_3d
                        continue
                    if event.key == pygame.K_c and (event.mod & pygame.KMOD_CTRL) and controller.is_busy:
                        msg = controller.cancel_active_turn()
                        chat.add_entry("assistant", msg, emotion="idle")
                        continue
                    if event.key == pygame.K_F9:
                        show_chat = not show_chat
                        continue
                    if event.key == pygame.K_F10:
                        msg = controller.toggle_ptt()
                        chat.add_entry("assistant", msg, emotion="listening")
                        continue
                    if event.key == pygame.K_F11:
                        muted = not controller.voice_input.is_muted
                        controller.voice_input.set_muted(muted)
                        chat.add_entry("assistant", "Microphone muted." if muted else "Microphone unmuted.")
                        continue
                    if event.key == pygame.K_F12:
                        if controller.speech_output.is_speaking:
                            controller.interrupt_speech()
                            chat.add_entry("assistant", "Speech playback interrupted.")
                        else:
                            muted = not controller.speech_output.is_muted
                            controller.speech_output.set_muted(muted)
                            chat.add_entry("assistant", "TTS muted." if muted else "TTS unmuted.")
                        continue
                    if event.key in expr_keys:
                        controller.set_expression(expr_keys[event.key], manual=True)
                        continue

                if settings_panel.handle_event(event):
                    continue

                if renderer.handle_event(event, last_face_rect):
                    continue

                if show_chat and not fullscreen_face:
                    submitted = chat.handle_event(event)
                    if submitted:
                        if submitted == "__PTT__":
                            msg = controller.toggle_ptt()
                            chat.add_entry("assistant", msg, emotion="listening")
                            continue
                        if submitted == "__SETTINGS__":
                            settings_panel.toggle()
                            continue
                        if submitted.lower() in {"/quit", "/exit"}:
                            running = False
                            break
                        if submitted.lower() == "/clear":
                            chat.clear_view()
                        if controller.submit_input(submitted):
                            chat.add_entry("user", submitted)

            for res in controller.poll_results():
                chat.add_entry("assistant", res.reply, res.emotion.value)

            face_state = controller.step_frame(dt)
            w, h = screen.get_size()

            if fullscreen_face:
                last_face_rect = pygame.Rect(0, 0, w, h)
                renderer.draw(
                    screen,
                    last_face_rect,
                    face_state,
                    privacy_mic_active=(not controller.voice_input.is_muted and (controller.voice_input.is_listening or controller.live_mic_level > 0.0)),
                )
                if settings_panel.visible:
                    settings_panel.draw(screen, pygame.Rect(0, 0, w, h))
            else:
                status_h = 38 if show_status else 0
                body_h = max(120, h - status_h)

                if show_status:
                    status_rect = pygame.Rect(0, 0, w, status_h)
                    chat.draw_status_bar(screen, status_rect, controller.status_snapshot, clock.get_fps())

                if show_chat and w >= 1020:
                    face_w = int(w * 0.54)
                    last_face_rect = pygame.Rect(0, status_h, face_w, body_h)
                    chat_rect = pygame.Rect(face_w, status_h, w - face_w, body_h)
                elif show_chat:
                    chat_h = max(200, int(body_h * 0.42))
                    face_h = max(140, body_h - chat_h)
                    last_face_rect = pygame.Rect(0, status_h, w, face_h)
                    chat_rect = pygame.Rect(0, status_h + face_h, w, body_h - face_h)
                else:
                    last_face_rect = pygame.Rect(0, status_h, w, body_h)
                    chat_rect = pygame.Rect(0, 0, 0, 0)

                renderer.draw(
                    screen,
                    last_face_rect,
                    face_state,
                    privacy_mic_active=(not controller.voice_input.is_muted and (controller.voice_input.is_listening or controller.live_mic_level > 0.0)),
                )

                if show_chat:
                    chat.draw(
                        screen,
                        chat_rect,
                        dt,
                        busy=controller.is_busy,
                        listening=controller.voice_input.is_listening,
                        streaming_text=controller.streaming_preview,
                    )

                if settings_panel.visible:
                    settings_panel.draw(screen, pygame.Rect(0, status_h, w, h - status_h))

            pygame.display.flip()
    finally:
        pygame.quit()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Korusuke Phase 2.0 — Intelligent Personal AI Companion")
    parser.add_argument("--cli", action="store_true", help="Run in headless terminal chat mode")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML settings file")
    parser.add_argument(
        "--provider",
        choices=["mock", "ollama", "llamacpp", "remote", "dgx_spark", "cloud"],
        default=None,
        help="Override AI provider for this session",
    )
    parser.add_argument("--fullscreen-face", action="store_true", help="Start in dedicated fullscreen robot-face mode")
    parser.add_argument("--pygame", action="store_true", help="Force legacy Pygame window instead of WebGL 3D UI")
    parser.add_argument("--smoke-test", action="store_true", help="Initialize app, step briefly, and exit cleanly")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    project_root = _default_project_root()
    config_manager = ConfigManager(config_path=args.config, project_root=project_root)
    if args.provider:
        config_manager.update_provider(args.provider, persist=False)
    if args.fullscreen_face:
        config_manager.config.ui.fullscreen_face_mode = True

    setup_logging(config_manager.config.logging, project_root=project_root)
    logger.info(
        "Starting Korusuke Phase 2.0 | provider=%s | mode=%s | perf=%s | cli=%s",
        config_manager.config.ai.provider,
        config_manager.config.personality.mode.value,
        config_manager.config.robot.performance_mode.value,
        args.cli,
    )

    controller = RobotController(config_manager=config_manager, start_worker=not args.smoke_test)
    try:
        if args.smoke_test:
            res = controller.handle_input_sync("hello")
            for _ in range(10):
                controller.step_frame(1.0 / 30.0)
            print(f"SMOKE_OK provider={res.provider} emotion={res.emotion.value} reply={res.reply!r}")
            return 0
        if args.cli:
            return run_cli(controller)
        if not args.pygame:
            from korusuke.ui.web_server import run_web_ui

            rc = run_web_ui(controller, open_browser_window=True)
            if rc >= 0:
                return rc
        return run_gui(controller)
    finally:
        controller.close()
        logger.info("Korusuke shut down cleanly.")
