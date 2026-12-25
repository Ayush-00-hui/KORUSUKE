"""Disabled-by-default Computer Vision Foundation (Section 21 of MASTER_ROADMAP).

Rules:
- Disabled by default (`VisionPolicy.enabled == False`).
- Zero continuous camera recording or silent screen surveillance.
- Face recognition disabled by default (`face_recognition_enabled == False`).
- Visual model output is untrusted perceptual observation: it NEVER executes desktop or robotics actions directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.skills.web_search import sanitize_untrusted_web_text

logger = logging.getLogger(__name__)


@dataclass
class VisionPolicy:
    enabled: bool = False  # Strictly disabled until user opts in
    allow_camera_capture: bool = False
    allow_screenshot_capture: bool = False
    allow_ocr: bool = False
    face_recognition_enabled: bool = False


@dataclass(frozen=True)
class VisionObservation:
    ok: bool
    modality: str  # "camera" | "screenshot" | "ocr" | "scene"
    description: str
    ocr_text: str = ""
    image_path: str = ""
    untrusted_perceptual_only: bool = True
    error: str = ""


class VisionService:
    """Opt-in single-shot perceptual adapter with non-execution isolation."""

    def __init__(
        self,
        policy: VisionPolicy | None = None,
        file_assistant: ScopedFileAssistant | None = None,
        ocr_runner: Callable[[Path], str] | None = None,
    ) -> None:
        self.policy = policy or VisionPolicy()
        self.file_assistant = file_assistant
        self._ocr_runner = ocr_runner

    def set_enabled(self, enabled: bool) -> None:
        self.policy.enabled = bool(enabled)

    def _gate(self, capability_flag: bool, name: str) -> str | None:
        if not self.policy.enabled:
            return f"Vision module is disabled by default (blocked {name}). Enable explicitly in settings."
        if not capability_flag:
            return f"Vision capability '{name}' is not enabled by user policy."
        return None

    def capture_single_camera_frame(self, out_path: Path) -> VisionObservation:
        err = self._gate(self.policy.allow_camera_capture, "camera_capture")
        if err:
            return VisionObservation(ok=False, modality="camera", description=err, error=err)
        try:
            import cv2  # type: ignore[import-not-found]

            cap = cv2.VideoCapture(0)
            try:
                if not cap.isOpened():
                    return VisionObservation(ok=False, modality="camera", description="No accessible camera device found.", error="CAMERA_UNAVAILABLE")
                ok, frame = cap.read()
                if not ok or frame is None:
                    return VisionObservation(ok=False, modality="camera", description="Failed to grab camera frame.", error="CAPTURE_FAILED")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_path), frame)
                h, w = frame.shape[:2]
                return VisionObservation(
                    ok=True,
                    modality="camera",
                    description=f"Captured single frame ({w}x{h}) to {out_path.name}.",
                    image_path=str(out_path),
                )
            finally:
                cap.release()
        except Exception as exc:
            return VisionObservation(ok=False, modality="camera", description=f"Camera capture unavailable: {exc}", error=str(exc))

    def capture_approved_screenshot(self, out_path: Path) -> VisionObservation:
        err = self._gate(self.policy.allow_screenshot_capture, "screenshot_capture")
        if err:
            return VisionObservation(ok=False, modality="screenshot", description=err, error=err)
        try:
            from PIL import ImageGrab

            img = ImageGrab.grab()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(str(out_path))
            return VisionObservation(
                ok=True,
                modality="screenshot",
                description=f"Captured user-approved screenshot ({img.size[0]}x{img.size[1]}).",
                image_path=str(out_path),
            )
        except Exception as exc:
            return VisionObservation(ok=False, modality="screenshot", description=f"Screenshot unavailable: {exc}", error=str(exc))

    def ocr_authorized_image(self, image_path: Path) -> VisionObservation:
        err = self._gate(self.policy.allow_ocr, "ocr")
        if err:
            return VisionObservation(ok=False, modality="ocr", description=err, error=err)
        if self.file_assistant is not None:
            ok_scope, reason_or_path = self.file_assistant.is_within_scope(image_path)
            if not ok_scope:
                msg = f"OCR denied: {reason_or_path}"
                return VisionObservation(ok=False, modality="ocr", description=msg, error=msg)
        if not image_path.is_file():
            return VisionObservation(ok=False, modality="ocr", description="Image file does not exist.", error="NOT_FOUND")
        try:
            if self._ocr_runner is not None:
                raw_text = self._ocr_runner(image_path)
            else:
                import pytesseract  # type: ignore[import-not-found]
                from PIL import Image

                raw_text = pytesseract.image_to_string(Image.open(image_path))
            safe_text = sanitize_untrusted_web_text(raw_text, max_len=1500)
            return VisionObservation(
                ok=True,
                modality="ocr",
                description=f"OCR extracted {len(safe_text)} sanitized characters from {image_path.name}.",
                ocr_text=safe_text,
                image_path=str(image_path),
            )
        except Exception as exc:
            return VisionObservation(ok=False, modality="ocr", description=f"OCR unavailable: {exc}", error=str(exc))
