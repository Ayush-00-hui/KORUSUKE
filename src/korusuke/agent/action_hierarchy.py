"""Phase 40: Capability-based Windows action hierarchy & blind-click safety guard."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable


class ActionTier(IntEnum):
    """Preferred Windows automation order (lower rank = safer & more observable)."""

    NATIVE_API = 1
    APP_API = 2
    WINDOWS_UIA = 3
    BROWSER_DOM = 4
    AUTHORIZED_VISION = 5
    GUI_FALLBACK = 6


@dataclass(frozen=True)
class ClickSafetyCheck:
    allowed: bool
    reason: str


def select_action_tier(available_tiers: Iterable[ActionTier]) -> ActionTier:
    """Choose the safest, highest-observability automation tier available."""
    tiers = list(available_tiers)
    if not tiers:
        return ActionTier.GUI_FALLBACK
    return min(tiers, key=lambda t: int(t))


def validate_coordinate_click(
    *,
    target_window_verified: bool,
    target_bounds_known: bool,
    x: int,
    y: int,
    screen_bounds: tuple[int, int, int, int] = (0, 0, 1920, 1080),
    vision_authorized: bool = False,
) -> ClickSafetyCheck:
    """Refuse blind coordinate clicks when target window identity or element bounds are unverified."""
    if not target_window_verified:
        return ClickSafetyCheck(False, "Blocked: target window identity is not verified.")
    if not target_bounds_known:
        return ClickSafetyCheck(False, "Blocked: target element bounds are unknown (no blind clicks).")
    if not vision_authorized:
        return ClickSafetyCheck(False, "Blocked: coordinate fallback requires explicit owner vision authorization.")
    left, top, right, bottom = screen_bounds
    if not (left <= x < right and top <= y < bottom):
        return ClickSafetyCheck(False, f"Blocked: coordinates ({x}, {y}) outside screen bounds {screen_bounds}.")
    return ClickSafetyCheck(True, "Coordinate click permitted on verified target.")


def verify_foreground_unchanged(
    expected_hwnd: int,
    current_hwnd: int,
    *,
    cancel_event=None,
) -> ClickSafetyCheck:
    """Revalidate foreground window identity and emergency stop immediately before each UI action."""
    if cancel_event is not None and cancel_event.is_set():
        return ClickSafetyCheck(False, "Blocked: emergency stop / cancellation active.")
    if not expected_hwnd or not current_hwnd:
        return ClickSafetyCheck(False, "Blocked: foreground window handle unavailable.")
    if int(expected_hwnd) != int(current_hwnd):
        return ClickSafetyCheck(
            False,
            f"Blocked: unexpected foreground-window change (expected {expected_hwnd}, active {current_hwnd}).",
        )
    return ClickSafetyCheck(True, "Foreground window identity verified unchanged.")


def dpi_scaled_bounds(
    bounds: tuple[int, int, int, int],
    *,
    dpi_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Scale logical bounds cleanly for multi-monitor DPI awareness."""
    s = max(0.5, float(dpi_scale))
    l, t, r, b = bounds
    return (int(round(l * s)), int(round(t * s)), int(round(r * s)), int(round(b * s)))
