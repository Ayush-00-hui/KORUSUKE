"""Windows UI Automation controller using accessible UIAutomationCore.dll with secret/password protection."""

from __future__ import annotations

import logging
import re
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from korusuke.privacy import redact_secrets

logger = logging.getLogger(__name__)

_SENSITIVE_FIELD_RE = re.compile(r"(?i)(password|passcode|\bpin\b|secret|token|cvv|\botp\b|api[ _-]?key|credential)")


@dataclass(frozen=True)
class UIElementInfo:
    control_type: str
    name: str
    automation_id: str
    is_password: bool = False
    is_enabled: bool = True


class WindowsUIAController:
    """Accessibility-first Windows UI Automation wrapper (never exposes password fields to LLM)."""

    def is_available(self) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            import uiautomation  # noqa: F401

            return True
        except Exception:
            return False

    @staticmethod
    def _find_window_control(auto, window_query: str):
        q = (window_query or "").strip().lower()
        root = auto.GetRootControl()
        if not q:
            fg = auto.GetForegroundControl()
            return fg.GetTopLevelControl() if fg else None
        for child in root.GetChildren():
            try:
                name = (child.Name or "").strip()
                if name and q in name.lower():
                    return child
            except Exception:
                continue
        return None

    @staticmethod
    def _is_sensitive_control(ctrl) -> bool:
        try:
            if getattr(ctrl, "IsPassword", False):
                return True
            lbl = f"{getattr(ctrl, 'Name', '') or ''} {getattr(ctrl, 'AutomationId', '') or ''}"
            if _SENSITIVE_FIELD_RE.search(lbl):
                return True
        except Exception:
            return True
        return False

    def inspect_window(self, window_query: str = "", max_elements: int = 28) -> tuple[bool, str, list[dict[str, Any]]]:
        if not self.is_available():
            return False, "Windows UI Automation (uiautomation) is unavailable.", []
        import uiautomation as auto

        max_items = max(5, min(50, int(max_elements)))
        try:
            with auto.UIAutomationInitializerInThread():
                win = self._find_window_control(auto, window_query)
                if win is None:
                    return False, f"No visible window matched '{window_query or 'foreground'}'.", []
                win_title = redact_secrets(str(win.Name or "Window"))[0]

                elements: list[dict[str, Any]] = []
                q = deque([(win, 0)])
                visited = 0
                while q and len(elements) < max_items and visited < 180:
                    ctrl, depth = q.popleft()
                    visited += 1
                    try:
                        ctype = str(ctrl.ControlTypeName or "")
                        is_pw = self._is_sensitive_control(ctrl)
                        raw_name = "[REDACTED_SENSITIVE]" if is_pw else redact_secrets(str(ctrl.Name or "").strip())[0]
                        aid = redact_secrets(str(ctrl.AutomationId or "").strip())[0]
                        if depth > 0 and (raw_name or aid) and ctype in {
                            "ButtonControl",
                            "MenuItemControl",
                            "TabItemControl",
                            "EditControl",
                            "DocumentControl",
                            "CheckBoxControl",
                            "RadioButtonControl",
                            "ComboBoxControl",
                            "ListItemControl",
                            "HyperlinkControl",
                            "TextControl",
                        }:
                            elements.append(
                                {
                                    "type": ctype.replace("Control", ""),
                                    "name": raw_name[:80],
                                    "automation_id": aid[:60],
                                    "is_password": is_pw,
                                    "enabled": bool(ctrl.IsEnabled),
                                }
                            )
                        if depth < 5:
                            for ch in ctrl.GetChildren():
                                q.append((ch, depth + 1))
                    except Exception:
                        continue

                lines = [f"Accessible UI elements in '{win_title}' ({len(elements)} shown):"]
                for el in elements[:20]:
                    lbl = el["name"] or f"id={el['automation_id']}"
                    lines.append(f"  - [{el['type']}] {lbl}")
                return True, "\n".join(lines), elements
        except Exception as exc:
            logger.warning("UIA inspect failed: %s", exc)
            return False, f"UI inspection failed: {exc}", []

    def _find_descendant(self, win, element_name: str, control_type: str | None = None):
        target = element_name.strip().lower()
        ct_filter = control_type.strip().lower() if control_type else ""
        q = deque([(win, 0)])
        visited = 0
        best = None
        while q and visited < 260:
            ctrl, depth = q.popleft()
            visited += 1
            try:
                ctype = str(ctrl.ControlTypeName or "").lower()
                name = str(ctrl.Name or "").strip().lower()
                aid = str(ctrl.AutomationId or "").strip().lower()
                if depth > 0 and (not ct_filter or ct_filter in ctype):
                    if name == target or (aid and aid == target):
                        return ctrl
                    if best is None and (target in name or (aid and target in aid)):
                        best = ctrl
                if depth < 6:
                    for ch in ctrl.GetChildren():
                        q.append((ch, depth + 1))
            except Exception:
                continue
        return best

    def click_element(
        self,
        window_query: str,
        element_name: str,
        control_type: str | None = None,
        *,
        cancel_event=None,
    ) -> tuple[bool, str]:
        if cancel_event is not None and cancel_event.is_set():
            return False, "Blocked: emergency stop / cancellation active."
        if not self.is_available():
            return False, "Windows UI Automation unavailable."
        if not element_name.strip():
            return False, "Element name is required."
        import uiautomation as auto

        try:
            with auto.UIAutomationInitializerInThread():
                win = self._find_window_control(auto, window_query)
                if win is None:
                    return False, f"Window '{window_query}' not found."
                try:
                    win.SetActive()
                except Exception:
                    pass
                ctrl = self._find_descendant(win, element_name, control_type)
                if ctrl is None:
                    return False, f"Accessible element '{element_name}' not found in '{win.Name}'."
                if self._is_sensitive_control(ctrl):
                    return False, "Refusing to interact with a password/credential UI field."
                # Phase R15.3.4: Revalidate foreground window & cancellation strictly before dispatch!
                from korusuke.agent.action_hierarchy import verify_foreground_unchanged

                fg_now = auto.GetForegroundControl()
                top_now = fg_now.GetTopLevelControl() if fg_now else None
                fg_chk = verify_foreground_unchanged(
                    int(getattr(win, "NativeWindowHandle", 0) or 0),
                    int(getattr(top_now, "NativeWindowHandle", 0) or 0),
                    cancel_event=cancel_event,
                )
                if not fg_chk.allowed:
                    return False, fg_chk.reason
                # Prefer accessibility pattern invocation over raw screen coordinates.
                try:
                    inv = ctrl.GetInvokePattern()
                    if inv:
                        inv.Invoke()
                        return True, f"Invoked '{ctrl.Name or element_name}' in '{win.Name}'."
                except Exception:
                    pass
                try:
                    sel = ctrl.GetSelectionItemPattern()
                    if sel:
                        sel.Select()
                        return True, f"Selected '{ctrl.Name or element_name}' in '{win.Name}'."
                except Exception:
                    pass
                ctrl.Click(simulateMove=False)
                return True, f"Clicked '{ctrl.Name or element_name}' in '{win.Name}'."
        except Exception as exc:
            return False, f"UIA click failed: {exc}"

    def type_text(
        self,
        window_query: str,
        element_name: str,
        text: str,
        *,
        cancel_event=None,
    ) -> tuple[bool, str]:
        if cancel_event is not None and cancel_event.is_set():
            return False, "Blocked: emergency stop / cancellation active."
        if not self.is_available():
            return False, "Windows UI Automation unavailable."
        import uiautomation as auto

        try:
            with auto.UIAutomationInitializerInThread():
                win = self._find_window_control(auto, window_query)
                if win is None:
                    return False, f"Window '{window_query}' not found."
                try:
                    win.SetActive()
                except Exception:
                    pass
                ctrl = None
                if element_name.strip():
                    ctrl = self._find_descendant(win, element_name, "edit") or self._find_descendant(win, element_name)
                else:
                    ctrl = self._find_descendant(win, "", "edit") or self._find_descendant(win, "", "document") or auto.GetFocusedControl()
                if ctrl is None:
                    return False, f"No accessible text input found in '{win.Name}'."
                if self._is_sensitive_control(ctrl):
                    return False, "Refusing to type into a password/credential field."
                from korusuke.agent.action_hierarchy import verify_foreground_unchanged

                fg_now = auto.GetForegroundControl()
                top_now = fg_now.GetTopLevelControl() if fg_now else None
                fg_chk = verify_foreground_unchanged(
                    int(getattr(win, "NativeWindowHandle", 0) or 0),
                    int(getattr(top_now, "NativeWindowHandle", 0) or 0),
                    cancel_event=cancel_event,
                )
                if not fg_chk.allowed:
                    return False, fg_chk.reason
                ctrl.SetFocus()
                try:
                    vp = ctrl.GetValuePattern()
                    if vp and not vp.IsReadOnly:
                        vp.SetValue(text)
                        return True, f"Entered text into '{ctrl.Name or 'input'}' in '{win.Name}'."
                except Exception:
                    pass
                ctrl.SendKeys(text, interval=0.01)
                return True, f"Typed text into '{ctrl.Name or 'input'}' in '{win.Name}'."
        except Exception as exc:
            return False, f"UIA type_text failed: {exc}"

    def navigate_menu(self, window_query: str, menu_path: list[str], *, cancel_event=None) -> tuple[bool, str]:
        if cancel_event is not None and cancel_event.is_set():
            return False, "Blocked: emergency stop / cancellation active."
        if not menu_path:
            return False, "Menu path is required."
        for item in menu_path[:5]:
            ok, msg = self.click_element(window_query, item, cancel_event=cancel_event)
            if not ok:
                return False, f"Menu step '{item}' failed: {msg}"
        return True, f"Navigated menu: {' -> '.join(menu_path[:5])}."

    def scroll(
        self,
        window_query: str = "",
        direction: str = "down",
        amount: int = 3,
        *,
        cancel_event=None,
    ) -> tuple[bool, str]:
        if cancel_event is not None and cancel_event.is_set():
            return False, "Blocked: emergency stop / cancellation active."
        if not self.is_available():
            return False, "Windows UI Automation unavailable."
        import uiautomation as auto

        dir_low = direction.strip().lower()
        if dir_low not in {"up", "down"}:
            return False, "Scroll direction must be 'up' or 'down'."
        steps = max(1, min(15, int(amount)))
        try:
            with auto.UIAutomationInitializerInThread():
                win = self._find_window_control(auto, window_query)
                if win is None:
                    return False, f"Window '{window_query}' not found."
                try:
                    win.SetActive()
                except Exception:
                    pass
                from korusuke.agent.action_hierarchy import verify_foreground_unchanged

                fg_now = auto.GetForegroundControl()
                top_now = fg_now.GetTopLevelControl() if fg_now else None
                fg_chk = verify_foreground_unchanged(
                    int(getattr(win, "NativeWindowHandle", 0) or 0),
                    int(getattr(top_now, "NativeWindowHandle", 0) or 0),
                    cancel_event=cancel_event,
                )
                if not fg_chk.allowed:
                    return False, fg_chk.reason
                if dir_low == "down":
                    win.WheelDown(wheelTimes=steps)
                else:
                    win.WheelUp(wheelTimes=steps)
                return True, f"Scrolled {dir_low} ({steps}x) in '{win.Name}'."
        except Exception as exc:
            return False, f"UIA scroll failed: {exc}"

    @staticmethod
    def capture_screenshot(output_path: Path) -> tuple[bool, str]:
        """Save a local screenshot for optional visual inspection (stored outside Git or logs/)."""
        try:
            from PIL import ImageGrab

            output_path.parent.mkdir(parents=True, exist_ok=True)
            img = ImageGrab.grab()
            img.save(str(output_path))
            return True, f"Saved screenshot to {output_path}"
        except Exception as exc:
            return False, f"Screenshot capture failed: {exc}"
