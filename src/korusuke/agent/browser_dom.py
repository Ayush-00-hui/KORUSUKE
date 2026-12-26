"""Playwright-backed real Browser DOM inspection & bounded automation controller."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import re
import sys
from typing import Any
import urllib.parse

from korusuke.skills.web_search import is_safe_public_url, sanitize_untrusted_web_text

logger = logging.getLogger(__name__)

_SENSITIVE_TARGET_RE = re.compile(
    r"\b(pay|purchase|checkout|buy|transfer|delete\s+account|password|login|sign\s*in|submit\s+order|send\s+money)\b",
    re.IGNORECASE,
)


class BrowserDOMController:
    """Bounded, injection-hardened Playwright DOM reader/actor with strict cleanup.

    Always closes its launched Playwright browser/context at the end of every operation so zero
    orphan browser windows remain.
    """

    def __init__(
        self,
        *,
        allow_loopback_for_test: bool = False,
        default_timeout_ms: int = 12000,
    ) -> None:
        self.allow_loopback_for_test = bool(allow_loopback_for_test)
        self.default_timeout_ms = max(2000, min(30000, int(default_timeout_ms)))

    @staticmethod
    def is_available() -> bool:
        return importlib.util.find_spec("playwright") is not None

    @staticmethod
    def discover_executable(preferred_browser: str = "auto") -> str | None:
        """Locate an installed Chromium-based Windows executable if requested."""
        if not sys.platform.startswith("win"):
            return None
        pref = (preferred_browser or "auto").strip().lower()
        candidates: dict[str, list[Path]] = {
            "brave": [
                Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
                Path(r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe"),
                Path.home() / r"AppData\Local\BraveSoftware\Brave-Browser\Application\brave.exe",
            ],
            "edge": [
                Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            ],
            "chrome": [
                Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
                Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe",
            ],
        }
        order = [pref] if pref in candidates else ["chrome", "edge", "brave"]
        for name in order:
            for p in candidates[name]:
                if p.is_file():
                    return str(p)
        return None

    def _validate_url(self, url: str) -> tuple[bool, str]:
        raw = (url or "").strip()
        if not raw:
            return False, "URL is empty."
        low = raw.lower()
        if "://" not in low and not low.startswith(("javascript:", "data:", "vbscript:", "about:")):
            raw = "https://" + raw
        if self.allow_loopback_for_test:
            parsed = urllib.parse.urlparse(raw)
            if parsed.scheme.lower() in {"http", "https"} and (parsed.hostname or "").lower() in {"127.0.0.1", "localhost"}:
                return True, raw
        return is_safe_public_url(raw)

    def _open_page(self, playwright_ctx: Any, *, browser_pref: str, headless: bool):
        exe = None if browser_pref in {"chromium", "playwright"} else self.discover_executable(browser_pref)
        launch_kwargs: dict[str, Any] = {"headless": bool(headless)}
        if exe:
            launch_kwargs["executable_path"] = exe
        try:
            browser = playwright_ctx.chromium.launch(**launch_kwargs)
        except Exception:
            if exe:
                # Fallback to Playwright's bundled chromium if branded exe refuses headless/flags.
                browser = playwright_ctx.chromium.launch(headless=bool(headless))
            else:
                raise
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        page.set_default_timeout(self.default_timeout_ms)
        return browser, context, page

    def read_page(
        self,
        url: str,
        *,
        browser: str = "auto",
        headless: bool = True,
        wait_ms: int = 800,
        max_chars: int = 1000,
    ) -> dict[str, Any]:
        ok_u, target_or_err = self._validate_url(url)
        if not ok_u:
            return {"ok": False, "status": "rejected", "error": target_or_err}
        if not self.is_available():
            return {"ok": False, "status": "unavailable", "error": "Playwright package is not installed."}

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            br = None
            ctx = None
            try:
                br, ctx, page = self._open_page(p, browser_pref=browser, headless=headless)
                resp = page.goto(target_or_err, wait_until="domcontentloaded")
                if wait_ms > 0:
                    page.wait_for_timeout(min(5000, int(wait_ms)))
                title = sanitize_untrusted_web_text(page.title(), max_len=200)
                final_url = page.url
                snapshot = page.evaluate(
                    """() => {
                        const heads = Array.from(document.querySelectorAll('h1, h2')).slice(0, 6).map(e => (e.innerText || '').trim()).filter(Boolean);
                        const links = document.querySelectorAll('a[href]').length;
                        const text = (document.body ? document.body.innerText : '') || '';
                        return { heads, links, text: text.slice(0, 4000) };
                    }"""
                )
                excerpt = sanitize_untrusted_web_text(str((snapshot or {}).get("text") or ""), max_len=max_chars)
                heads = [sanitize_untrusted_web_text(str(h), max_len=120) for h in ((snapshot or {}).get("heads") or [])]
                status_code = resp.status if resp is not None else 200
                return {
                    "ok": status_code < 400,
                    "status": "executed" if status_code < 400 else "http_error",
                    "http_status": status_code,
                    "url": final_url,
                    "title": title,
                    "headings": heads,
                    "links_count": int((snapshot or {}).get("links") or 0),
                    "text_excerpt": excerpt,
                }
            except Exception as exc:
                return {"ok": False, "status": "failed", "error": f"Playwright read_page failed: {exc}"}
            finally:
                try:
                    if ctx is not None:
                        ctx.close()
                except Exception:
                    pass
                try:
                    if br is not None:
                        br.close()
                except Exception:
                    pass

    def verify_dom(
        self,
        url: str,
        *,
        expected_text: str = "",
        browser: str = "auto",
        headless: bool = True,
    ) -> dict[str, Any]:
        res = self.read_page(url, browser=browser, headless=headless, wait_ms=600, max_chars=1600)
        if not res.get("ok"):
            return res
        exp = expected_text.strip().lower()
        haystack = f"{res.get('title', '')} {res.get('text_excerpt', '')} {res.get('url', '')}".lower()
        matched = (exp in haystack) if exp else True
        res["expected_text"] = expected_text
        res["matched_expected"] = matched
        res["ok"] = bool(res.get("ok") and matched)
        if not matched:
            res["status"] = "mismatch"
            res["error"] = f"Loaded '{res.get('title')}', but expected text '{expected_text}' was not found."
        return res

    def click_element(
        self,
        url: str,
        target: str,
        *,
        browser: str = "auto",
        headless: bool = True,
    ) -> dict[str, Any]:
        clean_target = (target or "").strip()
        if not clean_target:
            return {"ok": False, "status": "rejected", "error": "Click target text or selector is required."}
        if _SENSITIVE_TARGET_RE.search(clean_target):
            return {"ok": False, "status": "rejected", "error": f"Refusing autonomous click on sensitive target '{clean_target}'."}
        ok_u, target_or_err = self._validate_url(url)
        if not ok_u:
            return {"ok": False, "status": "rejected", "error": target_or_err}
        if not self.is_available():
            return {"ok": False, "status": "unavailable", "error": "Playwright package is not installed."}

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            br = None
            ctx = None
            try:
                br, ctx, page = self._open_page(p, browser_pref=browser, headless=headless)
                page.goto(target_or_err, wait_until="domcontentloaded")
                page.wait_for_timeout(400)
                loc = page.locator(clean_target)
                if loc.count() == 0:
                    loc = page.get_by_role("link", name=clean_target)
                if loc.count() == 0:
                    loc = page.get_by_role("button", name=clean_target)
                if loc.count() == 0:
                    loc = page.get_by_text(clean_target, exact=False)
                if loc.count() == 0:
                    return {"ok": False, "status": "not_found", "error": f"Element matching '{clean_target}' not found on page."}
                loc.first.click()
                page.wait_for_timeout(600)
                return {
                    "ok": True,
                    "status": "executed",
                    "clicked": clean_target,
                    "url": page.url,
                    "title": sanitize_untrusted_web_text(page.title(), max_len=200),
                }
            except Exception as exc:
                return {"ok": False, "status": "failed", "error": f"Playwright click failed: {exc}"}
            finally:
                try:
                    if ctx is not None:
                        ctx.close()
                except Exception:
                    pass
                try:
                    if br is not None:
                        br.close()
                except Exception:
                    pass

    def youtube_top_result(
        self,
        query: str,
        *,
        browser: str = "auto",
        headless: bool = True,
        click_first: bool = False,
    ) -> dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return {"ok": False, "status": "rejected", "error": "YouTube search query is required."}
        if not self.is_available():
            return {"ok": False, "status": "unavailable", "error": "Playwright package is not installed."}

        from playwright.sync_api import sync_playwright

        search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(q)}"
        with sync_playwright() as p:
            br = None
            ctx = None
            try:
                br, ctx, page = self._open_page(p, browser_pref=browser, headless=headless)
                page.goto(search_url, wait_until="domcontentloaded")
                page.wait_for_timeout(1500)
                videos = page.evaluate(
                    """() => {
                        const anchors = Array.from(document.querySelectorAll('a#video-title'));
                        return anchors.slice(0, 5).map(a => ({
                            title: (a.textContent || a.getAttribute('title') || '').trim(),
                            href: a.getAttribute('href') || ''
                        })).filter(v => v.title && v.href);
                    }"""
                )
                if not videos:
                    return {
                        "ok": False,
                        "status": "not_found",
                        "url": page.url,
                        "title": sanitize_untrusted_web_text(page.title(), max_len=160),
                        "error": f"No YouTube video results rendered for '{q}'.",
                    }
                top = videos[0]
                top_title = sanitize_untrusted_web_text(str(top.get("title") or ""), max_len=160)
                top_href = str(top.get("href") or "")
                top_url = urllib.parse.urljoin("https://www.youtube.com", top_href)
                if click_first:
                    page.goto(top_url, wait_until="domcontentloaded")
                    page.wait_for_timeout(1000)
                return {
                    "ok": True,
                    "status": "executed",
                    "query": q,
                    "top_title": top_title,
                    "top_url": page.url if click_first else top_url,
                    "results": [
                        {
                            "title": sanitize_untrusted_web_text(str(v.get("title") or ""), max_len=120),
                            "url": urllib.parse.urljoin("https://www.youtube.com", str(v.get("href") or "")),
                        }
                        for v in videos
                    ],
                }
            except Exception as exc:
                return {"ok": False, "status": "failed", "error": f"YouTube DOM lookup failed: {exc}"}
            finally:
                try:
                    if ctx is not None:
                        ctx.close()
                except Exception:
                    pass
                try:
                    if br is not None:
                        br.close()
                except Exception:
                    pass
