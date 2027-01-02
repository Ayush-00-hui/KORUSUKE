"""Zero-dependency offline MockAIProvider with English + Hinglish and personality support."""

from __future__ import annotations

import re
import time

from korusuke.ai.base import AIContext, AIProvider
from korusuke.models import (
    AIResponse,
    Emotion,
    MemoryUpdate,
    PersonalityMode,
    TaskCommand,
    TaskName,
)

_HINGLISH_MARKERS = re.compile(
    r"\b(kya|kaise|kaisa|kaisi|hai|hain|ho|hoon|hun|nahi|nhi|bhai|yaar|acha|accha|theek|thik|"
    r"mera|meri|mere|tera|teri|tum|aap|mujhe|batao|karo|karna|chalo|shukriya|mast|badhiya|"
    r"samay|waqt|yaad|khush|dukhi|udaas|gussa|namaste|suno|so\s*jao|kitna|kitne|kaun|kahan)\b",
    re.IGNORECASE,
)

_NAME_PATTERN = re.compile(
    r"\b(?:my name is|i am|i'm|mera naam)\s+([A-Za-z][A-Za-z0-9_ -]{1,28}?)(?:\s+(?:hai|hoon|hun|and)\b|[.,!?\n]|$)",
    re.IGNORECASE,
)
_REMIND_PATTERN = re.compile(r"\b(?:remind me to|reminder[:\s]+|yaad dilana)\s+(.+)", re.IGNORECASE)
_OPEN_APP_PATTERN = re.compile(r"\b(?:open|launch|kholo)\s+([a-zA-Z0-9_-]+)", re.IGNORECASE)
_PERSONALITY_PATTERN = re.compile(
    r"\b(?:be|switch to|mode|set personality(?: to)?)\s+(friendly|funny|serious|sarcastic)\b",
    re.IGNORECASE,
)
_EXPRESSION_PATTERN = re.compile(
    r"\b(?:look|be|feel|expression|face|act)\s+(idle|happy|sad|angry|thinking|listening|speaking|sleeping)\b",
    re.IGNORECASE,
)


def detect_language(text: str, preferred: str = "auto") -> str:
    if preferred in {"en", "hinglish"}:
        return preferred
    return "hinglish" if _HINGLISH_MARKERS.search(text) else "en"


class MockAIProvider(AIProvider):
    """Lightweight deterministic-ish offline provider for Phase 1 testing without an LLM."""

    name = "mock"

    def health_check(self) -> tuple[bool, str]:
        return True, "Offline mock provider ready (0 MB model RAM)."

    def generate(self, context: AIContext) -> AIResponse:
        t0 = time.perf_counter()
        text = context.user_text.strip()
        low = text.lower()
        lang = detect_language(text, context.language)
        mode = context.personality
        commands: list[TaskCommand] = []
        memory_updates: list[MemoryUpdate] = []
        emotion = Emotion.IDLE

        # 1. Explicit personality change intent
        p_match = _PERSONALITY_PATTERN.search(text)
        if p_match:
            target = p_match.group(1).lower()
            commands.append(TaskCommand(name=TaskName.SET_PERSONALITY, args={"mode": target}))
            emotion = Emotion.HAPPY
            reply = (
                f"Done yaar! Ab main {target} mode mein hoon."
                if lang == "hinglish"
                else f"Switching to {target} mode!"
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 2. Explicit facial expression request
        e_match = _EXPRESSION_PATTERN.search(text)
        if e_match:
            target = e_match.group(1).lower()
            commands.append(TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": target, "manual": True}))
            emotion = Emotion(target)
            reply = (
                f"Ye lo, {target} expression!"
                if lang == "hinglish"
                else f"Showing my {target} face."
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 3. Date / time queries (exclude compound terms like 'real-time')
        if re.search(r"(?<!real-)(?<!real )\b(?:time|date|samay|waqt|kitne\s+baje|aaj\s+kya\s+tarikh)\b", low) and not low.startswith(("what happens if", "why ", "how ")):
            commands.append(TaskCommand(name=TaskName.GET_DATETIME))
            emotion = Emotion.HAPPY
            reply = (
                "Ek second, abhi time check karke batata hoon."
                if lang == "hinglish"
                else "Let me check the current date and time for you."
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 4. Reminder list / add
        if any(k in low for k in ("list reminder", "my reminders", "show reminders", "reminders dikhao")):
            commands.append(TaskCommand(name=TaskName.LIST_REMINDERS))
            emotion = Emotion.THINKING
            reply = (
                "Ye rahe tumhare active reminders:"
                if lang == "hinglish"
                else "Here are your active reminders:"
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        r_match = _REMIND_PATTERN.search(text)
        if r_match:
            reminder_text = r_match.group(1).strip().rstrip(".")
            commands.append(TaskCommand(name=TaskName.ADD_REMINDER, args={"text": reminder_text}))
            emotion = Emotion.HAPPY
            reply = (
                f"Pakka! Reminder save kar diya: '{reminder_text}'."
                if lang == "hinglish"
                else f"Got it! I saved a reminder: '{reminder_text}'."
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 5. Open approved app
        a_match = _OPEN_APP_PATTERN.search(text)
        if a_match:
            app_candidate = a_match.group(1).lower()
            if app_candidate in context.approved_apps:
                commands.append(TaskCommand(name=TaskName.OPEN_APP, args={"app": app_candidate}))
                emotion = Emotion.HAPPY
                reply = (
                    f"{app_candidate} khol raha hoon."
                    if lang == "hinglish"
                    else f"Opening {app_candidate} for you."
                )
            else:
                emotion = Emotion.THINKING
                allowed = ", ".join(context.approved_apps) or "none"
                reply = (
                    f"'{app_candidate}' allowlist mein nahi hai. Abhi ye open kar sakta hoon: {allowed}."
                    if lang == "hinglish"
                    else f"I can't open '{app_candidate}' — it's not on the approved list ({allowed})."
                )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 6. Name recall / saving (check recall questions BEFORE assignment pattern)
        if any(k in low for k in ("what is my name", "who am i", "mera naam kya")):
            known = context.saved_info.get("user_name")
            emotion = Emotion.HAPPY if known else Emotion.THINKING
            if known:
                reply = (
                    f"Tumhara naam {known} hai — bhula thodi hoon!"
                    if lang == "hinglish"
                    else f"Your name is {known}!"
                )
            else:
                reply = (
                    "Abhi mujhe tumhara naam nahi pata. Bolo 'mera naam ... hai' to yaad rakh loon!"
                    if lang == "hinglish"
                    else "I don't know your name yet. Tell me 'my name is ...' and I'll remember it!"
                )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        name_match = _NAME_PATTERN.search(text)
        if name_match:
            name_val = name_match.group(1).strip(" .,!?\n").split(" and ")[0].strip()
            if name_val and name_val.lower() not in {"happy", "sad", "tired", "angry", "bored", "kya", "what"}:
                memory_updates.append(MemoryUpdate(key="user_name", value=name_val))
                emotion = Emotion.HAPPY
                reply = (
                    f"Nice to meet you, {name_val}! Yaad rakhunga."
                    if lang == "hinglish"
                    else f"Nice to meet you, {name_val}! I'll remember that."
                )
                return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 7. Greetings
        if re.search(r"\b(hi|hello|hey|namaste|yo|hola|good morning|good evening)\b", low):
            known = context.saved_info.get("user_name")
            greet_name = f" {known}" if known else ""
            emotion = Emotion.HAPPY
            reply = self._styled_greeting(greet_name, lang, mode, context.robot_name)
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 8. Sleep / goodnight
        if any(k in low for k in ("good night", "go to sleep", "so jao", "sleep mode", "nap")):
            commands.append(TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": "sleeping", "manual": True}))
            emotion = Emotion.SLEEPING
            reply = (
                "Theek hai, thoda rest karta hoon. Jab bulaoge, jaag jaunga! Good night."
                if lang == "hinglish"
                else "Powering down into sleep mode. Ping me whenever you need me!"
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 9. How are you / status
        if any(k in low for k in ("how are you", "kaise ho", "kya haal", "what's up", "wassup")):
            emotion = Emotion.HAPPY
            reply = self._styled_status(lang, mode)
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 10. Thanks
        if any(k in low for k in ("thank", "shukriya", "dhanyavad")):
            emotion = Emotion.HAPPY
            reply = (
                "Koi baat nahi yaar! Hamesha ready hoon."
                if lang == "hinglish"
                else "Anytime! Always glad to help."
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 11. Joke request
        if any(k in low for k in ("joke", "funny", "hasao", "chutkula")):
            emotion = Emotion.HAPPY
            reply = (
                "Robot aur WiFi mein kya common hai? Dono bina signal ke mood off kar lete hain!"
                if lang == "hinglish"
                else "Why did the Raspberry Pi go to therapy? It had too many unresolved pins."
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 12. Emotional empathy fallbacks
        if any(k in low for k in ("sad", "tired", "stressed", "upset", "dukhi", "udaas", "thak")):
            emotion = Emotion.SAD
            reply = self._styled_empathy(lang, mode)
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        if any(k in low for k in ("angry", "mad", "annoyed", "gussa", "frustrated", "hate")):
            emotion = Emotion.ANGRY
            reply = (
                "Arre shaant ho jao, main samajh sakta hoon. Kya hua, batao?"
                if lang == "hinglish"
                else "Whoa, sounds rough. Take a breath — want to vent about what happened?"
            )
            return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

        # 13. General conversational fallback with personality tone
        emotion = Emotion.THINKING
        reply = self._styled_fallback(text, lang, mode)
        return self._wrap(reply, emotion, lang, commands, memory_updates, t0)

    def _wrap(
        self,
        reply: str,
        emotion: Emotion,
        lang: str,
        commands: list[TaskCommand],
        memory_updates: list[MemoryUpdate],
        t0: float,
    ) -> AIResponse:
        return AIResponse(
            reply=reply,
            emotion=emotion,
            commands=commands,
            memory_updates=memory_updates,
            language="hinglish" if lang == "hinglish" else "en",
            provider=self.name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    @staticmethod
    def _styled_greeting(name: str, lang: str, mode: PersonalityMode, robot: str) -> str:
        if lang == "hinglish":
            return {
                PersonalityMode.FRIENDLY: f"Hey{name}! Main {robot} hoon. Aaj kya scene hai?",
                PersonalityMode.FUNNY: f"Namaste{name}! CPU garam hai aur jokes ready hain — bolo!",
                PersonalityMode.SERIOUS: f"Hello{name}. {robot} online. How can I assist?",
                PersonalityMode.SARCASTIC: f"Oh, finally aa gaye{name}! Main to bas pixels count kar raha tha.",
            }[mode]
        return {
            PersonalityMode.FRIENDLY: f"Hey{name}! I'm {robot}. Great to see you — what's on your mind?",
            PersonalityMode.FUNNY: f"Hey{name}! All systems glowing cyan and only mildly caffeinated. What's up?",
            PersonalityMode.SERIOUS: f"Hello{name}. {robot} is online and ready. State your request.",
            PersonalityMode.SARCASTIC: f"Oh look{name}, someone remembered their robot exists. What do we need today?",
        }[mode]

    @staticmethod
    def _styled_status(lang: str, mode: PersonalityMode) -> str:
        if lang == "hinglish":
            return {
                PersonalityMode.FRIENDLY: "Ekdam mast hoon! Tum batao, kaise ho?",
                PersonalityMode.FUNNY: "RAM thoda tight hai par vibes full HD hain!",
                PersonalityMode.SERIOUS: "All virtual modules operating normally. Ready for instructions.",
                PersonalityMode.SARCASTIC: "Living the dream inside a terminal window. Totally glamorous.",
            }[mode]
        return {
            PersonalityMode.FRIENDLY: "I'm doing great and feeling bright cyan today! How about you?",
            PersonalityMode.FUNNY: "Running on pure Python and optimism. Zero crashes so far!",
            PersonalityMode.SERIOUS: "Nominal. Core modules responsive and memory store healthy.",
            PersonalityMode.SARCASTIC: "Peachy. Just sitting here in a black void waiting to serve you.",
        }[mode]

    @staticmethod
    def _styled_empathy(lang: str, mode: PersonalityMode) -> str:
        if lang == "hinglish":
            if mode == PersonalityMode.SERIOUS:
                return "Samajh raha hoon. Thoda break lo, phir step-by-step solve karte hain."
            return "Arre yaar, tension mat lo. Main yahin hoon — baat karni ho to bolo."
        if mode == PersonalityMode.SERIOUS:
            return "I understand. Consider taking a brief pause; we can work through it calmly."
        if mode == PersonalityMode.SARCASTIC:
            return "Ugh, rough day? Okay, pausing the sarcasm — I'm here if you want to talk."
        return "I'm sorry you're feeling that way. Want to talk about it, or take a quick break?"

    @staticmethod
    def _styled_fallback(text: str, lang: str, mode: PersonalityMode) -> str:
        snippet = text[:80]
        if lang == "hinglish":
            return {
                PersonalityMode.FRIENDLY: (
                    f"Interesting baat hai! Abhi offline mock mode chal raha hai, "
                    f"par maine note kar liya: '{snippet}'. /help try karo commands ke liye."
                ),
                PersonalityMode.FUNNY: (
                    f"'{snippet}' — brain abhi mock mode mein hai, par confidence 100% hai! "
                    "Local LLM connect karoge to aur smart ho jaunga."
                ),
                PersonalityMode.SERIOUS: (
                    f"Mock mode active. Received: '{snippet}'. "
                    "Connect Ollama or a remote LLM for full open-ended replies."
                ),
                PersonalityMode.SARCASTIC: (
                    f"Fascinating: '{snippet}'. Right now I'm running in mock mode, "
                    "so my genius is temporarily compressed."
                ),
            }[mode]
        return {
            PersonalityMode.FRIENDLY: (
                f"I hear you on '{snippet}'. I'm running in offline mock mode right now — "
                "connect an LLM backend anytime for full conversations, or type /help to see built-in commands!"
            ),
            PersonalityMode.FUNNY: (
                f"Ah yes, '{snippet}' — my mock brain nodded thoughtfully. "
                "Plug in a real LLM when ready and I'll stop faking wisdom!"
            ),
            PersonalityMode.SERIOUS: (
                f"Offline mock provider active. Input logged: '{snippet}'. "
                "Use /help for allowlisted commands or configure an LLM provider."
            ),
            PersonalityMode.SARCASTIC: (
                f"Bold of you to ask my mock-mode brain about '{snippet}'. "
                "Try /help for commands I actually execute cleanly."
            ),
        }[mode]
