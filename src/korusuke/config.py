"""Configuration manager backed by YAML files, Pydantic validation, and env overrides."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from korusuke.agent.app_discovery import DEFAULT_TRUSTED_CATEGORIES
from korusuke.agent.pc_policy import PermissionProfile
from korusuke.hardware import PerformanceMode
from korusuke.models import PersonalityMode


class RobotSettings(BaseModel):
    name: str = "Korusuke"
    default_language: Literal["auto", "en", "hi", "hinglish"] = "auto"
    idle_sleep_seconds: float = Field(default=120.0, ge=5.0)
    context_window: int = Field(default=12, ge=1, le=60)
    performance_mode: PerformanceMode = PerformanceMode.BALANCED
    hardware_profile: str = "auto"


class PersonalitySettings(BaseModel):
    mode: PersonalityMode = PersonalityMode.FRIENDLY


class EndpointSettings(BaseModel):
    base_url: str
    model: str
    api_key_env: str | None = None


class OllamaSettings(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:7b-instruct-q4_K_M"
    num_ctx: int = Field(default=4096, ge=512, le=32768)
    keep_alive: str = "5m"
    stream: bool = True


class AISettings(BaseModel):
    provider: Literal["mock", "ollama", "llamacpp", "remote", "dgx_spark", "cloud"] = "mock"
    fallback_to_mock: bool = True
    timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    max_tokens: int = Field(default=512, ge=16, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = True
    summarize_after_messages: int = Field(default=16, ge=6, le=100)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    llamacpp: EndpointSettings = Field(
        default_factory=lambda: EndpointSettings(
            base_url="http://127.0.0.1:8080/v1",
            model="local-model",
        )
    )
    remote: EndpointSettings = Field(
        default_factory=lambda: EndpointSettings(
            base_url="http://127.0.0.1:8000/v1",
            model="local-model",
            api_key_env="REMOTE_AI_API_KEY",
        )
    )
    dgx_spark: EndpointSettings = Field(
        default_factory=lambda: EndpointSettings(
            base_url="http://dgx-spark.local:8000/v1",
            model="local-model",
            api_key_env="DGX_SPARK_API_KEY",
        )
    )
    cloud: EndpointSettings = Field(
        default_factory=lambda: EndpointSettings(
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            api_key_env="CLOUD_AI_API_KEY",
        )
    )


def default_external_db_path() -> Path:
    """Default personal SQLite database location strictly OUTSIDE the Git repository."""
    if sys.platform.startswith("win"):
        base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return (base / "Korusuke" / "korusuke.db").resolve()


class MemorySettings(BaseModel):
    db_path: str = "data/korusuke.db"
    max_history_loaded: int = Field(default=50, ge=5, le=500)
    auto_summarize: bool = True


class AppLaunchSpec(BaseModel):
    windows: list[str] = Field(default_factory=list)
    linux: list[str] = Field(default_factory=list)
    darwin: list[str] = Field(default_factory=list)


class TaskSettings(BaseModel):
    approved_apps: dict[str, AppLaunchSpec] = Field(
        default_factory=lambda: {
            "notepad": AppLaunchSpec(
                windows=["notepad.exe"],
                linux=["xdg-open"],
                darwin=["open", "-a", "TextEdit"],
            ),
            "calculator": AppLaunchSpec(
                windows=["calc.exe"],
                linux=["gnome-calculator"],
                darwin=["open", "-a", "Calculator"],
            ),
            "explorer": AppLaunchSpec(
                windows=["explorer.exe"],
                linux=["xdg-open", "."],
                darwin=["open", "."],
            ),
        }
    )


class ThemeSettings(BaseModel):
    background: str = "#040608"
    panel_bg: str = "#0A0F14"
    panel_border: str = "#11303B"
    cyan: str = "#00E5FF"
    cyan_soft: str = "#007A8C"
    text_primary: str = "#E6F7FA"
    text_muted: str = "#6B8B94"
    user_bubble: str = "#0D242C"
    robot_bubble: str = "#08141A"


class UISettings(BaseModel):
    width: int = Field(default=960, ge=480)
    height: int = Field(default=660, ge=360)
    target_fps: int = Field(default=30, ge=10, le=60)
    show_chat_panel: bool = True
    show_status_bar: bool = True
    fullscreen_face_mode: bool = False
    window_title: str = "KORUSUKE — Intelligent Companion (Phase 2.0)"
    theme: ThemeSettings = Field(default_factory=ThemeSettings)


class PrivacySettings(BaseModel):
    log_conversations: bool = True
    require_consent_for_sensitive: bool = True
    secret_redaction: bool = True
    provider_memory_sharing: dict[str, bool] = Field(
        default_factory=lambda: {
            "mock": True,
            "ollama": True,
            "llamacpp": True,
            "remote": False,
            "dgx_spark": False,
            "cloud": False,
        }
    )


class MusicSettings(BaseModel):
    enabled: bool = True
    directory: str = ""  # empty = user's ~/Music folder
    volume: int = Field(default=70, ge=0, le=100)


class WebSearchSettings(BaseModel):
    enabled: bool = True
    provider: Literal["duckduckgo", "none"] = "duckduckgo"
    max_results: int = Field(default=5, ge=1, le=10)
    timeout_seconds: float = Field(default=8.0, ge=2.0, le=30.0)
    allow_open_url: bool = True


class VoiceSettings(BaseModel):
    enabled: bool = True
    stt_backend: str = "auto"  # auto | faster_whisper | winmm_ptt | null
    stt_recognizer: str = "auto"  # auto | faster_whisper | windows_speech | null
    stt_model_size: str = "small"  # tiny | base | small
    stt_device: str = "auto"  # auto | cpu | cuda
    stt_compute_type: str = "auto"  # auto | int8 | float16
    stt_language: str = "auto"  # auto | en | hi | en-US
    stt_device_index: int | None = None
    stt_muted: bool = False
    stt_sample_rate: int = Field(default=16000, ge=8000, le=48000)
    stt_max_seconds: float = Field(default=12.0, ge=1.0, le=60.0)
    stt_silence_rms: float = Field(default=0.008, ge=0.0, le=0.5)
    stt_min_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    stt_end_silence_seconds: float = Field(default=1.0, ge=0.3, le=5.0)
    vad_sensitivity: float = Field(default=0.6, ge=0.0, le=1.0)
    echo_guard_seconds: float = Field(default=0.55, ge=0.0, le=3.0)
    half_duplex_echo_guard: bool = True
    full_duplex_barge_in: bool = False
    barge_in_threshold: float = Field(default=0.032, ge=0.01, le=0.25)
    smart_endpointing: bool = True
    wake_backend: str = "auto"  # auto | grammar | openwakeword | transcript | null
    # Wake word & continuous conversation
    wake_word_enabled: bool = False
    wake_phrase: str = "hey korusuke"
    wake_sensitivity: float = Field(default=0.65, ge=0.0, le=1.0)
    wake_cooldown_seconds: float = Field(default=2.5, ge=0.5, le=30.0)
    continuous_mode: bool = False
    conversation_timeout_seconds: float = Field(default=20.0, ge=5.0, le=120.0)
    # Strict privacy defaults
    store_raw_audio: bool = False
    cloud_audio_upload: bool = False
    # TTS
    tts_backend: str = "auto"  # auto | kokoro | piper | windows_onecore | windows_sapi | null
    piper_model_path: str = ""
    kokoro_model_path: str = ""
    kokoro_voices_path: str = ""
    tts_voice: str | None = None
    tts_language: str = "auto"  # auto | en | hi | hinglish
    tts_rate: int = Field(default=0, ge=-10, le=10)
    tts_volume: int = Field(default=85, ge=0, le=100)
    tts_muted: bool = False


class AgentSettings(BaseModel):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1024, le=65535)
    token_file: str = ""
    timeout_seconds: float = Field(default=5.0, gt=0.5, le=60.0)
    max_skew_seconds: float = Field(default=60.0, ge=5.0, le=300.0)
    rate_limit_per_min: int = Field(default=60, ge=5, le=600)
    auto_start_local: bool = False
    approved_dirs: list[str] = Field(default_factory=list)
    projects: dict[str, str] = Field(default_factory=dict)
    permission_profile: PermissionProfile = PermissionProfile.STANDARD
    approved_discovered_apps: list[str] = Field(default_factory=list)
    trusted_categories: list[str] = Field(default_factory=lambda: list(DEFAULT_TRUSTED_CATEGORIES))
    portable_apps: dict[str, str] = Field(default_factory=dict)
    disabled_tools: list[str] = Field(default_factory=list)
    robot_laptop_bridge_enabled: bool = True
    lan_enabled: bool = False
    tls_cert_path: str = ""
    tls_key_path: str = ""


class CommsSettings(BaseModel):
    email_provider: Literal["offline_draft", "gmail_oauth"] = "offline_draft"
    whatsapp_provider: Literal["click_to_chat", "official_cloud_api"] = "click_to_chat"
    real_email_send_enabled: bool = False
    gmail_token_path: str = ""
    confirmation_ttl_seconds: float = Field(default=180.0, ge=30.0, le=900.0)


class ProductivitySettings(BaseModel):
    default_study_minutes: int = Field(default=45, ge=1, le=240)


class LoggingSettings(BaseModel):
    level: str = "INFO"
    log_dir: str = "logs"
    log_file: str = "korusuke.log"
    max_bytes: int = Field(default=2_097_152, ge=65_536)
    backup_count: int = Field(default=3, ge=1, le=10)


class MCPServerConfig(BaseModel):
    name: str
    transport: Literal["stdio", "http"] = "stdio"
    command: str = ""
    args: list[str] = Field(default_factory=list)
    url: str = ""
    env: dict[str, str] = Field(default_factory=dict)
    enabled: bool = False
    allowed_tools: list[str] = Field(default_factory=list)
    require_confirmation_tools: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(default=15.0, ge=2.0, le=60.0)


class MCPSettings(BaseModel):
    enabled: bool = False
    servers: list[MCPServerConfig] = Field(default_factory=list)


class AppConfig(BaseModel):
    """Top-level validated configuration object."""

    robot: RobotSettings = Field(default_factory=RobotSettings)
    personality: PersonalitySettings = Field(default_factory=PersonalitySettings)
    ai: AISettings = Field(default_factory=AISettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    tasks: TaskSettings = Field(default_factory=TaskSettings)
    music: MusicSettings = Field(default_factory=MusicSettings)
    web: WebSearchSettings = Field(default_factory=WebSearchSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    comms: CommsSettings = Field(default_factory=CommsSettings)
    productivity: ProductivitySettings = Field(default_factory=ProductivitySettings)
    ui: UISettings = Field(default_factory=UISettings)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    mcp: MCPSettings = Field(default_factory=MCPSettings)


def _load_dotenv_file(env_path: Path) -> None:
    """Minimal dependency-free .env loader that does not overwrite existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class ConfigManager:
    """Loads, validates, exposes, and safely persists Korusuke YAML configuration."""

    def __init__(self, config_path: Path | None = None, project_root: Path | None = None) -> None:
        self.project_root = (project_root or Path.cwd()).resolve()
        self.config_path = (config_path or (self.project_root / "config" / "settings.yaml")).resolve()
        self._config: AppConfig = self.load()

    @property
    def config(self) -> AppConfig:
        return self._config

    def resolve_path(self, relative_or_absolute: str | Path) -> Path:
        p = Path(relative_or_absolute)
        return p if p.is_absolute() else (self.project_root / p).resolve()

    def load(self) -> AppConfig:
        _load_dotenv_file(self.project_root / ".env")
        data: dict = {}
        if self.config_path.is_file():
            loaded = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        cfg = AppConfig.model_validate(data)
        cfg = self._apply_env_overrides(cfg)
        self._config = cfg
        return cfg

    def _apply_env_overrides(self, cfg: AppConfig) -> AppConfig:
        provider = os.getenv("KORUSUKE_AI_PROVIDER")
        if provider in {"mock", "ollama", "llamacpp", "remote", "dgx_spark", "cloud"}:
            cfg.ai.provider = provider  # type: ignore[assignment]

        if os.getenv("OLLAMA_BASE_URL"):
            cfg.ai.ollama.base_url = os.environ["OLLAMA_BASE_URL"]
        if os.getenv("OLLAMA_MODEL"):
            cfg.ai.ollama.model = os.environ["OLLAMA_MODEL"]

        if os.getenv("LLAMACPP_BASE_URL"):
            cfg.ai.llamacpp.base_url = os.environ["LLAMACPP_BASE_URL"]
        if os.getenv("LLAMACPP_MODEL"):
            cfg.ai.llamacpp.model = os.environ["LLAMACPP_MODEL"]

        if os.getenv("REMOTE_AI_BASE_URL"):
            cfg.ai.remote.base_url = os.environ["REMOTE_AI_BASE_URL"]
        if os.getenv("REMOTE_AI_MODEL"):
            cfg.ai.remote.model = os.environ["REMOTE_AI_MODEL"]

        if os.getenv("DGX_SPARK_BASE_URL"):
            cfg.ai.dgx_spark.base_url = os.environ["DGX_SPARK_BASE_URL"]
        if os.getenv("DGX_SPARK_MODEL"):
            cfg.ai.dgx_spark.model = os.environ["DGX_SPARK_MODEL"]

        if os.getenv("CLOUD_AI_BASE_URL"):
            cfg.ai.cloud.base_url = os.environ["CLOUD_AI_BASE_URL"]
        if os.getenv("CLOUD_AI_MODEL"):
            cfg.ai.cloud.model = os.environ["CLOUD_AI_MODEL"]
        return cfg

    def save(self) -> Path:
        """Persist current config to disk atomically."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._config.model_dump(mode="json")
        tmp_path = self.config_path.with_suffix(".yaml.tmp")
        tmp_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        tmp_path.replace(self.config_path)
        return self.config_path

    def update_personality(self, mode: PersonalityMode, persist: bool = True) -> None:
        self._config.personality.mode = mode
        if persist:
            self.save()

    def update_provider(self, provider: str, persist: bool = False) -> None:
        if provider not in {"mock", "ollama", "llamacpp", "remote", "dgx_spark", "cloud"}:
            raise ValueError(f"Unsupported AI provider: {provider}")
        self._config.ai.provider = provider  # type: ignore[assignment]
        if persist:
            self.save()
