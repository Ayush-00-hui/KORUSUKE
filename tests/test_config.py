"""Unit tests for ConfigManager."""

from pathlib import Path

from korusuke.config import ConfigManager
from korusuke.models import PersonalityMode


def test_config_defaults_and_save(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config" / "settings.yaml"
    cm = ConfigManager(config_path=cfg_path, project_root=tmp_path)
    assert cm.config.robot.name == "Korusuke"
    assert cm.config.ai.provider == "mock"
    assert cm.config.personality.mode == PersonalityMode.FRIENDLY

    cm.update_personality(PersonalityMode.SARCASTIC, persist=True)
    reloaded = ConfigManager(config_path=cfg_path, project_root=tmp_path)
    assert reloaded.config.personality.mode == PersonalityMode.SARCASTIC


def test_config_env_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KORUSUKE_AI_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:1b-instruct-q4_K_M")
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    assert cm.config.ai.provider == "ollama"
    assert cm.config.ai.ollama.model == "llama3.2:1b-instruct-q4_K_M"
