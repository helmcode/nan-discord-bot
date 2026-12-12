"""The support-triage settings must be all-or-nothing.

The client reports itself as disabled unless it has both the URL and the
secret, and the bot then announces every ticket by Incoming Webhook with no
triage and no error in the logs. A missing ``SUPPORT_TRIAGE_SECRET`` stayed
invisible for a day exactly that way, so the settings refuse to load with only
half of the configuration.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from bot.config import Settings
from bot.triage import SupportTriageClient

# tests/conftest.py puts these in the environment before bot.config is imported.
REQUIRED = {"discord_token": "test-token", "discord_guild_id": 1, "litellm_api_key": "test-litellm-key"}
SECRET = "s" * 32


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Keep the real environment and any .env out of these assertions."""
    for name in ("SUPPORT_TRIAGE_URL", "SUPPORT_TRIAGE_SECRET"):
        monkeypatch.delenv(name, raising=False)
    # env_file=".env" is relative to the cwd, and tmp_path has none.
    monkeypatch.chdir(tmp_path)


def make_settings(**overrides) -> Settings:
    return Settings(**{**REQUIRED, **overrides})


def test_both_settings_enable_the_client():
    settings = make_settings(support_triage_url="http://127.0.0.1:8080", support_triage_secret=SECRET)

    assert SupportTriageClient(settings.support_triage_url, settings.support_triage_secret).enabled is True


def test_url_without_secret_is_rejected():
    with pytest.raises(ValidationError) as excinfo:
        make_settings(support_triage_url="http://127.0.0.1:8080")

    assert "SUPPORT_TRIAGE_SECRET" in str(excinfo.value)


def test_secret_without_url_is_rejected():
    with pytest.raises(ValidationError) as excinfo:
        make_settings(support_triage_secret=SECRET)

    assert "SUPPORT_TRIAGE_URL" in str(excinfo.value)


def test_blank_secret_counts_as_unset():
    with pytest.raises(ValidationError) as excinfo:
        make_settings(support_triage_url="http://127.0.0.1:8080", support_triage_secret="   ")

    assert "SUPPORT_TRIAGE_SECRET" in str(excinfo.value)


def test_neither_set_is_still_valid_webhook_only():
    settings = make_settings()

    assert settings.support_triage_url == ""
    assert settings.support_triage_secret == ""
    assert SupportTriageClient("", "").enabled is False
