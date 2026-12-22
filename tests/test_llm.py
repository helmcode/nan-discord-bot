"""The chat request: which model answers, and with the reasoning phase off."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from bot import llm
from bot.config import DEFAULT_DOCS_DIR, Settings
from bot.llm import LLMClient

REQUIRED = {"discord_token": "test-token", "discord_guild_id": 1, "litellm_api_key": "test-litellm-key"}
RETIRED_MODEL = "qwen3.6"


@pytest.fixture
def client(monkeypatch):
    """An LLMClient whose chat endpoint records the request it was sent."""
    client = LLMClient()
    client.requests = []

    async def create(**kwargs):
        client.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hola"))])

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    return client


def test_chat_model_defaults_to_gemma4(monkeypatch, tmp_path):
    monkeypatch.delenv("CHAT_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here

    assert Settings(**REQUIRED).chat_model == "gemma4"


def test_chat_model_is_read_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CHAT_MODEL", "some-model")
    monkeypatch.chdir(tmp_path)

    assert Settings(**REQUIRED).chat_model == "some-model"


async def test_answers_use_the_configured_model(client, monkeypatch):
    monkeypatch.setattr(llm.settings, "chat_model", "some-model")

    assert await client.answer_with_context("¿Qué es NaN?", []) == "hola"
    assert client.requests[0]["model"] == "some-model"


async def test_reasoning_is_off_so_max_tokens_is_all_answer(client):
    await client.chat([{"role": "user", "content": "hola"}])

    assert client.requests[0]["reasoning_effort"] == "none"
    assert client.requests[0]["max_tokens"] == 2048


async def test_the_system_prompt_does_not_name_the_retired_model(client):
    await client.answer_with_context("¿Qué modelos hay?", [])

    system_prompt = client.requests[0]["messages"][0]["content"]
    assert RETIRED_MODEL not in system_prompt
    assert "qwen4-35b-a3b" in system_prompt


def test_the_knowledge_base_does_not_recommend_the_retired_model():
    docs = sorted(DEFAULT_DOCS_DIR.glob("*.md"))
    assert docs

    assert [d.name for d in docs if RETIRED_MODEL in d.read_text(encoding="utf-8").lower()] == []
