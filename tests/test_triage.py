"""Tests for forwarding support threads to the support-triage service."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from bot.base import NanBot
from bot.config import settings
from bot.slack import SupportThreadEvent
from bot.triage import SupportTriageClient

SUPPORT_CHANNEL_ID = 111222333


@dataclass
class FakeOwner:
    display_name: str = "usuario-test"


@dataclass
class FakeParent:
    name: str = "support"


@dataclass
class FakeTag:
    name: str


@dataclass
class FakeMessage:
    content: str = "hola"

    @property
    def clean_content(self) -> str:
        return self.content

    attachments: list = field(default_factory=list)


@dataclass
class FakeThread:
    id: int = 555
    name: str = "Error al crear Qdrant"
    parent_id: int = SUPPORT_CHANNEL_ID
    owner_id: int = 42
    owner: FakeOwner | None = field(default_factory=FakeOwner)
    parent: FakeParent | None = field(default_factory=FakeParent)
    jump_url: str = "https://discord.com/channels/1/555"
    starter_message: FakeMessage | None = field(default_factory=FakeMessage)
    applied_tags: list = field(default_factory=list)

    async def fetch_message(self, message_id: int):  # noqa: ANN201
        return self.starter_message


class RecordingTriage:
    def __init__(self, enabled: bool = True, result: bool = True) -> None:
        self.enabled = enabled
        self._result = result
        self.calls: list[dict] = []

    async def notify(self, event, *, thread_id, channel_id, owner_id, created_at) -> bool:  # noqa: ANN001
        self.calls.append(
            {
                "event": event,
                "thread_id": thread_id,
                "channel_id": channel_id,
                "owner_id": owner_id,
            }
        )
        return self._result


class RecordingSlack:
    def __init__(self, enabled: bool = True, result: bool = True) -> None:
        self.enabled = enabled
        self._result = result
        self.events: list[object] = []

    async def notify_support_thread(self, event) -> bool:
        self.events.append(event)
        return self._result


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setattr(settings, "support_channel_ids", str(SUPPORT_CHANNEL_ID))
    instance = NanBot()
    instance.slack = RecordingSlack()
    instance.triage = RecordingTriage()
    return instance


async def test_forwards_to_triage_and_not_the_webhook(bot):
    thread = FakeThread()

    await bot.on_thread_create(thread)

    assert len(bot.triage.calls) == 1
    call = bot.triage.calls[0]
    assert call["thread_id"] == thread.id
    assert call["channel_id"] == thread.parent_id
    assert call["owner_id"] == thread.owner_id
    assert call["event"].thread_name == "Error al crear Qdrant"
    assert bot.slack.events == []


async def test_falls_back_to_the_webhook_when_triage_fails(bot):
    bot.triage = RecordingTriage(result=False)

    await bot.on_thread_create(FakeThread())

    assert len(bot.triage.calls) == 1
    assert len(bot.slack.events) == 1


async def test_uses_the_webhook_when_triage_is_not_configured(bot):
    bot.triage = RecordingTriage(enabled=False)

    await bot.on_thread_create(FakeThread())

    assert bot.triage.calls == []
    assert len(bot.slack.events) == 1


def test_client_is_disabled_without_url_or_secret():
    assert SupportTriageClient("", "secret").enabled is False
    assert SupportTriageClient("http://x", "").enabled is False
    assert SupportTriageClient("http://x", "secret").enabled is True


def test_payload_shape():
    client = SupportTriageClient("http://x/", "secret")
    event = SupportThreadEvent(
        thread_name="t",
        thread_url="https://discord.com/channels/1/2",
        channel_name="support",
        author="Javi",
        body="cuerpo",
        tags=["a"],
    )
    payload = client._payload(event, thread_id=2, channel_id=1, owner_id=9, created_at=None)
    assert payload["thread_id"] == "2"
    assert payload["channel_id"] == "1"
    assert payload["owner_id"] == "9"
    assert payload["title"] == "t"
    assert payload["tags"] == ["a"]
