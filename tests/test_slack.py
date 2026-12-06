from __future__ import annotations

import signal

import httpx
import pytest

from bot.config import _parse_channel_ids
from bot.slack import (
    SlackNotifier,
    SupportAttachment,
    SupportThreadEvent,
    build_support_thread_payload,
    escape_mrkdwn,
)

EVENT = SupportThreadEvent(
    thread_name="Bot no responde en prod",
    thread_url="https://discord.com/channels/1/2",
    channel_name="support",
    author="usuario-test",
    body="Levanté el contenedor y el health devuelve starting.",
)


def _block_text(payload: dict) -> str:
    parts = []
    for block in payload["blocks"]:
        if "text" in block:
            parts.append(block["text"]["text"])
        for element in block.get("elements", []):
            parts.append(element["text"])
    return "\n".join(parts)


def test_payload_includes_thread_link_author_and_preview():
    payload = build_support_thread_payload(EVENT)
    text = _block_text(payload)

    assert f"<{EVENT.thread_url}|{EVENT.thread_name}>" in text
    assert "usuario-test" in text
    assert "support" in text
    assert "Levanté el contenedor" in text
    # Fallback text is what Slack shows in notifications.
    assert EVENT.thread_name in payload["text"]


def test_payload_has_only_title_and_meta_without_body_or_attachments():
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="Sin cuerpo",
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="usuario-test",
        )
    )
    assert [block["type"] for block in payload["blocks"]] == ["section", "context"]


def test_payload_puts_who_and_where_right_under_the_title():
    payload = build_support_thread_payload(EVENT)
    assert [block["type"] for block in payload["blocks"]] == ["section", "context", "section"]
    assert "usuario-test" in payload["blocks"][1]["elements"][0]["text"]


def test_payload_renders_a_multiline_body_without_a_dangling_quote():
    body = 'Recibo este error con `modelo-x`:\n\n```json\n{"error": "timeout"}\n```\n\n¿Es **normal**?'
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="Error",
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="usuario-test",
            body=body,
        )
    )
    text = payload["blocks"][2]["text"]["text"]

    assert text == 'Recibo este error con `modelo-x`:\n\n```\n{"error": "timeout"}\n```\n\n¿Es *normal*?'


def test_payload_shows_forum_tags():
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="t",
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="usuario-test",
            tags=["API", "Bug`<x>"],
        )
    )
    meta = payload["blocks"][1]["elements"][0]["text"]
    assert meta.endswith("· `API`, `Bug&lt;x&gt;`")


def test_payload_links_attachments():
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="t",
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="usuario-test",
            attachments=[
                SupportAttachment("captura.png", "https://cdn.discordapp.test/a/1/captura.png?ex=1&is=2"),
                SupportAttachment("log<1>.txt", "https://cdn.discordapp.test/a/2/log.txt"),
                SupportAttachment("evil", "javascript:alert(1)"),
            ],
        )
    )
    block = payload["blocks"][-1]
    assert block["type"] == "context"
    assert [element["text"] for element in block["elements"]] == [
        ":paperclip: <https://cdn.discordapp.test/a/1/captura.png?ex=1&amp;is=2|captura.png>",
        "<https://cdn.discordapp.test/a/2/log.txt|log&lt;1&gt;.txt>",
        "evil",
    ]


def test_payload_caps_attachments_at_the_context_block_limit():
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="t",
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="usuario-test",
            attachments=[SupportAttachment(f"f{i}.png", f"https://cdn.discordapp.test/{i}.png") for i in range(15)],
        )
    )
    assert len(payload["blocks"][-1]["elements"]) == 10


def test_payload_escapes_mrkdwn_in_user_controlled_fields():
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="<https://evil.test|click me> & co",
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="<@here>",
            body="a > b & c < d",
        )
    )
    text = _block_text(payload)

    assert "<https://evil.test" not in text
    assert "&lt;https://evil.test|click me&gt; &amp; co" in text
    assert "&lt;@here&gt;" in text
    assert "a &gt; b &amp; c &lt; d" in text
    # The link the bot builds itself must survive escaping.
    assert f"<{EVENT.thread_url}|" in text


def test_payload_truncates_a_long_title():
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="t" * 500,
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="usuario-test",
        )
    )
    text = _block_text(payload)

    assert "t" * 200 not in text
    assert "…" in text


def test_payload_keeps_a_full_discord_message_split_across_sections():
    # 4000 characters is the longest message Discord allows; it must arrive whole.
    body = "\n".join(f"línea {i:04d} " + "x" * 30 for i in range(100))[:4000]
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="t",
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="usuario-test",
            body=body,
        )
    )
    sections = [block["text"]["text"] for block in payload["blocks"][2:]]

    assert len(sections) == 2
    assert all(len(section) <= 3000 for section in sections)
    assert "\n".join(sections) == body.strip()


def test_payload_bounds_a_body_longer_than_discord_allows():
    payload = build_support_thread_payload(
        SupportThreadEvent(
            thread_name="t",
            thread_url="https://discord.com/channels/1/2",
            channel_name="support",
            author="usuario-test",
            body="p " * 5000,
        )
    )
    sections = [block["text"]["text"] for block in payload["blocks"][2:]]

    assert sum(len(section) for section in sections) <= 4000
    assert sections[-1].endswith("…")


def test_escape_mrkdwn_escapes_ampersand_before_angle_brackets():
    assert escape_mrkdwn("<a>") == "&lt;a&gt;"


async def test_notifier_is_disabled_without_a_webhook_url():
    notifier = SlackNotifier(webhook_url="")
    assert notifier.enabled is False
    assert await notifier.notify_support_thread(EVENT) is False


async def test_notifier_posts_the_payload_to_the_webhook(monkeypatch):
    sent: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        sent.append(__import__("json").loads(request.content))
        return httpx.Response(200, text="ok")

    notifier = SlackNotifier(webhook_url="https://hooks.slack.test/services/T/B/X")
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    assert await notifier.notify_support_thread(EVENT) is True
    assert len(sent) == 1
    assert sent[0]["blocks"]
    await notifier.close()


async def test_notifier_does_not_retry_on_client_error():
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, text="no_service")

    notifier = SlackNotifier(webhook_url="https://hooks.slack.test/services/T/B/X")
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    assert await notifier.notify_support_thread(EVENT) is False
    assert calls == 1
    await notifier.close()


async def test_notifier_retries_on_server_error_then_succeeds(monkeypatch):
    monkeypatch.setattr("bot.slack._BACKOFF_SECONDS", (0, 0, 0))
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(503)
        return httpx.Response(200, text="ok")

    notifier = SlackNotifier(webhook_url="https://hooks.slack.test/services/T/B/X")
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    assert await notifier.notify_support_thread(EVENT) is True
    assert calls == 3
    await notifier.close()


async def test_notifier_gives_up_after_exhausting_retries(monkeypatch):
    monkeypatch.setattr("bot.slack._BACKOFF_SECONDS", (0, 0, 0))
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("boom", request=request)

    notifier = SlackNotifier(webhook_url="https://hooks.slack.test/services/T/B/X")
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    assert await notifier.notify_support_thread(EVENT) is False
    assert calls == 4
    await notifier.close()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", set()),
        ("123", {123}),
        (" 123 , 456 ", {123, 456}),
        ("123,,456", {123, 456}),
        ("123,abc,456", {123, 456}),
        ("1" * 22, set()),
    ],
)
def test_parse_channel_ids(raw, expected):
    assert _parse_channel_ids(raw) == expected


def test_httpx_request_logging_cannot_leak_the_webhook_secret(caplog):
    """The webhook secret lives in the URL path, so httpx must not log requests."""
    import logging

    import bot.config  # noqa: F401  (importing configures logging)

    assert logging.getLogger("httpx").level >= logging.WARNING


ADVERSARIAL_BODIES = [
    # An unclosed fence followed by a link that escaping blows past a section.
    "```\n[x](https://example.test/?" + "&amp;" * 380 + ")",
    "w" * 1600 + " " + "[x](https://example.test/?" + "&amp;" * 160 + ")",
    "x" * 2994 + "```\ncode\n```" + "y" * 500,
    "&" * 4000,
    "<" * 4000,
    "```" * 1333,
    "`" * 4000,
    "\n" * 4000,
    " " * 3999 + "x",
    "> " * 2000,
    ">>> " + "a\n" * 1998,
    "[a](https://example.test/" + "b" * 3900 + ")",
    "```\n" + "&lt;" * 990,
    "\n".join("```" if i % 7 == 0 else "&" * 50 for i in range(80)),
    "**" * 2000,
    "<t:1796590778:R> " * 230,
]


@pytest.mark.parametrize("body", ADVERSARIAL_BODIES)
def test_payload_stays_valid_for_adversarial_bodies(body):
    def hang(_signum, _frame):
        raise TimeoutError("building the payload did not finish")

    previous = signal.signal(signal.SIGALRM, hang)
    signal.alarm(5)
    try:
        payload = build_support_thread_payload(
            SupportThreadEvent(
                thread_name="t",
                thread_url="https://discord.com/channels/1/2",
                channel_name="support",
                author="usuario-test",
                body=body,
            )
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    assert len(payload["blocks"]) <= 50
    for block in payload["blocks"]:
        texts = [block["text"]["text"]] if "text" in block else [e["text"] for e in block["elements"]]
        for text in texts:
            assert text.strip()
            assert len(text) <= 3000
