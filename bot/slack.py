"""Slack notifications via Incoming Webhook."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import httpx

from bot.config import logger, settings
from bot.mrkdwn import discord_to_mrkdwn, escape_mrkdwn, slack_link, split_mrkdwn

_BACKOFF_SECONDS = (0.5, 1.0, 2.0)
_MAX_TITLE_LEN = 200
# Discord caps a message at 4000 characters (with Nitro), so this keeps every
# real message whole and only bounds what a malformed event could send.
_MAX_BODY_LEN = 4000
# Slack rejects a section block whose text is over 3000 characters.
_MAX_SECTION_LEN = 3000
# Discord allows 10 attachments per message and Slack 10 elements per context block.
_MAX_ATTACHMENTS = 10


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


@dataclass
class SupportAttachment:
    """A file attached to the message that opened a support thread."""

    filename: str
    url: str


@dataclass
class SupportThreadEvent:
    """The data needed to announce a new Discord support thread in Slack."""

    thread_name: str
    thread_url: str
    channel_name: str
    author: str
    # Discord markdown of the opening message, converted to mrkdwn for Slack.
    body: str = ""
    tags: list[str] = field(default_factory=list)
    attachments: list[SupportAttachment] = field(default_factory=list)


def build_support_thread_payload(event: SupportThreadEvent) -> dict:
    """Build the Slack Block Kit payload for a new support thread."""
    title = escape_mrkdwn(_truncate(event.thread_name, _MAX_TITLE_LEN)) or "(untitled)"
    author = escape_mrkdwn(_truncate(event.author, _MAX_TITLE_LEN)) or "unknown"
    channel = escape_mrkdwn(_truncate(event.channel_name, _MAX_TITLE_LEN))

    meta = f"Discord #{channel} · by *{author}*"
    # Backticks would close the inline code each tag is shown in.
    tags = [escape_mrkdwn(_truncate(tag.replace("`", ""), _MAX_TITLE_LEN)) for tag in event.tags]
    tags = [tag for tag in tags if tag]
    if tags:
        meta += " · " + ", ".join(f"`{tag}`" for tag in tags)

    blocks: list[dict] = [
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*<{event.thread_url}|{title}>*"},
        },
        {"type": "context", "elements": [{"type": "mrkdwn", "text": meta}]},
    ]

    body = discord_to_mrkdwn(_truncate(event.body, _MAX_BODY_LEN))
    for chunk in split_mrkdwn(body, _MAX_SECTION_LEN):
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": chunk}})

    attachments = event.attachments[:_MAX_ATTACHMENTS]
    if attachments:
        links = [slack_link(a.url, _truncate(a.filename, _MAX_TITLE_LEN) or "file") for a in attachments]
        links[0] = f":paperclip: {links[0]}"
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": link} for link in links]})

    return {
        # Fallback text for notifications and clients that cannot render blocks.
        "text": f"New support thread in Discord #{channel}: {title}",
        "blocks": blocks,
    }


class SlackNotifier:
    """Posts messages to a Slack Incoming Webhook.

    Disabled (a no-op) when ``SLACK_WEBHOOK_URL`` is unset, so the bot runs
    unchanged in environments without Slack configured.
    """

    def __init__(self, webhook_url: str | None = None, timeout: float | None = None) -> None:
        self._webhook_url = (webhook_url if webhook_url is not None else settings.slack_webhook_url).strip()
        self._timeout = timeout if timeout is not None else float(settings.slack_http_timeout)
        self._client: httpx.AsyncClient | None = None

    @property
    def enabled(self) -> bool:
        return bool(self._webhook_url)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def post(self, payload: dict) -> bool:
        """POST a payload to the webhook. Returns True when Slack accepted it."""
        if not self.enabled:
            logger.debug("Slack webhook not configured, skipping notification")
            return False

        client = self._get_client()
        last_error: str | None = None

        for attempt, backoff in enumerate((*_BACKOFF_SECONDS, None)):
            try:
                resp = await client.post(self._webhook_url, json=payload)
            except httpx.HTTPError as e:
                last_error = type(e).__name__
            else:
                if resp.status_code < 400:
                    return True
                # 4xx means a bad payload or a revoked webhook: retrying cannot help.
                if resp.status_code < 500 and resp.status_code != 429:
                    logger.error("Slack webhook rejected the message (HTTP %d)", resp.status_code)
                    return False
                last_error = f"HTTP {resp.status_code}"

            if backoff is None:
                break
            logger.warning("Slack webhook attempt %d failed (%s), retrying", attempt + 1, last_error)
            await asyncio.sleep(backoff)

        logger.error("Slack webhook failed after %d attempts: %s", len(_BACKOFF_SECONDS) + 1, last_error)
        return False

    async def notify_support_thread(self, event: SupportThreadEvent) -> bool:
        """Announce a new Discord support thread in Slack."""
        return await self.post(build_support_thread_payload(event))
