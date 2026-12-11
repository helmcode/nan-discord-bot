"""Forward new support threads to the support-triage service.

The service posts the Slack message and runs the triage agent; the bot only
sends the event. Disabled (a no-op) when ``SUPPORT_TRIAGE_URL`` is unset, so
the bot keeps working with the old Incoming Webhook if the service is not
configured (rollout and fallback).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

import httpx

from bot.config import settings
from bot.slack import SupportThreadEvent

logger = logging.getLogger(__name__)

_BACKOFF_SECONDS = (0.5, 1.0, 2.0)


class SupportTriageClient:
    def __init__(self, url: str | None = None, secret: str | None = None, timeout: float | None = None) -> None:
        self._url = (url if url is not None else settings.support_triage_url).strip().rstrip("/")
        self._secret = (secret if secret is not None else settings.support_triage_secret).strip()
        self._timeout = timeout if timeout is not None else float(settings.slack_http_timeout)
        self._client: httpx.AsyncClient | None = None

    @property
    def enabled(self) -> bool:
        return bool(self._url and self._secret)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def _payload(
        self,
        event: SupportThreadEvent,
        *,
        thread_id: int,
        channel_id: int | None,
        owner_id: int | None,
        created_at: datetime | None,
    ) -> dict:
        return {
            "source": "discord",
            "receiver": "nan-support",
            "thread_id": str(thread_id),
            "thread_url": event.thread_url,
            "channel_id": str(channel_id or ""),
            "channel_name": event.channel_name,
            "owner_id": str(owner_id) if owner_id else "",
            "author": event.author,
            "title": event.thread_name,
            "body": event.body,
            "tags": event.tags,
            "attachments": [{"filename": a.filename, "url": a.url} for a in event.attachments],
            "created_at": created_at.isoformat() if created_at else None,
        }

    async def notify(
        self,
        event: SupportThreadEvent,
        *,
        thread_id: int,
        channel_id: int | None,
        owner_id: int | None,
        created_at: datetime | None,
    ) -> bool:
        """Forward one new support thread. Returns True when the service took it."""
        if not self.enabled:
            return False
        payload = self._payload(
            event,
            thread_id=thread_id,
            channel_id=channel_id,
            owner_id=owner_id,
            created_at=created_at,
        )
        client = self._get_client()
        last_error: str | None = None
        for attempt, backoff in enumerate((*_BACKOFF_SECONDS, None)):
            try:
                resp = await client.post(
                    f"{self._url}/webhook/discord",
                    json=payload,
                    headers={"Authorization": f"Bearer {self._secret}"},
                )
            except httpx.HTTPError as e:
                last_error = type(e).__name__
            else:
                if resp.status_code < 400:
                    return True
                if resp.status_code < 500 and resp.status_code != 429:
                    logger.error("support-triage rejected the thread (HTTP %d)", resp.status_code)
                    return False
                last_error = f"HTTP {resp.status_code}"
            if backoff is None:
                break
            logger.warning("support-triage attempt %d failed (%s), retrying", attempt + 1, last_error)
            await asyncio.sleep(backoff)
        logger.error("support-triage failed after %d attempts: %s", len(_BACKOFF_SECONDS) + 1, last_error)
        return False
