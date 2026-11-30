"""Daily LiteLLM token usage leaderboard and per-member metrics.

Usage is read from LiteLLM's pre-aggregated daily spend table through
``/user/daily/activity/aggregated`` — the same table the member portal reads —
in a single request. The previous implementation walked ``/spend/logs/ui`` one
request at a time in pages of 50 and, on the first failed or slow page,
silently published a ranking built from the pages it had managed to read.

The table is bucketed by UTC day, so a report covers one complete UTC day.

Usage is attributed to members, not to key aliases: a member's desktop
(``<alias>.dt-<8 hex>``), workspace (``.ws-``) and per-run (``.eph-``) keys are
summed into the member they were derived from.

A member is identified by the base alias of their keys, not by the LiteLLM
``user_id`` owner: older members still hold keys anchored to their Discord id
next to keys anchored to their account uuid, and hand-made service keys all
carry one admin's ``user_id``. Grouping by base alias is safe because LiteLLM
rejects duplicate key aliases and member handles cannot take the shape of a
derived key (handles are unique case-insensitively and cannot contain dots),
so only the platform mints ``<alias>.dt-…`` for ``<alias>`` (nan#232: free-form
alias text is never trusted beyond that).
"""

import re
import urllib.parse
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import aiohttp
import discord

from bot.config import logger, settings

AGGREGATED_ACTIVITY_PATH = "/user/daily/activity/aggregated"
REQUEST_TIMEOUT_SECONDS = 120
TOP_N = 10
UNKNOWN_ALIAS = "unknown"

# Aliases are member-chosen text: a report must never ping anyone.
_NO_MENTIONS = discord.AllowedMentions.none()

# Suffixes the platform appends to a member alias for derived keys. Mirrors
# derivedKeyAliasShape in nan-cloud-api (internal/handlers/alias.go).
_DERIVED_KEY_SUFFIX = re.compile(r"\.(dt|eph|ws)-[0-9a-f]{8}$", re.IGNORECASE)


class MetricsUnavailableError(Exception):
    """The usage source could not be read completely; nothing must be published."""


@dataclass
class MemberUsage:
    alias: str
    user_ids: set[str] = field(default_factory=set)
    total_tokens: int = 0
    requests: int = 0
    cache_read_tokens: int = 0
    key_aliases: set[str] = field(default_factory=set)
    api_keys: set[str] = field(default_factory=set)


def report_day(now: datetime | None = None) -> date:
    """The day a report covers: the last complete UTC day."""
    now = now or datetime.now(UTC)
    return now.astimezone(UTC).date() - timedelta(days=1)


def next_run_at(now: datetime, hour: int) -> datetime:
    """Next wall-clock run at ``hour``:00 UTC, strictly after ``now``.

    Computed from the clock on every iteration so the schedule never drifts by
    the time a report takes to build.
    """
    run = now.astimezone(UTC).replace(hour=hour, minute=0, second=0, microsecond=0)
    if run <= now:
        run += timedelta(days=1)
    return run


def member_alias(key_alias: str) -> str:
    """A key alias with any platform-derived key suffix removed."""
    return _DERIVED_KEY_SUFFIX.sub("", key_alias)


async def fetch_daily_activity(session: aiohttp.ClientSession, day: date) -> dict[str, Any]:
    """Fetch the aggregated LiteLLM daily activity for one UTC day.

    Raises MetricsUnavailableError on any failure, so a caller can never
    publish a partial ranking.
    """
    proxy_url = settings.litellm_proxy_url
    admin_key = settings.litellm_admin_key
    if not proxy_url or not admin_key:
        raise MetricsUnavailableError("LiteLLM proxy URL or admin key not configured")

    params = {"start_date": day.isoformat(), "end_date": day.isoformat()}
    url = proxy_url.rstrip("/") + AGGREGATED_ACTIVITY_PATH + "?" + urllib.parse.urlencode(params)
    headers = {"Authorization": "Bearer " + admin_key}

    try:
        async with session.get(
            url, headers=headers, timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
        ) as resp:
            if resp.status != 200:
                raise MetricsUnavailableError(f"LiteLLM returned status {resp.status}")
            data = await resp.json()
    except MetricsUnavailableError:
        raise
    except TimeoutError as e:
        raise MetricsUnavailableError("timed out reading LiteLLM daily activity") from e
    except Exception as e:
        raise MetricsUnavailableError(f"error reading LiteLLM daily activity: {type(e).__name__}") from e

    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise MetricsUnavailableError("unexpected LiteLLM daily activity payload")
    return data


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _iter_days(activity: dict[str, Any]) -> Iterator[dict[str, Any]]:
    results = activity.get("results")
    if isinstance(results, list):
        for day in results:
            if isinstance(day, dict):
                yield day


def _iter_api_keys(activity: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Yield (api_key hash, metrics, metadata) for every key on every day."""
    for day in _iter_days(activity):
        api_keys = _dict(_dict(day.get("breakdown")).get("api_keys"))
        for api_key, entry in api_keys.items():
            entry = _dict(entry)
            yield api_key, _dict(entry.get("metrics")), _dict(entry.get("metadata"))


def _str(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _member_group(metadata: dict[str, Any]) -> tuple[str, str | None, str | None]:
    """(group key, owner user_id, raw key alias) for one key.

    Keys group by base alias (case-insensitive), so a member's derived keys and
    keys anchored to either of their ids fold into one row, while different
    main aliases under one owner stay different people. Keys without an alias
    stay apart per owner.
    """
    user_id = _str(metadata.get("user_id"))
    key_alias = _str(metadata.get("key_alias"))
    if key_alias:
        return "alias:" + member_alias(key_alias).lower(), user_id, key_alias
    return "owner:" + (user_id or ""), user_id, None


def _display_alias(key_aliases: Iterable[str]) -> str:
    aliases = sorted(key_aliases)
    main = [a for a in aliases if member_alias(a) == a]
    if main:
        return main[0]
    if aliases:
        return member_alias(aliases[0])
    return UNKNOWN_ALIAS


def aggregate_by_member(activity: dict[str, Any]) -> list[MemberUsage]:
    """Sum every key's usage into its member, sorted by tokens descending."""
    groups: dict[str, MemberUsage] = {}
    for api_key, key_metrics, metadata in _iter_api_keys(activity):
        group, user_id, key_alias = _member_group(metadata)
        member = groups.get(group)
        if member is None:
            member = groups[group] = MemberUsage(alias=UNKNOWN_ALIAS)
        if user_id:
            member.user_ids.add(user_id)
        member.total_tokens += _int(key_metrics.get("total_tokens"))
        member.requests += _int(key_metrics.get("api_requests"))
        member.cache_read_tokens += _int(key_metrics.get("cache_read_input_tokens"))
        member.api_keys.add(api_key)
        if key_alias:
            member.key_aliases.add(key_alias)

    for member in groups.values():
        member.alias = _display_alias(member.key_aliases)

    return sorted(groups.values(), key=lambda m: (-m.total_tokens, m.alias))


def find_member(members: Iterable[MemberUsage], alias: str) -> MemberUsage | None:
    """The member whose alias matches ``alias`` (case-insensitive, like the portal).

    Keys with neither owner nor alias are never matched.
    """
    wanted = alias.lower()
    if not wanted or wanted == UNKNOWN_ALIAS:
        return None
    for member in members:
        if member.alias != UNKNOWN_ALIAS and member.alias.lower() == wanted:
            return member
    return None


def _code(text: str) -> str:
    """``text`` as inline code that cannot break out of its backticks."""
    return "`" + text.replace("`", "ˋ") + "`"


def member_model_breakdown(activity: dict[str, Any], member: MemberUsage) -> list[dict[str, Any]]:
    """Per-model totals for one member's keys, sorted by tokens descending."""
    totals: dict[str, dict[str, int]] = {}
    for day in _iter_days(activity):
        model_groups = _dict(_dict(day.get("breakdown")).get("model_groups"))
        for model, entry in model_groups.items():
            key_breakdown = _dict(_dict(entry).get("api_key_breakdown"))
            for api_key, key_entry in key_breakdown.items():
                if api_key not in member.api_keys:
                    continue
                key_metrics = _dict(_dict(key_entry).get("metrics"))
                bucket = totals.setdefault(model, {"total_tokens": 0, "requests": 0})
                bucket["total_tokens"] += _int(key_metrics.get("total_tokens"))
                bucket["requests"] += _int(key_metrics.get("api_requests"))

    result = [{"model": model, **stats} for model, stats in totals.items()]
    result.sort(key=lambda x: (-x["total_tokens"], x["model"]))
    return result


def format_metrics_report(top: list[MemberUsage], total_members: int, day: date) -> str:
    """Format the leaderboard into a Discord-friendly report string."""
    lines = [f"**📊 Token Usage — {day.isoformat()} (UTC)**\n"]

    for rank, entry in enumerate(top, 1):
        tokens = f"{entry.total_tokens:,}"
        emoji = ["🥇", "🥈", "🥉"][rank - 1] if rank <= 3 else str(rank)
        lines.append(f"{emoji} {_code(entry.alias)} — {tokens} tokens ({entry.requests:,} requests)")

    lines.append("")
    lines.append(f"Active members: {total_members}")
    return "\n".join(lines)


def format_user_metrics_report(member: MemberUsage, model_breakdown: list[dict[str, Any]], day: date) -> str:
    """Format a member's personal metrics report."""
    total_tokens = member.total_tokens
    lines = [f"**📊 {_code(member.alias)} — Token Usage — {day.isoformat()} (UTC)**\n"]
    lines.append(f"Total tokens: `{total_tokens:,}`")
    lines.append(f"Total requests: `{member.requests:,}`")

    if model_breakdown:
        lines.append("")
        lines.append("**By Model:**")
        for entry in model_breakdown:
            tokens = f"{entry['total_tokens']:,}"
            pct = (entry["total_tokens"] / total_tokens * 100) if total_tokens > 0 else 0
            lines.append(f"- {_code(entry['model'])} — {tokens} tokens ({entry['requests']:,} requests, {pct:.1f}%)")

    return "\n".join(lines)


async def _load_activity(day: date) -> dict[str, Any]:
    async with aiohttp.ClientSession() as session:
        return await fetch_daily_activity(session, day)


async def send_user_metrics_report(bot: Any, alias: str, channel: Any, now: datetime | None = None) -> None:
    """Fetch one member's metrics for the last complete UTC day and send them."""
    day = report_day(now)
    logger.info("Fetching LiteLLM daily activity for user '%s' (%s)...", alias, day.isoformat())

    try:
        activity = await _load_activity(day)
    except MetricsUnavailableError as e:
        logger.error("User metrics unavailable: %s", e)
        await channel.send("Error fetching your metrics. Please try again later.", allowed_mentions=_NO_MENTIONS)
        return

    member = find_member(aggregate_by_member(activity), alias)
    if member is None:
        await channel.send(
            f"No usage data found for {_code(alias)} on {day.isoformat()} (UTC).", allowed_mentions=_NO_MENTIONS
        )
        return

    report = format_user_metrics_report(member, member_model_breakdown(activity, member), day)
    try:
        await channel.send(report, allowed_mentions=_NO_MENTIONS)
        logger.info("User metrics report sent for '%s'", alias)
    except Exception as e:
        logger.error("Failed to send user metrics report: %s", type(e).__name__, exc_info=True)


async def _resolve_channel(bot: Any, channel_id: int) -> Any:
    channel = bot.get_channel(channel_id)
    if channel is None:
        logger.info("Channel %s not in cache, fetching from API...", channel_id)
        channel = await bot.fetch_channel(channel_id)
    return channel


async def send_metrics_report(bot: Any, *, announce_failure: bool = False, now: datetime | None = None) -> None:
    """Build the leaderboard for the last complete UTC day and post it.

    If the usage source cannot be read, nothing is posted — a partial ranking
    is worse than none. ``announce_failure`` (manual /metrics) posts a short
    notice instead so whoever asked is not left waiting.
    """
    channel_id = settings.status_channel_id_value
    if channel_id is None:
        logger.warning("Metrics status channel not configured, skipping")
        return

    day = report_day(now)
    logger.info("Fetching LiteLLM daily activity for %s...", day.isoformat())

    report: str | None = None
    try:
        activity = await _load_activity(day)
        members = aggregate_by_member(activity)
        logger.info("LiteLLM metrics: %d active members on %s", len(members), day.isoformat())
        if members:
            report = format_metrics_report(members[:TOP_N], len(members), day)
        else:
            logger.warning("No usage data returned from LiteLLM for %s", day.isoformat())
            if announce_failure:
                report = f"No token usage recorded on {day.isoformat()} (UTC)."
    except MetricsUnavailableError as e:
        logger.error("Metrics report not published: %s", e)
        if not announce_failure:
            return
        report = "Could not fetch token metrics right now. Please try again later."

    if report is None:
        return

    try:
        channel = await _resolve_channel(bot, channel_id)
        if channel is None:
            logger.error("Could not resolve channel %s", channel_id)
            return
        await channel.send(report, allowed_mentions=_NO_MENTIONS)
        logger.info("Metrics report sent to channel %s", channel_id)
    except Exception as e:
        logger.error("Failed to send metrics report: %s", type(e).__name__, exc_info=True)
