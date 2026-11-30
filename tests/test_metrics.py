"""Spec for the daily token leaderboard and /my-metrics.

The leaderboard must read LiteLLM's pre-aggregated daily table (the same
source the member portal uses) in a single request, attribute every derived
key (desktop `.dt-`, workspace `.ws-`, per-run `.eph-`) to its member, and
never publish a partial ranking when the source is unavailable.
"""

import asyncio
from datetime import UTC, date, datetime
from typing import Any

import pytest

from bot import metrics
from bot.config import settings
from bot.metrics import (
    MemberUsage,
    MetricsUnavailableError,
    aggregate_by_member,
    fetch_daily_activity,
    find_member,
    format_metrics_report,
    format_user_metrics_report,
    member_alias,
    member_model_breakdown,
    next_run_at,
    report_day,
)

DAY = date(2026, 11, 28)


def _key(alias: str | None, user_id: str | None, tokens: int, requests: int, cache_read: int = 0) -> dict[str, Any]:
    return {
        "metrics": {
            "total_tokens": tokens,
            "api_requests": requests,
            "cache_read_input_tokens": cache_read,
        },
        "metadata": {"key_alias": alias, "user_id": user_id},
    }


def _day(day: str, api_keys: dict[str, Any], model_groups: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "date": day,
        "metrics": {},
        "breakdown": {"api_keys": api_keys, "model_groups": model_groups or {}},
    }


def _response(*days: dict[str, Any]) -> dict[str, Any]:
    return {"results": list(days), "metadata": {"page": 1, "total_pages": 1, "has_more": False}}


# --- window -----------------------------------------------------------------


def test_report_day_is_the_previous_complete_utc_day():
    assert report_day(datetime(2026, 11, 29, 0, 0, 1, tzinfo=UTC)) == DAY
    assert report_day(datetime(2026, 11, 29, 23, 59, tzinfo=UTC)) == DAY


def test_next_run_is_today_when_the_hour_has_not_passed():
    now = datetime(2026, 11, 29, 6, 30, tzinfo=UTC)
    assert next_run_at(now, 7) == datetime(2026, 11, 29, 7, 0, tzinfo=UTC)


def test_next_run_is_tomorrow_once_the_hour_has_passed():
    now = datetime(2026, 11, 29, 7, 0, 40, tzinfo=UTC)
    assert next_run_at(now, 7) == datetime(2026, 11, 30, 7, 0, tzinfo=UTC)


def test_next_run_does_not_drift_after_a_slow_report():
    # The old scheduler slept a flat 86400s after each report, so every run
    # landed later by the report's own duration (22:00 crept to 22:57).
    after_slow_run = datetime(2026, 11, 29, 7, 3, 12, tzinfo=UTC)
    assert next_run_at(after_slow_run, 7) == datetime(2026, 11, 30, 7, 0, tzinfo=UTC)


# --- member attribution -----------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("monti96", "monti96"),
        ("monti96.dt-1a2b3c4d", "monti96"),
        ("monti96.ws-deadbeef", "monti96"),
        ("monti96.eph-0123abcd", "monti96"),
        ("Monti96.DT-1A2B3C4D", "Monti96"),
        ("pablobarcos.", "pablobarcos."),
        ("rcasari.inswitch", "rcasari.inswitch"),
        ("bob.dt-123", "bob.dt-123"),  # not a derived suffix: 8 hex required
    ],
)
def test_member_alias_strips_only_platform_derived_suffixes(alias, expected):
    assert member_alias(alias) == expected


def test_derived_keys_are_summed_into_their_member():
    resp = _response(
        _day(
            "2026-11-28",
            {
                "h1": _key("monti96", "uuid-monti", 100_000_000, 400, cache_read=60_000_000),
                "h2": _key("monti96.dt-1a2b3c4d", "uuid-monti", 400_000_000, 2_000, cache_read=300_000_000),
                "h3": _key("monti96.ws-deadbeef", "uuid-monti", 47_900_000, 100),
                "h4": _key("gaut13r", "uuid-gaut", 30_000_000, 300),
            },
        )
    )

    members = aggregate_by_member(resp)

    assert [m.alias for m in members] == ["monti96", "gaut13r"]
    monti = members[0]
    assert monti.total_tokens == 547_900_000
    assert monti.requests == 2_500
    assert monti.cache_read_tokens == 360_000_000


def test_member_with_keys_under_both_id_anchors_is_one_row():
    # Older members keep their main key anchored to their Discord id while
    # newer derived keys are anchored to their account uuid.
    resp = _response(
        _day(
            "2026-11-28",
            {
                "h1": _key("bob", "123456789012345678", 10, 1),
                "h2": _key("bob.dt-1a2b3c4d", "uuid-bob", 30, 3),
            },
        )
    )

    (bob,) = aggregate_by_member(resp)

    assert (bob.alias, bob.total_tokens, bob.requests) == ("bob", 40, 4)
    assert bob.user_ids == {"123456789012345678", "uuid-bob"}


def test_unaliased_keys_of_different_owners_stay_separate():
    resp = _response(
        _day(
            "2026-11-28",
            {
                "h1": _key(None, "uuid-a", 10, 1),
                "h2": _key(None, "uuid-b", 20, 1),
            },
        )
    )

    members = aggregate_by_member(resp)

    assert [(m.user_ids, m.total_tokens) for m in members] == [({"uuid-b"}, 20), ({"uuid-a"}, 10)]


def test_distinct_main_aliases_under_one_owner_stay_separate():
    # Keys created by hand in the LiteLLM UI all carry the creating admin's
    # user_id: they are different people and must not be merged.
    resp = _response(
        _day(
            "2026-11-28",
            {
                "h1": _key("alice", "uuid-admin", 10, 1),
                "h2": _key("bob", "uuid-admin", 20, 2),
                "h3": _key("bob.dt-1a2b3c4d", "uuid-admin", 5, 1),
            },
        )
    )

    members = {m.alias: m for m in aggregate_by_member(resp)}

    assert set(members) == {"alice", "bob"}
    assert members["alice"].total_tokens == 10
    assert members["bob"].total_tokens == 25
    assert find_member(members.values(), "bob").total_tokens == 25


def test_non_string_metadata_does_not_crash_the_report():
    resp = _response(_day("2026-11-28", {"h1": _key(12345, 678, 10, 1)}))  # type: ignore[arg-type]

    (member,) = aggregate_by_member(resp)

    assert (member.alias, member.user_ids, member.total_tokens) == ("12345", {"678"}, 10)


def test_find_member_never_matches_unattributed_usage():
    resp = _response(_day("2026-11-28", {"h1": _key(None, None, 10, 1)}))

    assert find_member(aggregate_by_member(resp), "unknown") is None


def test_aliases_cannot_break_out_of_inline_code():
    member = MemberUsage(alias="x` @everyone `x", total_tokens=1, requests=1)

    report = format_metrics_report([member], 1, DAY)

    assert report.count("`") == 2


def test_member_display_alias_prefers_the_main_key():
    resp = _response(
        _day(
            "2026-11-28",
            {
                "h1": _key("monti96.dt-1a2b3c4d", "uuid-monti", 50, 1),
                "h2": _key("monti96", "uuid-monti", 10, 1),
            },
        )
    )

    (monti,) = aggregate_by_member(resp)

    assert monti.alias == "monti96"


def test_member_with_only_a_device_key_is_shown_by_its_member_alias():
    resp = _response(_day("2026-11-28", {"h1": _key("monti96.dt-1a2b3c4d", "uuid-monti", 50, 1)}))

    (monti,) = aggregate_by_member(resp)

    assert monti.alias == "monti96"


def test_keys_without_owner_fall_back_to_their_member_alias():
    resp = _response(
        _day(
            "2026-11-28",
            {
                "h1": _key("legacy", None, 10, 1),
                "h2": _key("legacy.dt-1a2b3c4d", None, 5, 1),
                "h3": _key(None, None, 1, 1),
            },
        )
    )

    members = {m.alias: m for m in aggregate_by_member(resp)}

    assert members["legacy"].total_tokens == 15
    assert members["unknown"].total_tokens == 1


def test_usage_is_summed_across_every_day_in_the_response():
    resp = _response(
        _day("2026-11-28", {"h1": _key("monti96", "uuid-monti", 10, 1)}),
        _day("2026-11-27", {"h1": _key("monti96", "uuid-monti", 5, 2)}),
    )

    (monti,) = aggregate_by_member(resp)

    assert (monti.total_tokens, monti.requests) == (15, 3)


def test_ranking_is_sorted_by_tokens_descending():
    resp = _response(
        _day(
            "2026-11-28",
            {
                "a": _key("small", "u1", 1, 1),
                "b": _key("big", "u2", 3, 1),
                "c": _key("mid", "u3", 2, 1),
            },
        )
    )

    assert [m.alias for m in aggregate_by_member(resp)] == ["big", "mid", "small"]


def test_empty_or_malformed_response_yields_no_members():
    assert aggregate_by_member({}) == []
    assert aggregate_by_member({"results": [{"date": "2026-11-28"}]}) == []


def test_find_member_matches_the_member_alias_case_insensitively():
    resp = _response(
        _day(
            "2026-11-28",
            {
                "h1": _key("Monti96", "uuid-monti", 10, 1),
                "h2": _key("monti96.dt-1a2b3c4d", "uuid-monti", 5, 1),
            },
        )
    )
    members = aggregate_by_member(resp)

    assert find_member(members, "monti96").user_ids == {"uuid-monti"}
    assert find_member(members, "MONTI96").user_ids == {"uuid-monti"}
    assert find_member(members, "monti96.dt-1a2b3c4d") is None
    assert find_member(members, "someone") is None


def test_member_model_breakdown_only_counts_that_members_keys():
    resp = _response(
        _day(
            "2026-11-28",
            {
                "h1": _key("monti96", "uuid-monti", 30, 3),
                "h2": _key("monti96.dt-1a2b3c4d", "uuid-monti", 70, 7),
                "h3": _key("other", "uuid-other", 500, 5),
            },
            model_groups={
                "glm5.3": {
                    "metrics": {"total_tokens": 560},
                    "api_key_breakdown": {
                        "h1": _key("monti96", "uuid-monti", 30, 3),
                        "h3": _key("other", "uuid-other", 500, 5),
                    },
                },
                "qwen3.8-flash": {
                    "metrics": {"total_tokens": 70},
                    "api_key_breakdown": {"h2": _key("monti96.dt-1a2b3c4d", "uuid-monti", 70, 7)},
                },
            },
        )
    )
    (monti, _) = sorted(aggregate_by_member(resp), key=lambda m: m.alias)

    breakdown = member_model_breakdown(resp, monti)

    assert breakdown == [
        {"model": "qwen3.8-flash", "total_tokens": 70, "requests": 7},
        {"model": "glm5.3", "total_tokens": 30, "requests": 3},
    ]


# --- fetching -----------------------------------------------------------------


class _FakeResponse:
    def __init__(self, status: int, payload: Any = None, exc: Exception | None = None):
        self.status = status
        self._payload = payload
        self._exc = exc

    async def __aenter__(self):
        if self._exc is not None:
            raise self._exc
        return self

    async def __aexit__(self, *args):
        return False

    async def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeSession:
    def __init__(self, response: _FakeResponse):
        self.response = response
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers or {}))
        return self.response


@pytest.fixture
def litellm_configured(monkeypatch):
    monkeypatch.setattr(metrics.settings, "litellm_proxy_url", "http://litellm:4000/")
    monkeypatch.setattr(metrics.settings, "litellm_admin_key", "sk-admin-test")


async def test_fetch_reads_the_aggregated_endpoint_for_one_utc_day_in_a_single_request(litellm_configured):
    session = _FakeSession(_FakeResponse(200, _response()))

    await fetch_daily_activity(session, DAY)

    assert len(session.calls) == 1
    url, headers = session.calls[0]
    assert url.startswith("http://litellm:4000/user/daily/activity/aggregated?")
    assert "start_date=2026-11-28" in url
    assert "end_date=2026-11-28" in url
    assert "spend/logs" not in url
    assert headers["Authorization"] == "Bearer sk-admin-test"


@pytest.mark.parametrize(
    "response",
    [
        _FakeResponse(500, {"error": "boom"}),
        _FakeResponse(403, {"error": "forbidden"}),
        _FakeResponse(200, exc=TimeoutError()),
        _FakeResponse(200, ValueError("not json")),
        _FakeResponse(200, ["not", "an", "object"]),
        _FakeResponse(200, {"no_results": True}),
    ],
)
async def test_fetch_raises_instead_of_returning_partial_data(litellm_configured, response):
    with pytest.raises(MetricsUnavailableError):
        await fetch_daily_activity(_FakeSession(response), DAY)


async def test_fetch_raises_when_litellm_is_not_configured(monkeypatch):
    monkeypatch.setattr(metrics.settings, "litellm_admin_key", "")
    with pytest.raises(MetricsUnavailableError):
        await fetch_daily_activity(_FakeSession(_FakeResponse(200, _response())), DAY)


async def test_fetch_error_never_leaks_the_admin_key(litellm_configured):
    with pytest.raises(MetricsUnavailableError) as excinfo:
        await fetch_daily_activity(_FakeSession(_FakeResponse(500, {"error": "boom"})), DAY)
    assert "sk-admin-test" not in str(excinfo.value)


# --- publishing ---------------------------------------------------------------


class _FakeChannel:
    def __init__(self):
        self.sent: list[str] = []

    async def send(self, content: str, **kwargs):
        assert kwargs.get("allowed_mentions") is not None, "reports must disable mentions"
        assert not kwargs["allowed_mentions"].everyone
        self.sent.append(content)


class _FakeBot:
    def __init__(self, channel: _FakeChannel):
        self.channel = channel

    def get_channel(self, _channel_id: int):
        return self.channel

    async def fetch_channel(self, _channel_id: int):
        return self.channel


@pytest.fixture
def status_channel(monkeypatch, litellm_configured):
    monkeypatch.setattr(metrics.settings, "status_channel_id", "1492200908392759366")
    return _FakeChannel()


async def test_daily_report_is_not_posted_when_the_source_fails(monkeypatch, status_channel):
    async def boom(_session, _day):
        raise MetricsUnavailableError("LiteLLM returned 500")

    monkeypatch.setattr(metrics, "fetch_daily_activity", boom)

    await metrics.send_metrics_report(_FakeBot(status_channel))

    assert status_channel.sent == []


async def test_manual_report_tells_the_channel_when_the_source_fails(monkeypatch, status_channel):
    async def boom(_session, _day):
        raise MetricsUnavailableError("LiteLLM returned 500")

    monkeypatch.setattr(metrics, "fetch_daily_activity", boom)

    await metrics.send_metrics_report(_FakeBot(status_channel), announce_failure=True)

    assert len(status_channel.sent) == 1
    assert "500" not in status_channel.sent[0]


async def test_manual_report_says_when_the_day_had_no_usage(monkeypatch, status_channel):
    async def empty(_session, day):
        return _response(_day(day.isoformat(), {}))

    monkeypatch.setattr(metrics, "fetch_daily_activity", empty)

    await metrics.send_metrics_report(_FakeBot(status_channel), announce_failure=True)
    await metrics.send_metrics_report(_FakeBot(status_channel))

    assert len(status_channel.sent) == 1
    assert "No token usage recorded" in status_channel.sent[0]


async def test_daily_report_posts_the_member_ranking(monkeypatch, status_channel):
    async def ok(_session, day):
        return _response(
            _day(
                day.isoformat(),
                {
                    "h1": _key("monti96.dt-1a2b3c4d", "uuid-monti", 547_900_000, 2_500),
                    "h2": _key("gaut13r", "uuid-gaut", 30_000_000, 300),
                },
            )
        )

    monkeypatch.setattr(metrics, "fetch_daily_activity", ok)

    await metrics.send_metrics_report(_FakeBot(status_channel), now=datetime(2026, 11, 29, 7, tzinfo=UTC))

    (report,) = status_channel.sent
    assert "2026-11-28" in report
    assert report.index("monti96") < report.index("gaut13r")
    assert "547,900,000" in report
    assert ".dt-" not in report


async def test_user_report_uses_the_members_total_across_keys(monkeypatch, litellm_configured):
    async def ok(_session, day):
        return _response(
            _day(
                day.isoformat(),
                {
                    "h1": _key("monti96", "uuid-monti", 100, 1),
                    "h2": _key("monti96.dt-1a2b3c4d", "uuid-monti", 400, 4),
                },
                model_groups={
                    "glm5.3": {"api_key_breakdown": {"h1": _key("monti96", "uuid-monti", 100, 1)}},
                    "qwen3.8-flash": {"api_key_breakdown": {"h2": _key("monti96.dt-1a2b3c4d", "uuid-monti", 400, 4)}},
                },
            )
        )

    monkeypatch.setattr(metrics, "fetch_daily_activity", ok)
    channel = _FakeChannel()

    await metrics.send_user_metrics_report(None, "Monti96", channel, now=datetime(2026, 11, 29, 7, tzinfo=UTC))

    (report,) = channel.sent
    assert "Total tokens: `500`" in report
    assert "Total requests: `5`" in report
    assert "qwen3.8-flash" in report
    assert "80.0%" in report


async def test_user_report_without_usage_says_so(monkeypatch, litellm_configured):
    async def ok(_session, day):
        return _response()

    monkeypatch.setattr(metrics, "fetch_daily_activity", ok)
    channel = _FakeChannel()

    await metrics.send_user_metrics_report(None, "nobody", channel, now=datetime(2026, 11, 29, 7, tzinfo=UTC))

    (report,) = channel.sent
    assert "No usage data found for `nobody`" in report
    assert "2026-11-28" in report


async def test_user_report_on_source_failure_sends_a_generic_error(monkeypatch, litellm_configured):
    async def boom(_session, _day):
        raise MetricsUnavailableError("LiteLLM returned 500")

    monkeypatch.setattr(metrics, "fetch_daily_activity", boom)
    channel = _FakeChannel()

    await metrics.send_user_metrics_report(None, "monti96", channel)

    assert channel.sent == ["Error fetching your metrics. Please try again later."]


# --- formatting -----------------------------------------------------------------


def test_report_shows_the_day_top_ten_and_member_count():
    members = [MemberUsage(alias=f"m{i}", total_tokens=100 - i, requests=1) for i in range(12)]

    report = format_metrics_report(members[:10], len(members), DAY)

    assert "2026-11-28 (UTC)" in report
    assert "🥇 `m0`" in report
    assert "10 `m9`" in report
    assert "m10" not in report
    assert "Active members: 12" in report


def test_user_report_shows_per_model_share():
    member = MemberUsage(alias="monti96", total_tokens=200, requests=4)
    breakdown = [
        {"model": "glm5.3", "total_tokens": 150, "requests": 3},
        {"model": "qwen3.8-flash", "total_tokens": 50, "requests": 1},
    ]

    report = format_user_metrics_report(member, breakdown, DAY)

    assert "monti96" in report
    assert "2026-11-28 (UTC)" in report
    assert "`glm5.3` — 150 tokens (3 requests, 75.0%)" in report


# --- scheduler ----------------------------------------------------------------


async def test_reconnects_do_not_start_a_second_metrics_scheduler(monkeypatch):
    from bot.base import NanBot

    monkeypatch.setattr(settings, "status_channel_id", "123")
    monkeypatch.setattr(settings, "litellm_admin_key", "sk-test")
    started = 0
    gate = asyncio.Event()

    async def fake_schedule(self):
        nonlocal started
        started += 1
        await gate.wait()

    monkeypatch.setattr(NanBot, "_schedule_daily_metrics", fake_schedule)
    bot = NanBot()

    await bot.start_daily_metrics()
    await bot.start_daily_metrics()
    await asyncio.sleep(0)

    assert started == 1
    gate.set()
    await bot._metrics_task
