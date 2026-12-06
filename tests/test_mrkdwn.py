"""Tests for the Discord markdown to Slack mrkdwn conversion."""

from __future__ import annotations

import pytest

from bot.mrkdwn import discord_to_mrkdwn, slack_link, split_mrkdwn


@pytest.mark.parametrize(
    ("discord", "slack"),
    [
        ("**negrita**", "*negrita*"),
        ("*cursiva*", "_cursiva_"),
        ("_cursiva_", "_cursiva_"),
        ("***las dos***", "*_las dos_*"),
        ("~~tachado~~", "~tachado~"),
        ("__subrayado__", "subrayado"),
        ("||spoiler||", "spoiler"),
        ("2 * 3 * 4", "2 * 3 * 4"),
        ("un **par** de *cosas*", "un *par* de _cosas_"),
    ],
)
def test_converts_inline_markdown(discord, slack):
    assert discord_to_mrkdwn(discord) == slack


def test_drops_the_language_hint_of_a_code_block_and_leaves_its_content_alone():
    text = '```json\n{"a": "**no**", "b": "<x>"}\n```'
    assert discord_to_mrkdwn(text) == '```\n{"a": "**no**", "b": "&lt;x&gt;"}\n```'


def test_keeps_a_single_line_code_block():
    assert discord_to_mrkdwn("```ls -la```") == "```\nls -la\n```"


def test_leaves_inline_code_alone():
    assert discord_to_mrkdwn("usa `**kwargs` y ``__init__``") == "usa `**kwargs` y `__init__`"


def test_converts_masked_links():
    assert discord_to_mrkdwn("lee [la guía](https://example.test/guia)") == "lee <https://example.test/guia|la guía>"
    assert discord_to_mrkdwn("[guía](<https://example.test/g>)") == "<https://example.test/g|guía>"


def test_does_not_link_non_web_urls():
    assert discord_to_mrkdwn("[clic](javascript:alert(1))") == "[clic](javascript:alert(1))"


def test_unwraps_embed_suppressed_urls():
    assert discord_to_mrkdwn("<https://example.test/a?b=1&c=2>") == "https://example.test/a?b=1&amp;c=2"


def test_leaves_markdown_characters_inside_bare_urls_alone():
    url = "https://example.test/a_b_c/*x*/__y__"
    assert discord_to_mrkdwn(f"mira {url} ahora") == f"mira {url} ahora"


def test_converts_custom_emoji_and_timestamps():
    assert discord_to_mrkdwn("hola <:nan:123456789> <a:baile:987654321>") == "hola :nan: :baile:"
    assert discord_to_mrkdwn("<t:1796590778:R>") == "<!date^1796590778^{date_short_pretty} {time}|2026-12-06 20:59 UTC>"


def test_keeps_an_out_of_range_timestamp_as_text():
    assert discord_to_mrkdwn("<t:9999999999999>") == "9999999999999"


def test_converts_headings_lists_and_subtext():
    text = "# Problema\n## Pasos\n- uno\n* dos\n  - tres\n-# nota al pie"
    assert discord_to_mrkdwn(text) == "*Problema*\n*Pasos*\n• uno\n• dos\n  • tres\nnota al pie"


def test_keeps_a_trailing_hash_in_a_heading():
    assert discord_to_mrkdwn("# Problema con C#") == "*Problema con C#*"


def test_converts_quotes():
    assert discord_to_mrkdwn("> citado\nnormal") == "> citado\nnormal"
    assert discord_to_mrkdwn("antes\n>>> uno\ndos") == "antes\n> uno\n> dos"
    assert discord_to_mrkdwn(">sin espacio") == "&gt;sin espacio"


def test_keeps_line_breaks_and_blank_lines():
    assert discord_to_mrkdwn("uno\n\ndos\r\ntres") == "uno\n\ndos\ntres"


def test_escapes_text_that_could_forge_slack_markup():
    assert discord_to_mrkdwn("<!channel> <@U123|x> a & b") == "&lt;!channel&gt; &lt;@U123|x&gt; a &amp; b"
    assert discord_to_mrkdwn("[<!here>](https://example.test)") == "<https://example.test|&lt;!here&gt;>"


def test_ignores_placeholder_and_marker_characters_in_the_input():
    # A NUL-wrapped number must not be mistaken for a placeholder.
    assert discord_to_mrkdwn("a\x000\x00b\x01c") == "a0bc"


def test_masked_link_text_may_contain_inline_code():
    assert discord_to_mrkdwn("[`cmd`](https://example.test)") == "<https://example.test|`cmd`>"


def test_drops_a_link_too_long_to_fit_in_a_section():
    assert slack_link("https://example.test/" + "a" * 2000, "docs") == "docs"
    assert slack_link("https://example.test/a", "docs") == "<https://example.test/a|docs>"


def test_split_returns_short_text_unchanged():
    assert split_mrkdwn("hola", 3000) == ["hola"]
    assert split_mrkdwn("", 3000) == []


def test_split_breaks_at_line_boundaries():
    text = "\n".join("x" * 40 for _ in range(10))
    chunks = split_mrkdwn(text, 100)

    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "\n".join(chunks) == text


def test_split_closes_and_reopens_a_code_block_cut_in_two():
    text = "```\n" + "\n".join("y" * 40 for _ in range(6)) + "\n```"
    chunks = split_mrkdwn(text, 100)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 100
        assert chunk.count("```") % 2 == 0


def test_split_does_not_cut_an_entity_or_a_link_in_half():
    entity = "a" * 95 + "&amp;" + "b" * 10
    assert split_mrkdwn(entity, 100)[0] == "a" * 95

    link = "a" * 80 + "<https://example.test/xxxxxxxx|link>"
    assert split_mrkdwn(link, 100)[0] == "a" * 80


def test_split_hard_cuts_a_single_oversized_link():
    link = "<https://example.test/" + "z" * 300 + "|x>"
    chunks = split_mrkdwn(link, 100)

    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks) == link


def test_split_never_cuts_inside_a_run_of_backticks():
    text = "x" * 90 + "```\ncode\n```"
    chunks = split_mrkdwn(text, 100)

    assert chunks[0] == "x" * 90
    assert all(chunk.count("```") % 2 == 0 for chunk in chunks)


def test_split_drops_chunks_that_would_be_blank():
    text = "w" * 80 + " " + "<https://example.test/" + "z" * 200 + "|x>"
    chunks = split_mrkdwn(text, 100)

    assert all(chunk.strip() for chunk in chunks)
    assert all(len(chunk) <= 100 for chunk in chunks)
