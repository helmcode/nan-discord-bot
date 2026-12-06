"""Convert Discord-flavoured markdown into Slack mrkdwn.

Discord and Slack disagree on most of their markdown: Discord bolds with
``**text**`` where Slack uses ``*text*``, Slack has no headings, underline or
masked links, and Slack ignores the language hint of a code fence and prints it
as the first line of code. Posting Discord text unchanged therefore renders
stray asterisks, ``json`` lines and raw ``[text](url)`` in Slack.

Every character of user text is escaped (``&``, ``<``, ``>``) so it can never
forge a Slack link, mention or ``<!channel>``. The only markup that reaches
Slack is the markup this module builds itself.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

# Slack mrkdwn requires these three characters to be HTML-escaped so user text
# cannot forge links or entities inside a block.
_ESCAPES = (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"))

# Placeholders keep already-converted fragments (code, links, emoji) away from
# the markdown rewriting that runs over the rest of the text. NUL never appears
# in Discord text, and it is stripped from the input to make sure of it.
_PLACEHOLDER = "\x00{}\x00"
_PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")
# Marks Slack bold while italics are rewritten, so the two cannot mix.
_BOLD = "\x01"

_CODE_BLOCK_RE = re.compile(r"```(?:([A-Za-z0-9_+#.-]+)\n)?\n?([\s\S]*?)```")
_INLINE_CODE_RE = re.compile(r"``([^\n]+?)``|`([^`\n]+)`")
_CUSTOM_EMOJI_RE = re.compile(r"<a?:(\w{1,32}):\d{1,22}>")
_TIMESTAMP_RE = re.compile(r"<t:(-?\d{1,13})(?::[tTdDfFsSR])?>")
_MASKED_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\(<?(https?://[^\s<>|()]+)>?\)")
_ANGLE_URL_RE = re.compile(r"<(https?://[^\s<>|]+)>")
_BARE_URL_RE = re.compile(r"https?://[^\s<>|\x00]+")

_QUOTE_LINE_RE = re.compile(r"^&gt; (.*)$")
_QUOTE_REST_RE = re.compile(r"^&gt;&gt;&gt; (.*)$")
_HEADING_RE = re.compile(r"^#{1,3} +(.+?) *#*$")
_SUBTEXT_RE = re.compile(r"^-# +(.+)$")
_BULLET_RE = re.compile(r"^(\s*)[-*] +(.+)$")

_BOLD_ITALIC_RE = re.compile(r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*")
_BOLD_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_ITALIC_STAR_RE = re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])")
_UNDERLINE_RE = re.compile(r"__(?=\S)(.+?)(?<=\S)__")
_STRIKE_RE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")
_SPOILER_RE = re.compile(r"\|\|(.+?)\|\|")


def escape_mrkdwn(text: str) -> str:
    """Escape user-controlled text for safe inclusion in Slack mrkdwn."""
    for char, replacement in _ESCAPES:
        text = text.replace(char, replacement)
    return text


def slack_link(url: str, label: str) -> str:
    """A Slack ``<url|label>`` link, or just the escaped label for a non-web URL."""
    if not re.fullmatch(r"https?://[^\s<>|]+", url):
        return escape_mrkdwn(label)
    return f"<{escape_mrkdwn(url)}|{escape_mrkdwn(label)}>"


def _slack_date(match: re.Match[str]) -> str:
    seconds = int(match.group(1))
    try:
        fallback = datetime.fromtimestamp(seconds, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, OSError, ValueError):
        return match.group(1)
    return f"<!date^{seconds}^{{date_short_pretty}} {{time}}|{fallback}>"


def _convert_inline(line: str) -> str:
    line = _BOLD_ITALIC_RE.sub(rf"{_BOLD}_\1_{_BOLD}", line)
    line = _BOLD_RE.sub(rf"{_BOLD}\1{_BOLD}", line)
    line = _ITALIC_STAR_RE.sub(r"_\1_", line)
    # Slack has no underline or spoilers: keep the text, drop the markup.
    line = _UNDERLINE_RE.sub(r"\1", line)
    line = _SPOILER_RE.sub(r"\1", line)
    line = _STRIKE_RE.sub(r"~\1~", line)
    return line.replace(_BOLD, "*")


def _convert_line(line: str) -> str:
    if match := _HEADING_RE.match(line):
        return f"*{_convert_inline(match.group(1)).replace('*', '')}*"
    if match := _SUBTEXT_RE.match(line):
        return _convert_inline(match.group(1))
    if match := _BULLET_RE.match(line):
        return f"{match.group(1)}• {_convert_inline(match.group(2))}"
    return _convert_inline(line)


def discord_to_mrkdwn(text: str) -> str:
    """Convert a Discord message body into escaped Slack mrkdwn."""
    fragments: list[str] = []

    def keep(fragment: str) -> str:
        fragments.append(fragment)
        return _PLACEHOLDER.format(len(fragments) - 1)

    def code_block(match: re.Match[str]) -> str:
        # Slack prints a language hint as code, so it is dropped.
        code = match.group(2).rstrip("\n")
        return keep(f"```\n{escape_mrkdwn(code)}\n```")

    def inline_code(match: re.Match[str]) -> str:
        code = match.group(1) if match.group(1) is not None else match.group(2)
        return keep(f"`{escape_mrkdwn(code.strip())}`")

    text = text.replace("\x00", "").replace(_BOLD, "").replace("\r\n", "\n")
    text = _CODE_BLOCK_RE.sub(code_block, text)
    text = _INLINE_CODE_RE.sub(inline_code, text)
    text = _CUSTOM_EMOJI_RE.sub(lambda m: keep(f":{m.group(1)}:"), text)
    text = _TIMESTAMP_RE.sub(lambda m: keep(_slack_date(m)), text)
    text = _MASKED_LINK_RE.sub(lambda m: keep(slack_link(m.group(2), m.group(1))), text)
    text = _ANGLE_URL_RE.sub(lambda m: keep(escape_mrkdwn(m.group(1))), text)
    text = _BARE_URL_RE.sub(lambda m: keep(escape_mrkdwn(m.group(0))), text)

    lines: list[str] = []
    quote_rest = False
    for line in escape_mrkdwn(text).split("\n"):
        if not quote_rest and (match := _QUOTE_REST_RE.match(line)):
            quote_rest = True
            line = match.group(1)
        elif match := _QUOTE_LINE_RE.match(line):
            lines.append(f"> {_convert_line(match.group(1))}")
            continue
        converted = _convert_line(line)
        lines.append(f"> {converted}" if quote_rest else converted)
    text = "\n".join(lines)

    # A masked link may wrap inline code, so a fragment can hold placeholders.
    while _PLACEHOLDER_RE.search(text):
        text = _PLACEHOLDER_RE.sub(lambda m: fragments[int(m.group(1))], text)
    return text.strip()


def _safe_cut(text: str, limit: int) -> int:
    """Where to cut ``text`` at most ``limit`` long without breaking a link or an entity."""
    cut = limit
    newline = text.rfind("\n", 0, cut)
    if newline > limit // 2:
        return newline
    space = text.rfind(" ", 0, cut)
    if space > limit // 2:
        cut = space
    for opener, closer in (("<", ">"), ("&", ";")):
        start = text.rfind(opener, 0, cut)
        if start > 0 and text.find(closer, start, cut) == -1:
            cut = start
    # No safe point at all (one huge link): a hard cut beats an endless loop.
    return cut if cut > 0 else limit


def split_mrkdwn(text: str, limit: int) -> list[str]:
    """Split mrkdwn into chunks of at most ``limit`` characters.

    Slack caps a section block at 3000 characters. Chunks break at line
    boundaries where possible, and a code block cut in two is closed at the end
    of one chunk and reopened at the start of the next.
    """
    fence_cost = len("\n```")
    chunks: list[str] = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        cut = _safe_cut(text, limit - fence_cost)
        chunk, text = text[:cut].rstrip("\n"), text[cut:].lstrip("\n")
        if chunk.count("```") % 2:
            chunk += "\n```"
            text = "```\n" + text
        chunks.append(chunk)
    return chunks
