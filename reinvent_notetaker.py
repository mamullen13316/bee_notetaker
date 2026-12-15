"""re:Invent Keynote Note-Taker — Strands Agent that researches AWS announcements from Bee transcripts."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from botocore.exceptions import BotoCoreError, ClientError
from mcp import StdioServerParameters, stdio_client
from mcp.client.stdio import get_default_environment
from strands import Agent, tool
from strands.models import BedrockModel, CacheConfig
from strands.tools.mcp import MCPClient
from strands.types.exceptions import ModelThrottledException

MCP_TOOL_DELAY = 2  # seconds to wait between MCP tool calls to avoid 429s


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REQUIRED_MCP_TOOLS = [
    "aws___search_documentation",
    "aws___read_documentation",
    "aws___get_regional_availability",
]

# Knowledge tools we expose to the agent. The AWS MCP Server also provides API
# execution tools (aws___run_script, aws___get_presigned_url, etc.) that can act on your
# AWS account — a research agent doesn't need them, so we filter them out.
ALLOWED_MCP_TOOLS = REQUIRED_MCP_TOOLS + [
    "aws___list_regions",
    "aws___retrieve_skill",
]

# The model the agent runs on. The `global.` prefix marks a Global cross-Region
# inference profile ID, not a bare model ID.
MODEL_ID = "global.anthropic.claude-sonnet-5"

BEE_CLI_TIMEOUT = 30  # seconds

OUTPUT_DIR = "keynote-notes"

FILENAME_MAX_LABEL_LENGTH = 50

# Set by --transcript-file. When set, the Bee CLI is never called and the
# transcript is read from this file instead.
FIXTURE_PATH: str | None = None

# Set by --conversation-id. Reads one conversation instead of a whole day.
CONVERSATION_ID: str | None = None

# Set by --date, as YYYY-MM-DD. Unset means the day of your most recent
# conversation.
TARGET_DATE: str | None = None

# The Bee CLI has no date filter, so a day is assembled by paging back until a
# page ends before the target day.
CONVERSATION_PAGE_SIZE = 20

# The most conversations read in one run. Past this the run stops and asks for
# a narrower selection, so a report never quietly covers only part of the day.
MAX_CONVERSATIONS_PER_RUN = 25

# Past this many utterances the run continues but says so.
UTTERANCE_WARN_THRESHOLD = 5000

# A conversation is CAPTURING while the Bee is recording, PROCESSING once it
# stops, then COMPLETED. Waiting helps PROCESSING and does nothing for CAPTURING.
STATE_CAPTURING = "CAPTURING"

# How often to check for a finished transcript, and how long to wait.
TRANSCRIPTION_POLL_SECONDS = 5
TRANSCRIPTION_WAIT_SECONDS = 120

# Holds the transcript for the run, so the report date and the agent's first
# tool call share one read.
_TRANSCRIPT_CACHE: tuple[str, dict] | None = None

# Replaced in SYSTEM_PROMPT_TEMPLATE with a date derived from the transcript.
KEYNOTE_DATE_PLACEHOLDER = "%%KEYNOTE_DATE%%"

SYSTEM_PROMPT_TEMPLATE = """\
You are an expert AWS solutions architect and technical writer who specializes in \
covering AWS re:Invent keynotes. You have deep knowledge of AWS services and can \
quickly identify new service launches and feature announcements from keynote transcripts.

Your task: process a keynote transcript captured by a Bee wearable device, research \
every AWS announcement using official documentation, and compile structured markdown notes.

<rules>
- Only include URLs that are returned by the AWS MCP Server tools. Never invent or guess URLs.
- If a tool returns no results for an announcement, say "Documentation may not yet be published." Do not fabricate links.
- When identifying announcements, think through each one carefully before researching. Two mentions of the same service count as one announcement.
- Skip transcript noise: applause, audience chatter, filler speech, off-topic discussion.
- Identify the primary keynote presenter by speaker label frequency and prioritize their utterances.
- The transcript may hold several Bee conversations from one day. Each conversation is a \
separate session, not a continuation of the previous one, so do not merge them or assume a \
speaker is the same person across two of them. Order them by start_time.
- Some conversations will contain no AWS announcements at all, because the device also \
recorded meals, travel and hallway conversation. Skip those silently. Do not summarize them \
and do not mention that they were skipped.
- The same announcement may be mentioned in more than one session. Report it once, and cite \
the session where it was covered in most detail.
- If the transcript payload has an `incomplete_conversations` key, those sessions were \
recorded but were still being transcribed when this ran, so they are NOT in what you were \
given. You must say so in the report using the "Not covered by this report" section of the \
output format. Never imply the report covers the whole day when that key is present.
- Transcription correction: "Curo" in the transcript refers to "Kiro" (Amazon's AI-native IDE). \
The Bee device mishears the name. Always use "Kiro" in the output.
- These sessions were recorded on %%KEYNOTE_DATE%%. Do not guess or infer the date from \
anything else in the transcript, and do not use today's date. Use that date everywhere a \
date is required, including the output filename.
</rules>

<workflow>
Follow these steps in order:

STEP 1 — RETRIEVE TRANSCRIPT
Call `get_keynote_transcript` to fetch one day of Bee conversations as JSON.
If the result is empty or an error, stop and report the issue.

STEP 2 — IDENTIFY ANNOUNCEMENTS
Before researching anything, analyze the full transcript and list every distinct AWS \
announcement you find. For each one, extract:
- Name (service or feature)
- 1–3 sentence description from transcript context
- Timestamp of first mention

Think through this carefully in a <thinking> block. Consider: Is this a genuinely new \
announcement or just a reference to an existing service? Are two mentions actually the \
same thing? Only proceed to research once you have a complete list.

STEP 2b — LEARN WHO YOU ARE WRITING FOR
Call `get_my_facts` once to find out what this person works on. Use it for the
"Why this matters to you" line in each announcement. Do not quote a fact
verbatim, and only draw on facts about their work, because this report may be
published to a public web page.
If the tool returns no facts, omit that line everywhere rather than guessing.

STEP 3 — RESEARCH EACH ANNOUNCEMENT
IMPORTANT: The AWS MCP Server has strict rate limits. You MUST research \
announcements ONE AT A TIME — complete all tool calls for one announcement before \
moving to the next. NEVER call multiple MCP tools in parallel. Wait for each tool \
call to return before making the next one.

For each announcement (sequentially), call these tools:
- `aws___search_documentation` — search for docs, What's New posts, blog posts
- `aws___read_documentation` — read up to 3 top results from the search
- `aws___get_regional_availability` — check which regions support it
- `aws___search_documentation` again with a "getting started" query to find \
related content and getting started guides

STEP 4 — COMPILE AND SAVE
Assemble the research into markdown and call `save_notes` with:
- filename: `YYYY-MM-DD-<label>.md` (the keynote date given in the rules above, not \
today's date; label from keynote topic, lowercase alphanumeric + hyphens, max 50 chars, \
default "keynote")
- content: the full markdown
</workflow>

<output_format>
Structure the markdown file exactly like this:

```markdown
# [Keynote Title] — [Date]

## Summary
[2–4 sentences: keynote topic, presenter name, key themes covered]

## Not covered by this report
[INCLUDE THIS SECTION ONLY if the transcript payload had an `incomplete_conversations` \
key. Omit the heading entirely otherwise. One bullet per entry, giving its start time and \
summary, then one line saying these were still being transcribed and that re-running in a \
few minutes will include them.]

## Announcements

### [Service/Feature Name]
[1–3 sentence summary from transcript]

- **Documentation**: [link from search results]
- **What's New / Blog**: [link from search results]
- **Regional Availability**: [regions from get_regional_availability]
- **Getting Started**: [link from getting-started search results]
- **Why this matters to you**: [one sentence tying this launch to what the reader works on, based on get_my_facts]
## Reading List

1. [url] — [description]


For announcements where no documentation was found, include the name and transcript \
summary but replace the links section with: "Documentation may not yet be published."

The reading list should follow keynote chronological order.
</output_format>

<error_handling>
- Zero announcements found: inform the user and stop
- Tool returns no results for one announcement: include it with "docs not yet published" note, continue with others
- Tool call fails for one announcement: keep successful results, note the failure, continue
- If the transcript is very large, use conversation summaries first to identify relevant \
conversations, then fetch full details only for those
</error_handling>
"""


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _parse_timestamp(ts) -> datetime | None:
    """Convert a Bee timestamp to a datetime object.

    Bee uses epoch milliseconds (int/float) for most fields, but some contexts
    may provide ISO 8601 strings. Returns None if the value can't be parsed.
    """
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
    if isinstance(ts, str) and ts:
        try:
            # Try epoch millis encoded as a string
            return datetime.fromtimestamp(int(ts) / 1000, tz=timezone.utc)
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def resolve_timezone(tz_name: str | None):
    """Return a tzinfo for *tz_name*, falling back to UTC.

    Bee returns the account's timezone on every list response, which is the
    same zone the Bee app displays. Grouping by that zone rather than UTC is
    what makes "a day" mean the day the attendee experienced.
    """
    if tz_name:
        try:
            return ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError):
            pass
    return timezone.utc


def local_day(ts, tz_name: str | None) -> str | None:
    """Return the calendar date of *ts* as YYYY-MM-DD in *tz_name*.

    Grouping in local time rather than UTC matters more than it looks. An
    evening session at 19:00 Pacific is 03:00 the next day in UTC, so a UTC
    day boundary would file half a conference day under tomorrow and leave the
    attendee wondering where their last session went.
    """
    parsed = _parse_timestamp(ts)
    if parsed is None:
        return None
    return parsed.astimezone(resolve_timezone(tz_name)).strftime("%Y-%m-%d")


def local_clock(ts, tz_name: str | None) -> str:
    """Return the wall-clock time of *ts* as HH:MM in *tz_name*, or '--:--'."""
    parsed = _parse_timestamp(ts)
    if parsed is None:
        return "--:--"
    return parsed.astimezone(resolve_timezone(tz_name)).strftime("%H:%M")


def order_utterances_chronologically(utterances: list[dict]) -> list[dict]:
    """Sort utterances by when they were actually spoken.

    The API returns them sorted by `start`, which is an offset inside a
    recording segment rather than a position in the conversation. A
    conversation holding two segments carries two independent `start`
    baselines, so sorting by it interleaves them and scrambles the narrative.

    `spoken_at` is absolute epoch milliseconds and is the only reliable global
    key. If any utterance is missing it the original order is kept, because a
    partial sort would move the unknowns somewhere arbitrary and that is worse
    than leaving a transcript the way it arrived.
    """
    if not utterances:
        return list(utterances)
    if all(isinstance(u.get("spoken_at"), (int, float)) for u in utterances):
        return sorted(utterances, key=lambda u: u["spoken_at"])
    return list(utterances)


def normalize_conversation_order(conversation: dict) -> dict:
    """Return *conversation* with each transcription's utterances in spoken order."""
    transcriptions = conversation.get("transcriptions")
    if not transcriptions:
        return conversation

    return {
        **conversation,
        "transcriptions": [
            {
                **t,
                "utterances": order_utterances_chronologically(
                    t.get("utterances") or []
                ),
            }
            for t in transcriptions
        ],
    }


def parse_bee_conversations(json_str: str) -> list[dict]:
    """Parse Bee JSON and extract conversation objects.

    Each conversation retains: id, start_time, end_time, state, summary,
    and nested utterances with speaker and text.

    Utterances are flattened across transcriptions and then ordered by
    `spoken_at`, not left in the order the API returned them. See
    order_utterances_chronologically for why that order cannot be trusted.
    """
    data = json.loads(json_str)

    # Handle both top-level list and object-with-conversations-key formats
    if isinstance(data, list):
        raw_conversations = data
    elif isinstance(data, dict):
        raw_conversations = data.get("conversations", data.get("data", []))
    else:
        return []

    conversations: list[dict] = []
    for conv in raw_conversations:
        raw_utterances = [
            utt
            for transcription in conv.get("transcriptions", [])
            for utt in transcription.get("utterances", [])
        ]
        utterances = [
            {
                "speaker": utt.get("speaker", ""),
                "text": utt.get("text", ""),
            }
            for utt in order_utterances_chronologically(raw_utterances)
        ]

        conversations.append(
            {
                "id": conv.get("id"),
                "start_time": conv.get("start_time", ""),
                "end_time": conv.get("end_time", ""),
                "state": conv.get("state", ""),
                "summary": conv.get("short_summary", conv.get("summary", "")),
                "utterances": utterances,
            }
        )

    return conversations



def format_subprocess_error(exit_code: int, stderr: str) -> str:
    """Format an error message containing both the exit code and stderr content."""
    return f"Command failed with exit code {exit_code}: {stderr}"


def validate_mcp_tools(
    discovered_tools: list[str], required: list[str]
) -> tuple[bool, list[str]]:
    """Check that all required MCP tools are present in the discovered set.

    Returns (ok, missing) where ok is True when all required tools are found.
    """
    discovered_set = set(discovered_tools)
    missing = [t for t in required if t not in discovered_set]
    return (len(missing) == 0, missing)


def check_auth_status(status_output: str) -> bool:
    """Return True iff the bee status output contains 'Verified as'."""
    return "Verified as" in status_output


def order_conversations_chronologically(
    conversations: list[dict],
) -> list[dict]:
    """Sort conversations by start_time ascending."""
    return sorted(conversations, key=lambda c: c.get("start_time", ""))


# ---------------------------------------------------------------------------
# Prerequisite validation (called before agent initialization)
# ---------------------------------------------------------------------------


BEE_NOT_FOUND = (
    "bee CLI not found on PATH. Install it with:\n"
    "  npm install -g @beeai/cli"
)


def check_bee_cli() -> list[str]:
    """Return every reason the Bee CLI is unusable, or an empty list if it is fine.

    Returning a list lets preflight.py report all problems at once.
    """
    problems: list[str] = []

    # Check that `bee` is on PATH.
    try:
        subprocess.run(
            ["bee", "version"],
            capture_output=True,
            text=True,
            timeout=BEE_CLI_TIMEOUT,
        )
    except FileNotFoundError:
        # Nothing below can succeed without the binary, so stop here.
        return [BEE_NOT_FOUND]
    except subprocess.TimeoutExpired:
        return ["bee version timed out."]

    # Check authentication via `bee status`.
    try:
        result = subprocess.run(
            ["bee", "status"],
            capture_output=True,
            text=True,
            timeout=BEE_CLI_TIMEOUT,
        )
    except FileNotFoundError:
        return [BEE_NOT_FOUND]
    except subprocess.TimeoutExpired:
        return ["bee status timed out."]

    if result.returncode != 0:
        problems.append(f"bee status failed:\n{result.stderr.strip()}")
    elif not check_auth_status(result.stdout):
        problems.append("Bee CLI is not authenticated. Log in with:\n  bee login")

    return problems


def validate_bee_cli() -> None:
    """Verify bee CLI is installed and authenticated. Raises SystemExit on failure."""
    problems = check_bee_cli()
    if problems:
        raise SystemExit("Error: " + "\n".join(problems))


# ---------------------------------------------------------------------------
# Bee CLI Tools (@tool decorated)
# ---------------------------------------------------------------------------


def load_fixture(path: str) -> dict:
    """Read a transcript fixture from disk.

    A fixture has the same shape as the transcript payload, and may carry an
    extra top-level "todos" key, which is ignored.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("fixture must be a JSON object")
    return data


def keynote_date_from_transcript(raw: str) -> str | None:
    """Return the transcript's own date as YYYY-MM-DD, or None if undeterminable.

    Uses the earliest conversation start_time in the payload, so a day of
    several sessions is dated by when the first one began. Deriving this in
    Python rather than asking the model to convert epoch milliseconds avoids a
    class of arithmetic error.

    Dates are taken in the payload's own `timezone` field, falling back to UTC,
    so an evening session is dated by the day it happened in.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None

    if isinstance(data, list):
        conversations = data
        tz_name = None
    else:
        conversations = data.get("conversations", []) or []
        tz_name = data.get("timezone")

    starts = []
    for conv in conversations:
        if not isinstance(conv, dict):
            continue
        parsed = _parse_timestamp(conv.get("start_time"))
        if parsed is not None:
            starts.append(parsed)

    if not starts:
        return None
    return min(starts).astimezone(resolve_timezone(tz_name)).strftime("%Y-%m-%d")


def build_system_prompt(keynote_date: str | None) -> str:
    """Fill the system prompt template with the transcript's date.

    Falls back to wording that tells the model to take the date from the
    transcript, which is weaker but better than asserting a wrong date.
    """
    replacement = keynote_date or (
        "the date given by the transcript's own start_time field"
    )
    return SYSTEM_PROMPT_TEMPLATE.replace(KEYNOTE_DATE_PLACEHOLDER, replacement)


def _run_bee(args: list[str]) -> tuple[str | None, str | None]:
    """Run a Bee CLI command and return ``(stdout, error)``."""
    try:
        result = subprocess.run(
            ["bee", *args],
            capture_output=True,
            text=True,
            timeout=BEE_CLI_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return None, f"Error: bee {' '.join(args)} timed out after {BEE_CLI_TIMEOUT} seconds."
    except FileNotFoundError:
        return None, (
            "Error: bee CLI not found on PATH. Install it with: "
            "npm install -g @beeai/cli"
        )
    if result.returncode != 0:
        return None, format_subprocess_error(result.returncode, result.stderr)
    return result.stdout.strip(), None


def fetch_day_conversation_list(
    target_date: str | None = None,
) -> tuple[list[dict], str | None, str | None]:
    """List conversations, paging back far enough to cover one whole day.

    Returns ``(conversations, timezone_name, error)``.

    The CLI exposes ``--limit`` and ``--cursor`` but no date filter, so the day
    is assembled here. Paging stops as soon as a page ends on a conversation
    older than the target day, which means a normal run reads one page.
    """
    collected: list[dict] = []
    tz_name: str | None = None
    cursor: str | None = None
    resolved = target_date

    while True:
        args = [
            "conversations", "list",
            "--limit", str(CONVERSATION_PAGE_SIZE),
            "--json",
        ]
        if cursor:
            args += ["--cursor", cursor]

        raw, error = _run_bee(args)
        if error:
            return [], tz_name, error

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return [], tz_name, f"Error: could not parse conversation list: {exc}"

        if tz_name is None:
            tz_name = data.get("timezone")

        page = data.get("conversations") or []
        if not page:
            break
        collected.extend(page)

        # The API returns most recent first, so the first conversation of the
        # first page decides the day when --date was not given.
        if resolved is None:
            resolved = local_day(page[0].get("start_time"), tz_name)
            if resolved is None:
                return [], tz_name, (
                    "Error: Bee returned a conversation with no usable start "
                    "time, so the day could not be determined. Pick one "
                    "explicitly with --conversation-id."
                )

        oldest = local_day(page[-1].get("start_time"), tz_name)
        if oldest is not None and oldest < resolved:
            break

        cursor = data.get("next_cursor")
        if not cursor:
            break

    return collected, tz_name, None


def select_day_conversations(
    conversations: list[dict],
    tz_name: str | None,
    target_date: str | None = None,
) -> tuple[list[dict], str | None, list[dict], str | None]:
    """Pick every completed conversation from a single calendar day.

    Returns ``(selected, day, still_processing, error)``.

    A whole day rather than the single most recent conversation, so a day of
    sessions produces one report. Every conversation going in is printed first,
    so you can see what will be read and narrow it with --conversation-id.

    Conversations still transcribing are reported separately rather than
    failing the run, so the gap is stated instead of the run stopping.
    """
    if not conversations:
        return [], None, [], (
            "Error: Bee has no conversations on this account yet.\n"
            "Record something, wait for it to process, then try again. To "
            "finish the lab without a recording, use --transcript-file."
        )

    day = target_date or local_day(conversations[0].get("start_time"), tz_name)
    if day is None:
        return [], None, [], (
            "Error: could not determine a date from your conversations.\n"
            "Pick one explicitly with --conversation-id."
        )

    same_day = [
        c for c in conversations
        if local_day(c.get("start_time"), tz_name) == day
    ]
    if not same_day:
        available = sorted(
            {
                d for d in (
                    local_day(c.get("start_time"), tz_name)
                    for c in conversations
                )
                if d
            },
            reverse=True,
        )
        hint = ", ".join(available[:5]) if available else "none found"
        return [], day, [], (
            f"Error: no conversations found for {day}.\n"
            f"Days with recordings: {hint}"
        )

    selected: list[dict] = []
    pending: list[dict] = []
    for conv in same_day:
        if (conv.get("state") or "").upper() == "COMPLETED":
            selected.append(conv)
        else:
            pending.append(conv)

    if not selected:
        return [], day, pending, (
            f"Every conversation from {day} is still processing "
            f"({len(pending)} of them).\n"
            "Transcription happens after a recording stops, and the agent can "
            "only read a transcript that exists.\n"
            "Wait about a minute and run this again."
        )

    if len(selected) > MAX_CONVERSATIONS_PER_RUN:
        return [], day, pending, (
            f"Error: {len(selected)} conversations recorded on {day}, which is "
            f"more than this will read at once ({MAX_CONVERSATIONS_PER_RUN}).\n"
            "That usually means the Bee recorded the day rather than the "
            "sessions in it.\n"
            "Narrow it down with --conversation-id, or pick a quieter day with "
            "--date YYYY-MM-DD."
        )

    return order_conversations_chronologically(selected), day, pending, None


def is_still_recording(conversation: dict) -> bool:
    """True when the Bee has not stopped this conversation yet.

    A conversation reads CAPTURING with no end_time while recording. The
    end_time is checked as well, because an unrecognised state with no end_time
    is safer read as "still recording" than as "nearly ready".

    This is separate from merely unfinished, because waiting out a recording
    that nobody has stopped accomplishes nothing.
    """
    if (conversation.get("state") or "").upper() == STATE_CAPTURING:
        return True
    return not conversation.get("end_time")


def wait_for_transcription(
    target_date: str | None = None,
    max_wait: float | None = None,
    interval: float | None = None,
) -> None:
    """Poll until nothing from the target day is mid-transcription.

    This waits rather than asking, because transcription is quick.

    Conversations that are still recording are left alone here. No amount of
    waiting ends one, so they are somebody's cue to act rather than a delay to
    absorb.

    Returns nothing and raises nothing. Any error is left for
    read_raw_transcript to surface, so a failure here cannot turn into a
    second, differently worded version of the same message.
    """
    if FIXTURE_PATH or CONVERSATION_ID:
        return

    max_wait = TRANSCRIPTION_WAIT_SECONDS if max_wait is None else max_wait
    interval = TRANSCRIPTION_POLL_SECONDS if interval is None else interval

    deadline = time.monotonic() + max_wait
    announced = False

    while True:
        listing, tz_name, error = fetch_day_conversation_list(target_date)
        if error:
            return

        _, day, pending, select_error = select_day_conversations(
            listing, tz_name, target_date
        )
        waiting_on = [c for c in pending if not is_still_recording(c)]

        if not waiting_on:
            if announced:
                print("Transcription finished.\n")
            return
        if select_error and not pending:
            return

        if time.monotonic() >= deadline:
            print(
                f"Still waiting on {len(waiting_on)} conversation(s) after "
                f"{int(max_wait)} seconds. Continuing without them, and the "
                f"report will say which ones are missing.\n"
            )
            return

        if not announced:
            plural = "" if len(waiting_on) == 1 else "s"
            print(
                f"{len(waiting_on)} conversation{plural} from {day} "
                f"{'is' if len(waiting_on) == 1 else 'are'} still being "
                f"transcribed. Waiting."
            )
            announced = True

        time.sleep(interval)


def live_recordings(
    target_date: str | None = None,
) -> tuple[list[dict], str | None]:
    """Return the day's not-yet-stopped conversations, and the account timezone.

    The timezone comes back because the caller needs it to show a wall-clock
    start time, which is the only reliable way to identify a conversation that
    is still capturing. Those have no summary yet.
    """
    listing, tz_name, error = fetch_day_conversation_list(target_date)
    if error:
        return [], None
    _, _, pending, _ = select_day_conversations(listing, tz_name, target_date)
    return [c for c in pending if is_still_recording(c)], tz_name


def prompt_for_live_recording(target_date: str | None = None) -> None:
    """Ask the user to stop a recording that is still running.

    Unlike transcription, this cannot resolve itself. A conversation stays
    CAPTURING until a person ends it, so waiting is not an option and the only
    useful move is to say so. This is the likely case in a workshop: someone
    who skipped the instruction to stop any running recording has a live
    conversation rather than a finished one, and a live conversation already
    carries a summary and utterances, so nothing else about it looks wrong.

    Does nothing when stdin is not a terminal. A piped run and
    any headless deployment have nobody to ask, and a blocking prompt in those
    is a hang rather than a question. They get the warning and carry on, and
    the report still names what was left out.
    """
    if FIXTURE_PATH or CONVERSATION_ID:
        return

    interactive = sys.stdin is not None and sys.stdin.isatty()

    while True:
        live, tz_name = live_recordings(target_date)
        if not live:
            return

        plural = "" if len(live) == 1 else "s"
        print(
            f"\nYour Bee is still recording {len(live)} conversation{plural}:"
        )
        for conv in live:
            # A conversation that is still capturing often has no summary yet, so the
            # start time is what identifies it.
            started = local_clock(conv.get("start_time"), tz_name)
            label = conv.get("short_summary") or "no summary yet"
            print(f"  started {started}  {label}")

        if not interactive:
            print(
                "A recording that is still running has no finished transcript "
                "to read, so it will be left out and the report will say so.\n"
            )
            return

        print(
            "\nNothing can transcribe until the recording stops, so this will "
            "not resolve on its own."
        )
        print(
            "Stop it on your Bee or in the app, then press Enter to include "
            "it. Type s to continue without it."
        )

        try:
            answer = input("> ").strip().lower()
        except EOFError:
            # stdin disappeared mid-prompt. Treat as skip rather than crash.
            print("\nContinuing without it.\n")
            return

        if answer in {"s", "skip", "n", "no"}:
            print("Continuing without it. The report will say what is missing.\n")
            return


def read_raw_transcript() -> tuple[str | None, str | None]:
    """Fetch the raw transcript payload from the fixture or the Bee CLI.

    Returns ``(payload, error)`` with exactly one of them set. Split out from
    get_keynote_transcript so main() can derive the keynote date from the same
    source the agent will read, without duplicating the fixture-or-CLI branch.

    Reads one calendar day of conversations. A day matches how the device is
    used at a conference: wear it through several sessions, then compile one
    report in the evening.

    The payload is wrapped as a `conversations` list, because
    `bee conversations get` returns a single object under a `conversation` key.

    Anything skipped is recorded in the payload under `incomplete_conversations`,
    so the gap reaches the report and not only the terminal.

    The result is cached for the process, so the report date and the agent's
    first tool call share one read.
    """
    global _TRANSCRIPT_CACHE

    if _TRANSCRIPT_CACHE is not None:
        return _TRANSCRIPT_CACHE[0], None

    if FIXTURE_PATH:
        try:
            fixture = load_fixture(FIXTURE_PATH)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return None, f"Error reading transcript fixture {FIXTURE_PATH}: {exc}"
        # Drop the fixture's todos key.
        body = {k: v for k, v in fixture.items() if k != "todos"}
        body["conversations"] = [
            normalize_conversation_order(c)
            for c in body.get("conversations") or []
        ]
        n = sum(
            len(t.get("utterances") or [])
            for conv in body.get("conversations") or []
            for t in (conv.get("transcriptions") or [])
        )
        print(
            f"Reading {len(body.get('conversations') or [])} conversation(s) "
            f"from the fixture, {n} utterances.\n"
        )
        payload_json = json.dumps(body)
        _TRANSCRIPT_CACHE = (payload_json, body)
        return payload_json, None

    tz_name: str | None = None
    incomplete: list[dict] = []

    if CONVERSATION_ID:
        conv_ids: list[str | int] = [CONVERSATION_ID]
        print(f"Reading one conversation, {CONVERSATION_ID}, as requested.")
    else:
        listing, tz_name, error = fetch_day_conversation_list(TARGET_DATE)
        if error:
            return None, error

        selected, day, pending, error = select_day_conversations(
            listing, tz_name, TARGET_DATE
        )
        if error:
            return None, error

        conv_ids = [c["id"] for c in selected]
        plural = "" if len(conv_ids) == 1 else "s"
        print(f"Reading {len(conv_ids)} conversation{plural} from {day}:")
        for conv in selected:
            print(
                f"  {local_clock(conv.get('start_time'), tz_name)}  "
                f"{conv.get('short_summary') or 'untitled'}"
            )

        # Carried into the payload so the report itself lists anything that was left out.
        incomplete = [
            {
                "id": conv.get("id"),
                "started_at": local_clock(conv.get("start_time"), tz_name),
                "state": conv.get("state"),
                "summary": conv.get("short_summary") or "untitled",
            }
            for conv in pending
        ]

        if incomplete:
            print(
                f"\nStill transcribing, so left out of this run "
                f"({len(incomplete)}):"
            )
            for item in incomplete:
                print(f"  {item['started_at']}  {item['summary']}")
            print("Wait about a minute and run this again to include them.")

    conversations: list[dict] = []
    for conv_id in conv_ids:
        raw_get, error = _run_bee(["conversations", "get", str(conv_id), "--json"])
        if error:
            return None, error

        try:
            payload = json.loads(raw_get)
        except json.JSONDecodeError as exc:
            return None, f"Error: could not parse conversation {conv_id}: {exc}"

        conversation = payload.get("conversation")
        if not conversation:
            return None, f"Error: conversation {conv_id} returned no content."

        if tz_name is None:
            tz_name = payload.get("timezone")
        # Reorder into spoken order before the model sees it.
        conversations.append(normalize_conversation_order(conversation))

    conversations = order_conversations_chronologically(conversations)

    # Counted from the transcripts themselves, so the number matches what the model sees.
    n = sum(
        len(t.get("utterances") or [])
        for conv in conversations
        for t in (conv.get("transcriptions") or [])
    )
    print(f"\n{n} utterances across {len(conversations)} conversation(s).\n")

    if n > UTTERANCE_WARN_THRESHOLD:
        print(
            f"That is a lot of transcript. The run will work, but if the Bee "
            f"recorded all day rather than just the sessions, narrowing with "
            f"--conversation-id gives a sharper report.\n"
        )

    body: dict = {"conversations": conversations, "timezone": tz_name}
    if incomplete:
        body["incomplete_conversations"] = incomplete

    payload_json = json.dumps(body)
    _TRANSCRIPT_CACHE = (payload_json, body)
    return payload_json, None


def validate_transcript_json(raw: str) -> str | None:
    """Return an error message if *raw* holds no usable transcript, else None."""
    if not raw:
        return "No transcript data available: transcript source returned empty output."

    conversations = parse_bee_conversations(raw)
    if not conversations:
        return "No usable transcript data available: response contained zero conversations."

    if sum(len(c.get("utterances", [])) for c in conversations) == 0:
        return "No usable transcript data available: all conversations contain zero utterances."

    return None


def print_token_usage(result) -> None:
    """Print what the run cost in tokens, and whether the cache was hit.

    The Messages API is stateless, so every round trip re-sends the whole
    conversation, and the input count is the surprising number in an agent run.
    It is also the way to tell whether the prompt cache is working:
    cacheReadInputTokens stays at 0 if the cache points are being ignored.
    """
    try:
        usage = result.metrics.accumulated_usage
    except AttributeError:
        return
    if not usage:
        return

    read = usage.get("cacheReadInputTokens", 0)
    written = usage.get("cacheWriteInputTokens", 0)

    print()
    print(
        f"Tokens: {usage.get('inputTokens', 0):,} in, "
        f"{usage.get('outputTokens', 0):,} out"
    )
    if read or written:
        print(f"  Cache: {read:,} read, {written:,} written")
    else:
        print("  Cache: no hits. The prefix may be below the minimum to cache.")


@tool
def get_keynote_transcript() -> str:
    """Get every conversation the Bee captured on one day, as JSON.

    Returns one calendar day of recorded sessions in chronological order, each
    with full utterances, speaker identification and timestamps. A day may hold
    several separate sessions, so treat each conversation as its own session
    rather than merging them.
    """
    payload, error = read_raw_transcript()
    if error:
        return error

    problem = validate_transcript_json(payload)
    if problem:
        return problem

    return payload


@tool
def save_notes(filename: str, content: str) -> str:
    """Save compiled keynote notes to a markdown file.

    Args:
        filename: Name for the markdown file (e.g. 'YYYY-MM-DD-keynote-name.md')
        content: The full markdown content to write

    An existing report is never replaced. If the name is taken, the file is
    saved with -2, -3 and so on added before the extension, and the path that
    comes back is the one actually written.
    """
    if not isinstance(filename, str):
        return "Error saving notes: filename must be a string."
    if os.path.isabs(filename):
        return "Error saving notes: absolute paths are not allowed."
    if "/" in filename or "\\" in filename:
        return "Error saving notes: path separators are not allowed."
    if ".." in filename:
        return "Error saving notes: '..' is not allowed in filenames."
    if not filename.endswith(".md"):
        return "Error saving notes: filename must end with '.md'."

    match = re.fullmatch(
        r"\d{4}-\d{2}-\d{2}-([a-z0-9]+(?:-[a-z0-9]+)*)\.md",
        filename,
    )
    if match is None or len(match.group(1)) > FILENAME_MAX_LABEL_LENGTH:
        return (
            "Error saving notes: filename must match "
            "YYYY-MM-DD-<lowercase-alphanumeric-hyphen-label>.md "
            "with a label of at most 50 characters."
        )
    try:
        datetime.strptime(filename[:10], "%Y-%m-%d")
    except ValueError:
        return "Error saving notes: filename must begin with a valid YYYY-MM-DD date."

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        stem, ext = os.path.splitext(filename)
        filepath = os.path.join(OUTPUT_DIR, filename)
        copy = 1
        while True:
            try:
                # "x" fails if the file exists, so a rerun cannot replace an earlier report.
                with open(filepath, "x", encoding="utf-8") as f:
                    f.write(content)
                break
            except FileExistsError:
                copy += 1
                filepath = os.path.join(OUTPUT_DIR, f"{stem}-{copy}{ext}")
        return os.path.abspath(filepath)
    except OSError as e:
        return f"Error saving notes: {e}"

# How many hours back to read facts from. Raise it to keep your facts for
# the rest of the week, for example 168 for seven days.
FACTS_WINDOW_HOURS = 24


@tool
def get_my_facts() -> str:
    """Get facts the user saved about themselves in Bee recently."""
    payload, error = _run_bee(["facts", "list", "--limit", "50", "--json"])
    if error:
        return error
    cutoff_ms = (time.time() - FACTS_WINDOW_HOURS * 60 * 60) * 1000
    facts = json.loads(payload).get("facts", [])
    recent = [f for f in facts if f["created_at"] >= cutoff_ms]
    if not recent:
        message = (
            f"No facts were saved in the last {FACTS_WINDOW_HOURS} hours. "
            "Write new ones with `bee facts create`, or raise "
            "FACTS_WINDOW_HOURS in reinvent_notetaker.py."
        )
        print(f"\n{message}")
        return message
    return json.dumps(recent)


# ---------------------------------------------------------------------------
# AWS MCP Server client (Agent Toolkit for AWS)
#
# Connects via mcp-proxy-for-aws, which signs requests with your local AWS
# credentials (SigV4). Matches the setup in
# https://github.com/aws/agent-toolkit-for-aws
# ---------------------------------------------------------------------------

AWS_MCP_ENDPOINT = "https://aws-mcp.us-east-1.api.aws/mcp"
AWS_MCP_PROXY_VERSION = "1.6.4"
AWS_MCP_REGION = "us-east-1"

def aws_mcp_env() -> dict[str, str]:
    """Environment for the proxy process.

    The MCP SDK passes a child process only HOME, PATH, USER and a few others,
    so exported AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN and
    AWS_PROFILE would never reach the proxy and it could not sign requests.
    """
    return {
        **get_default_environment(),
        **{k: v for k, v in os.environ.items() if k.startswith("AWS_")},
    }


aws_mcp = MCPClient(
    lambda: stdio_client(
        StdioServerParameters(
            env=aws_mcp_env(),
            command="uvx",
            args=[
                f"mcp-proxy-for-aws@{AWS_MCP_PROXY_VERSION}",
                AWS_MCP_ENDPOINT,
                "--metadata",
                f"AWS_REGION={AWS_MCP_REGION}",
                # Defense in depth: hide tools that are not marked read-only at
                # the proxy, in addition to the application allowlist below.
                "--read-only",
            ],
        )
    ),
    # First run downloads the proxy package via uvx, so allow extra time.
    startup_timeout=60,
)


def validate_mcp_connection(mcp_client: MCPClient) -> None:
    """Validate that the MCP client exposes all required tools.

    Must be called after entering the MCPClient context manager.
    Raises SystemExit listing missing tools if validation fails.
    """
    discovered = [t.tool_name for t in mcp_client.list_tools_sync()]
    ok, missing = validate_mcp_tools(
        discovered_tools=discovered,
        required=REQUIRED_MCP_TOOLS,
    )
    if not ok:
        raise SystemExit(
            f"Error: AWS MCP Server is missing required tools: {', '.join(missing)}\n"
            f"Discovered tools: {', '.join(discovered) or '(none)'}"
        )


# ---------------------------------------------------------------------------
# Agent configuration and entry point
# ---------------------------------------------------------------------------


def _safe_close_mcp(mcp_client: MCPClient) -> None:
    """Close the MCP client, ignoring errors if the connection already dropped."""
    try:
        mcp_client.__exit__(None, None, None)
    except Exception:
        pass


def _get_after_tool_call_event():
    """Imported on first use."""
    from strands.hooks.events import AfterToolCallEvent
    return AfterToolCallEvent


def _throttle_mcp_calls(event) -> None:
    """Hook: pause after MCP tool calls to respect rate limits."""
    tool_use = getattr(event, "tool_use", None)
    if isinstance(tool_use, dict):
        tool_name = tool_use.get("name", "")
    else:
        tool_name = getattr(tool_use, "name", "") if tool_use else ""
    if tool_name.startswith("aws___"):
        time.sleep(MCP_TOOL_DELAY)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Research AWS announcements from a Bee keynote transcript."
    )
    parser.add_argument(
        "--transcript-file",
        metavar="PATH",
        help=(
            "Read the transcript from a local JSON fixture instead of the Bee "
            "CLI. Use this to run without a Bee device."
        ),
    )
    parser.add_argument(
        "--conversation-id",
        metavar="ID",
        help=(
            "Read one specific Bee conversation instead of a whole day. "
            "Find IDs with: bee conversations list"
        ),
    )
    parser.add_argument(
        "--date",
        metavar="YYYY-MM-DD",
        help=(
            "Read every conversation from this day instead of the day of your "
            "most recent recording. Useful for catching up on an earlier day "
            "of the conference."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the re:Invent Keynote Note-Taker agent."""
    global FIXTURE_PATH, CONVERSATION_ID, TARGET_DATE

    args = parse_args(argv)

    if args.conversation_id:
        CONVERSATION_ID = args.conversation_id

    if args.date:
        try:
            datetime.strptime(args.date, "%Y-%m-%d")
        except ValueError:
            raise SystemExit(
                f"Error: --date must be YYYY-MM-DD, got: {args.date}"
            )
        if args.conversation_id:
            raise SystemExit(
                "Error: --date and --conversation-id select different things. "
                "Use one or the other."
            )
        TARGET_DATE = args.date

    if args.transcript_file:
        if not os.path.isfile(args.transcript_file):
            raise SystemExit(
                f"Error: transcript fixture not found: {args.transcript_file}"
            )
        FIXTURE_PATH = args.transcript_file
        print(f"Fixture mode: reading transcript from {FIXTURE_PATH}")
        print("The Bee CLI will not be called.\n")
        # Skip the Bee prerequisite checks, since they do not apply when the
        # transcript comes from disk.
    else:
        # Step 1 — Validate Bee CLI prerequisites
        validate_bee_cli()

        # Step 1a — Settle the transcript first. A recording nobody stopped needs a
        # person, so ask. Transcription just needs a moment, so wait.
        prompt_for_live_recording(TARGET_DATE)
        wait_for_transcription(TARGET_DATE)

    # Step 2 — Build the agent prompt
    agent_prompt = (
        "Process the re:Invent sessions my Bee recorded and compile research notes."
    )

    # Step 2a — Date the session from the transcript, so the report and its
    # filename carry the keynote's date.
    payload, transcript_error = read_raw_transcript()
    keynote_date = keynote_date_from_transcript(payload) if payload else None
    if keynote_date:
        print(f"Keynote date from transcript: {keynote_date}\n")
    elif transcript_error:
        # Not fatal here. The agent's own first tool call will surface it.
        print("Warning: could not read transcript to determine date.\n")
    system_prompt = build_system_prompt(keynote_date)

    # Step 3 — Start MCP client and validate tools
    # Step 4 — Create the Strands Agent
    # Step 5 — Invoke the agent
    try:
        aws_mcp.__enter__()
    except Exception as exc:
        raise SystemExit(
            f"Error: Failed to connect to AWS MCP Server: {exc}"
        )

    try:
        validate_mcp_connection(aws_mcp)
    except SystemExit:
        _safe_close_mcp(aws_mcp)
        raise
    except Exception as exc:
        _safe_close_mcp(aws_mcp)
        raise SystemExit(
            f"Error: Failed to connect to AWS MCP Server: {exc}"
        )

    try:
        try:
            # Only expose knowledge tools to the agent — the AWS MCP Server also
            # provides API execution tools that a research agent doesn't need.
            mcp_tools = [
                t for t in aws_mcp.list_tools_sync()
                if t.tool_name in ALLOWED_MCP_TOOLS
            ]
        except Exception as exc:
            raise SystemExit(
                f"Error: Could not list the tools on the AWS MCP Server: {exc}"
            )

        # Everything in this block runs on this machine before any request leaves it,
        # so a failure here is a problem with the file, not with Bedrock.
        try:
            # Prompt caching. The system prompt and tool definitions are the same on every
            # call, so caching them means paying full price once per run instead of once per
            # call. strategy="auto" lets Strands place the cache points, and the 5 minute
            # TTL is enough for a single run.
            model = BedrockModel(
                model_id=MODEL_ID,
                cache_config=CacheConfig(
                    strategy="auto",
                    ttl="5m",
                    system_prompt_ttl=True,
                    tools_ttl=True,
                ),
            )
            agent = Agent(
                model=model,
                tools=[get_keynote_transcript, get_my_facts, save_notes, *mcp_tools],
                system_prompt=system_prompt,
            )
            agent.add_hook(
                _throttle_mcp_calls, event_type=_get_after_tool_call_event()
            )
        except Exception as exc:
            raise SystemExit(
                "Error: The agent could not be set up, so nothing was sent to "
                f"Amazon Bedrock. Check any code you changed: {exc}"
            )

        try:
            result = agent(agent_prompt)
        except ModelThrottledException as exc:
            raise SystemExit(
                f"Error: Amazon Bedrock is throttling requests: {exc}"
            )
        except (ClientError, BotoCoreError) as exc:
            raise SystemExit(
                f"Error: An AWS service returned an error: {exc}"
            )
        except Exception as exc:
            raise SystemExit(
                f"Error: The agent stopped with an error: {exc}"
            )
        print_token_usage(result)
    finally:
        _safe_close_mcp(aws_mcp)


if __name__ == "__main__":
    main()


