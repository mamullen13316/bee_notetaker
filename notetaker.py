"""Note-Taker — Strands Agent that turns Bee transcripts into key points and action items.

Runs on Amazon Bedrock by default, or on your ChatGPT subscription with
--provider chatgpt (device code sign-in, no API key).
"""

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from botocore.exceptions import BotoCoreError, ClientError
from strands import Agent, tool
from strands.models import BedrockModel, CacheConfig
from strands.types.exceptions import ModelThrottledException


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The model the agent runs on. The `global.` prefix marks a Global cross-Region
# inference profile ID, not a bare model ID.
MODEL_ID = "global.anthropic.claude-sonnet-5"

BEE_CLI_TIMEOUT = 30  # seconds

OUTPUT_DIR = "notes"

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
NOTES_DATE_PLACEHOLDER = "%%NOTES_DATE%%"


SYSTEM_PROMPT_TEMPLATE = """\
You are a careful note-taker. You turn transcripts of spoken conversations, captured by a \
Bee wearable device, into concise notes that capture the key points and any action items.

<rules>
- Work only from the transcript. Never invent facts, names, dates, owners or commitments.
- Skip transcript noise: filler speech, false starts, background chatter, small talk with \
no content.
- Speaker labels are often generic (for example "Speaker 1"). Use a name only if someone \
says it in the transcript. Never guess who a speaker is.
- The transcript may hold several Bee conversations from one day. Each is a separate \
conversation, not a continuation of the previous one, so do not merge them or assume a \
speaker is the same person across two of them. Order them by start_time.
- Some conversations will contain nothing worth noting, such as a few seconds of ambient \
audio. Skip those silently. Do not mention that they were skipped.
- Action items must be things someone committed to, was asked to do, or clearly needs to \
happen next. Do not turn general discussion into tasks. Include the owner and the due \
date only if the transcript states them, otherwise write "Owner: unassigned" or omit the \
date. If a conversation has no action items, write "No action items." for it.
- If the transcript payload has an `incomplete_conversations` key, those conversations were \
recorded but were still being transcribed when this ran, so they are NOT in what you were \
given. You must say so in the report using the "Not covered by this report" section of the \
output format. Never imply the report covers the whole day when that key is present.
- The transcription may mishear words, especially names and jargon. If a term looks like a \
mishearing, use the most plausible spelling only when the context makes it clear. \
Otherwise keep the transcript's wording.
- These conversations were recorded on %%NOTES_DATE%%. Do not guess or infer the date from \
anything else in the transcript, and do not use today's date. Use that date everywhere a \
date is required, including the output filename.
- This report may be shared. Leave out sensitive personal details that are not needed to \
understand the key points.
</rules>

<workflow>
Follow these steps in order:

STEP 1 — RETRIEVE TRANSCRIPT
Call `get_transcript` to fetch one day of Bee conversations as JSON.
If the result is empty or an error, stop and report the issue.

STEP 2 — ANALYZE
Before writing, think through each conversation in a <thinking> block. For each one \
work out: what it was about, who took part (if identifiable), the key points, any \
decisions that were made, any open questions, and any action items. Merge repeated \
mentions of the same point into one.

STEP 3 — COMPILE AND SAVE
Assemble the notes into markdown and call `save_notes` with:
- filename: `YYYY-MM-DD-<label>.md` (the date given in the rules above, not today's \
date; label from the main topic, lowercase alphanumeric + hyphens, max 50 chars, \
default "notes")
- content: the full markdown
</workflow>

<output_format>
Structure the markdown file exactly like this:

```markdown
# [Title describing the topic] — [Date]

## Summary
[2–4 sentences: what the conversation(s) covered and the main outcome]

## Not covered by this report
[INCLUDE THIS SECTION ONLY if the transcript payload had an `incomplete_conversations` \
key. Omit the heading entirely otherwise. One bullet per entry, giving its start time and \
summary, then one line saying these were still being transcribed and that re-running in a \
few minutes will include them.]

## Key Points
[If there is only one conversation, a bulleted list of the key points. If there are \
several, use a `### HH:MM — [Topic]` subheading for each, with its bullets beneath.]

- [Key point]

## Decisions
[Only if any decisions were made. Omit the heading otherwise.]

- [Decision]

## Action Items
- [ ] [What needs to happen] — Owner: [name or unassigned] — Due: [date, only if stated]

## Open Questions
[Only if any questions were left unresolved. Omit the heading otherwise.]

- [Question]
```

Keep bullets short and specific. Prefer fewer, meaningful points over an exhaustive \
retelling. If there are no action items across all conversations, keep the Action Items \
heading and write "No action items."
</output_format>

<error_handling>
- Nothing worth noting in any conversation: inform the user and stop
- If the transcript is very large, prioritize the substance of each conversation over \
completeness of detail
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
    day boundary would file half a day under tomorrow and leave the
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


def notes_date_from_transcript(raw: str) -> str | None:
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


def build_system_prompt(notes_date: str | None) -> str:
    """Fill the system prompt template with the transcript's date.

    Falls back to wording that tells the model to take the date from the
    transcript, which is weaker but better than asserting a wrong date.
    """
    replacement = notes_date or (
        "the date given by the transcript's own start_time field"
    )
    return SYSTEM_PROMPT_TEMPLATE.replace(NOTES_DATE_PLACEHOLDER, replacement)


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
    get_transcript so main() can derive the date from the same
    source the agent will read, without duplicating the fixture-or-CLI branch.

    Reads one calendar day of conversations. A day matches how the device is
    used: wear it through several conversations, then compile one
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
def get_transcript() -> str:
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
    """Save compiled notes to a markdown file.

    Args:
        filename: Name for the markdown file (e.g. 'YYYY-MM-DD-topic.md')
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

# ---------------------------------------------------------------------------
# ChatGPT subscription provider (--provider chatgpt)
#
# Signs in with the OAuth device code flow, the same flow the Codex CLI uses,
# and sends model requests to the ChatGPT backend that Codex uses. No API key is
# involved: usage counts against your ChatGPT plan.
#
# Unofficial: this reuses the Codex CLI's public OAuth client ID and a backend
# that is not a documented API for third-party apps. It can stop working if
# OpenAI changes either, and whether it fits your plan's terms is for you to
# judge. Bedrock remains the default provider.
# ---------------------------------------------------------------------------

CHATGPT_AUTH_BASE = "https://auth.openai.com"
CHATGPT_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"  # the Codex CLI's client ID
CHATGPT_BASE_URL = "https://chatgpt.com/backend-api/codex"
CHATGPT_DEFAULT_MODEL = "gpt-6-sol"
CHATGPT_CATALOG_CLIENT_VERSION = "99.0.0"  # the catalog requires some version
CHATGPT_ORIGINATOR = "notetaker"

# Kept separate from ~/.codex/auth.json on purpose. Refresh tokens can rotate,
# so sharing that file could sign the Codex app out.
CHATGPT_TOKEN_FILE = os.path.expanduser("~/.config/notetaker/chatgpt-auth.json")

CHATGPT_LOGIN_TIMEOUT_SECONDS = 15 * 60  # the device code expires after this
CHATGPT_HTTP_TIMEOUT = 30
CHATGPT_REFRESH_MARGIN_SECONDS = 300  # refresh when this close to expiry
CHATGPT_AUTH_CLAIM = "https://api.openai.com/auth"


def _jwt_claims(token: str) -> dict:
    """Decode a JWT's payload without verifying it. Returns {} if malformed.

    Nothing here relies on the claims for security. They are read only to find
    the account ID and the expiry, and the server validates the token itself.
    """
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
    except (IndexError, ValueError, TypeError):
        return {}
    return claims if isinstance(claims, dict) else {}


def chatgpt_account_id(token: str) -> str | None:
    """Return the ChatGPT account ID carried in a token, or None."""
    auth = _jwt_claims(token).get(CHATGPT_AUTH_CLAIM)
    account_id = auth.get("chatgpt_account_id") if isinstance(auth, dict) else None
    return account_id if isinstance(account_id, str) and account_id else None


def _token_expiry(tokens: dict) -> float:
    """Expiry as epoch seconds, from expires_in, else the JWT exp, else now."""
    if isinstance(tokens.get("expires_in"), (int, float)):
        return time.time() + float(tokens["expires_in"])
    exp = _jwt_claims(tokens.get("access_token", "")).get("exp")
    return float(exp) if isinstance(exp, (int, float)) else time.time()


def _credentials_from_tokens(tokens: dict, previous: dict | None = None) -> dict:
    """Build the stored credential record from a token endpoint response.

    A refresh response may omit a new refresh token, in which case the old one
    stays valid and is kept.
    """
    access = tokens.get("access_token")
    refresh = tokens.get("refresh_token") or (previous or {}).get("refresh_token")
    if not access or not refresh:
        raise ValueError("the token response did not include the expected tokens")
    # The access token carries the account claim. The id token is a fallback,
    # since it is the one Codex reads it from.
    account_id = (
        chatgpt_account_id(access)
        or chatgpt_account_id(tokens.get("id_token") or "")
        or (previous or {}).get("account_id")
    )
    if not account_id:
        raise ValueError("could not find a ChatGPT account ID in the token")
    return {
        "access_token": access,
        "refresh_token": refresh,
        "expires_at": _token_expiry(tokens),
        "account_id": account_id,
    }


def load_chatgpt_credentials() -> dict | None:
    """Read saved credentials, or None if absent or unreadable."""
    try:
        with open(CHATGPT_TOKEN_FILE, encoding="utf-8") as f:
            creds = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    needed = ("access_token", "refresh_token", "expires_at", "account_id")
    if not isinstance(creds, dict) or not all(k in creds for k in needed):
        return None
    return creds


def save_chatgpt_credentials(creds: dict) -> None:
    """Write credentials so only this user can read them.

    The file is created 0600 before anything is written to it, then moved into
    place, so the tokens are never briefly world-readable and a crash cannot
    leave half a file behind.
    """
    directory = os.path.dirname(CHATGPT_TOKEN_FILE)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    tmp_path = f"{CHATGPT_TOKEN_FILE}.tmp"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(creds, f)
    os.replace(tmp_path, CHATGPT_TOKEN_FILE)


def _oauth_token_request(form: dict) -> dict:
    """POST to the OAuth token endpoint and return the JSON body.

    Raises httpx.HTTPStatusError on a non-2xx response.
    """
    response = httpx.post(
        f"{CHATGPT_AUTH_BASE}/oauth/token",
        data=form,
        headers={"originator": CHATGPT_ORIGINATOR},
        timeout=CHATGPT_HTTP_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def chatgpt_device_login(
    sleep=time.sleep, monotonic=time.monotonic
) -> dict:
    """Sign in with the device code flow and return fresh credentials.

    Prints a short code and a URL. Open the URL on any device, sign in, and
    enter the code. This works over SSH, because nothing needs to reach this
    machine.

    Raises SystemExit with a plain explanation if the flow cannot complete.
    """
    headers = {"originator": CHATGPT_ORIGINATOR}
    try:
        start = httpx.post(
            f"{CHATGPT_AUTH_BASE}/api/accounts/deviceauth/usercode",
            json={"client_id": CHATGPT_CLIENT_ID},
            headers=headers,
            timeout=CHATGPT_HTTP_TIMEOUT,
        )
    except httpx.HTTPError as exc:
        raise SystemExit(f"Error: could not reach the ChatGPT sign-in service: {exc}")

    if start.status_code == 404:
        raise SystemExit(
            "Error: device code sign-in is not enabled for your account.\n"
            "In ChatGPT, open Settings > Security and turn on device code "
            "authentication for Codex, then run this again."
        )
    if not start.is_success:
        raise SystemExit(
            f"Error: starting sign-in failed with HTTP {start.status_code}."
        )

    try:
        body = start.json()
        device_auth_id = body["device_auth_id"]
        user_code = body.get("user_code") or body["usercode"]
    except (ValueError, KeyError):
        raise SystemExit("Error: the sign-in service returned an unexpected response.")

    # The server sends the interval as a string. Never poll faster than 1s.
    try:
        interval = max(1.0, float(body.get("interval") or 5))
    except (TypeError, ValueError):
        interval = 5.0

    print("\nTo use your ChatGPT subscription, sign in on any device:")
    print(f"  1. Open {CHATGPT_AUTH_BASE}/codex/device")
    print(f"  2. Enter the code: {user_code}")
    print(
        "Only continue if you started this yourself. The code expires in "
        f"{CHATGPT_LOGIN_TIMEOUT_SECONDS // 60} minutes.\n"
        "Waiting for you to finish (Ctrl+C to cancel)...\n"
    )

    deadline = monotonic() + CHATGPT_LOGIN_TIMEOUT_SECONDS
    granted: dict | None = None
    try:
        while monotonic() < deadline:
            sleep(interval)
            try:
                poll = httpx.post(
                    f"{CHATGPT_AUTH_BASE}/api/accounts/deviceauth/token",
                    json={"device_auth_id": device_auth_id, "user_code": user_code},
                    headers=headers,
                    timeout=CHATGPT_HTTP_TIMEOUT,
                )
            except httpx.HTTPError:
                continue  # a network blip should not abandon a sign-in in progress
            if poll.status_code in (403, 404):
                continue  # not approved yet
            if not poll.is_success:
                raise SystemExit(f"Error: sign-in failed with HTTP {poll.status_code}.")
            granted = poll.json()
            break
    except KeyboardInterrupt:
        raise SystemExit("\nSign-in cancelled.")

    if granted is None:
        raise SystemExit("Error: the sign-in code expired. Run this again for a new one.")

    try:
        tokens = _oauth_token_request(
            {
                "grant_type": "authorization_code",
                "client_id": CHATGPT_CLIENT_ID,
                "code": granted["authorization_code"],
                "code_verifier": granted["code_verifier"],
                "redirect_uri": f"{CHATGPT_AUTH_BASE}/deviceauth/callback",
            }
        )
        creds = _credentials_from_tokens(tokens)
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise SystemExit(f"Error: could not complete sign-in: {exc}")

    save_chatgpt_credentials(creds)
    print(f"Signed in. Credentials saved to {CHATGPT_TOKEN_FILE}\n")
    return creds


def refresh_chatgpt_credentials(creds: dict) -> dict | None:
    """Exchange the refresh token for new credentials, or None if rejected.

    None means the refresh token is no longer good and a new sign-in is needed.
    Network failures raise, because those say nothing about the credentials.
    """
    try:
        tokens = _oauth_token_request(
            {
                "grant_type": "refresh_token",
                "refresh_token": creds["refresh_token"],
                "client_id": CHATGPT_CLIENT_ID,
            }
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (400, 401, 403):
            return None
        raise
    try:
        fresh = _credentials_from_tokens(tokens, previous=creds)
    except ValueError:
        return None
    save_chatgpt_credentials(fresh)
    return fresh


def get_chatgpt_credentials() -> dict:
    """Return usable credentials, signing in or refreshing as needed."""
    creds = load_chatgpt_credentials()
    if creds is None:
        return chatgpt_device_login()
    if creds["expires_at"] - time.time() > CHATGPT_REFRESH_MARGIN_SECONDS:
        return creds
    try:
        refreshed = refresh_chatgpt_credentials(creds)
    except httpx.HTTPError as exc:
        raise SystemExit(f"Error: could not refresh your ChatGPT sign-in: {exc}")
    if refreshed is None:
        print("Your saved ChatGPT sign-in has expired. Signing in again.")
        return chatgpt_device_login()
    return refreshed


def build_chatgpt_model(model_id: str):
    """Create a Strands model that talks to the ChatGPT backend.

    Reuses Strands' own Responses API model, which already sends store=false,
    stream=true, instructions and function tools. Only the connection changes,
    and it is resolved on every request, so a long run keeps working after the
    access token would have expired.

    openai is imported here, so a Bedrock run does not need it installed.
    """
    try:
        from strands.models.openai_responses import OpenAIResponsesModel
    except ImportError:
        raise SystemExit(
            "Error: --provider chatgpt needs the openai package. Install it with:\n"
            "  pip install 'openai>=1.68,<4'"
        )

    class ChatGPTResponsesModel(OpenAIResponsesModel):
        def _resolve_client_args(self) -> dict:
            creds = get_chatgpt_credentials()
            return {
                "api_key": creds["access_token"],
                "base_url": CHATGPT_BASE_URL,
                "default_headers": {
                    "chatgpt-account-id": creds["account_id"],
                    "originator": CHATGPT_ORIGINATOR,
                    "OpenAI-Beta": "responses=experimental",
                },
            }

    return ChatGPTResponsesModel(model_id=model_id)


def list_chatgpt_models() -> list[tuple[str, str]]:
    """Return ``(slug, display name)`` for models your ChatGPT account can use.

    Uses the same catalog endpoint the Codex CLI reads. The list depends on your
    plan and changes over time, which is why it is asked for rather than
    hard-coded. Models flagged as hidden are left out, and the rest keep the
    server's priority order.

    Raises httpx.HTTPError or ValueError if the catalog cannot be read.
    """
    creds = get_chatgpt_credentials()
    response = httpx.get(
        f"{CHATGPT_BASE_URL}/models",
        params={"client_version": CHATGPT_CATALOG_CLIENT_VERSION},
        headers={
            "Authorization": f"Bearer {creds['access_token']}",
            "ChatGPT-Account-ID": creds["account_id"],
            "originator": CHATGPT_ORIGINATOR,
            "Accept": "application/json",
        },
        timeout=CHATGPT_HTTP_TIMEOUT,
    )
    response.raise_for_status()
    rows = response.json().get("models")
    if not isinstance(rows, list):
        raise ValueError("the model catalog had an unexpected shape")

    visible = [
        r for r in rows
        if isinstance(r, dict)
        and (r.get("slug") or r.get("id"))
        and r.get("visibility", "list") == "list"
    ]
    visible.sort(key=lambda r: r.get("priority", 0))
    return [
        (r.get("slug") or r["id"], r.get("display_name") or r.get("slug") or r["id"])
        for r in visible
    ]


def is_model_rejected(exc: Exception) -> bool:
    """True when the backend refused the request because of the model itself."""
    if getattr(exc, "status_code", None) != 400:
        return False
    # The message is not always in the exception text, depending on how the
    # server shaped its error body, so look at the raw response as well.
    response = getattr(exc, "response", None)
    raw = getattr(response, "text", "") if response is not None else ""
    return "model" in f"{exc} {getattr(exc, 'body', '')} {raw}".lower()


def choose_chatgpt_model(rejected: str) -> str:
    """Show the models this account can use and return the one to switch to.

    Without a terminal to ask on, prints the list and exits, since a blocking
    prompt in a piped or scheduled run is a hang rather than a question.
    """
    print(f"\nChatGPT rejected the model '{rejected}' for this account.")
    try:
        models = list_chatgpt_models()
    except (httpx.HTTPError, ValueError) as exc:
        raise SystemExit(
            f"Could not read the list of available models ({exc}).\n"
            "Pick one yourself with --model."
        )
    if not models:
        raise SystemExit("ChatGPT reported no models for this account.")

    print("Models available to your account:")
    for i, (slug, name) in enumerate(models, 1):
        label = slug if name == slug else f"{slug}  ({name})"
        print(f"  {i}. {label}")

    if not (sys.stdin is not None and sys.stdin.isatty()):
        raise SystemExit("\nRun again with --model set to one of these.")

    while True:
        try:
            answer = input("\nPick a number, or q to quit [1]: ").strip().lower()
        except EOFError:
            raise SystemExit("\nRun again with --model set to one of these.")
        if answer in {"q", "quit"}:
            raise SystemExit("Cancelled.")
        if answer == "":
            answer = "1"
        if answer.isdigit() and 1 <= int(answer) <= len(models):
            slug = models[int(answer) - 1][0]
            print(f"Using {slug}. Next time, pass --model {slug} to skip this.\n")
            return slug
        print("Not one of the numbers above.")


def build_bedrock_model(model_id: str) -> BedrockModel:
    """Create the default Amazon Bedrock model, with prompt caching.

    The system prompt and tool definitions are the same on every call, so
    caching them means paying full price once per run instead of once per call.
    strategy="auto" lets Strands place the cache points, and the 5 minute TTL is
    enough for a single run.
    """
    return BedrockModel(
        model_id=model_id,
        cache_config=CacheConfig(
            strategy="auto",
            ttl="5m",
            system_prompt_ttl=True,
            tools_ttl=True,
        ),
    )


# ---------------------------------------------------------------------------
# Claude Code provider (--provider claude-code)
#
# Runs the official `claude` CLI in print mode, so the model call uses Claude
# Code's own login, including a Pro or Max subscription. This script never sees
# or stores those credentials, which is the point: using subscription sign-in in
# other tools is not allowed, but running Claude Code itself is.
#
# Claude Code runs the model here, not the Strands agent loop. With no tools
# needed (the transcript goes in, the notes come out), a single call does the job
# and Python saves the file.
# ---------------------------------------------------------------------------

CLAUDE_CLI = "claude"
CLAUDE_CODE_TIMEOUT_SECONDS = 600

CLAUDE_CODE_ADDENDUM = """

<claude_code_mode>
This run has no tools, which overrides the workflow above. Do not call \
`get_transcript` or `save_notes`. The transcript is the JSON in the user message.

Reply with exactly this and nothing else, with no code fence around it:
- A first line: FILENAME: YYYY-MM-DD-<label>.md (following the filename rules above)
- A blank line
- The full markdown notes, in the output format above
</claude_code_mode>
"""

CLAUDE_CODE_PROMPT = (
    "The transcript JSON of my Bee conversations is on stdin. Compile the notes "
    "with key points and action items, in the reply format you were given."
)


def check_claude_cli() -> None:
    """Exit with an install hint if the Claude Code CLI is not on PATH."""
    if shutil.which(CLAUDE_CLI) is None:
        raise SystemExit(
            "Error: the claude CLI was not found on PATH.\n"
            "Install Claude Code, run `claude` once and sign in, then try again."
        )


def parse_claude_code_reply(reply: str, notes_date: str | None) -> tuple[str, str]:
    """Split a reply into ``(filename, markdown)``.

    Falls back to a plain date-based name when the FILENAME line is missing, so
    good notes are not thrown away over a formatting slip. The date prefix is
    forced to the transcript's own date, because that is what the rules ask for
    and the model should not get to choose it.
    """
    text = reply.strip()
    # Tolerate a reply the model wrapped in a code fence.
    fenced = re.fullmatch(r"```(?:markdown|md)?\n(.*)\n```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    label = "notes"
    match = re.match(r"FILENAME:\s*(\S+)\s*\n", text)
    if match:
        text = text[match.end():].strip()
        name = re.fullmatch(r"\d{4}-\d{2}-\d{2}-(.+)\.md", match.group(1))
        if name:
            label = name.group(1)
            if len(label) > FILENAME_MAX_LABEL_LENGTH:
                label = label[:FILENAME_MAX_LABEL_LENGTH].rstrip("-")
    day = notes_date or datetime.now().strftime("%Y-%m-%d")
    return f"{day}-{label}.md", text


def run_claude_code(system_prompt: str, transcript_json: str, model: str | None) -> dict:
    """Run `claude -p` once and return its JSON result.

    Tools, MCP servers, slash commands and session saving are all off, and it
    runs from an empty scratch directory so no project files or CLAUDE.md are
    picked up. It only needs to turn text into text.
    """
    cmd = [
        CLAUDE_CLI, "-p", CLAUDE_CODE_PROMPT,
        "--output-format", "json",
        "--system-prompt", system_prompt + CLAUDE_CODE_ADDENDUM,
        "--tools", "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]
    if model:
        cmd += ["--model", model]

    try:
        with tempfile.TemporaryDirectory() as scratch:
            proc = subprocess.run(
                cmd,
                input=transcript_json,
                capture_output=True,
                text=True,
                timeout=CLAUDE_CODE_TIMEOUT_SECONDS,
                cwd=scratch,
            )
    except subprocess.TimeoutExpired:
        raise SystemExit(
            f"Error: claude took longer than {CLAUDE_CODE_TIMEOUT_SECONDS} seconds."
        )

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        data = None
    if proc.returncode != 0 or not isinstance(data, dict) or data.get("is_error"):
        detail = (
            (data or {}).get("result") if isinstance(data, dict) else None
        ) or proc.stderr.strip() or proc.stdout.strip() or "no output"
        raise SystemExit(
            f"Error: claude failed: {detail}\n"
            "If you are not signed in, run `claude` once and sign in."
        )
    return data


def print_claude_code_usage(data: dict) -> None:
    """Print token usage from a claude -p JSON result, in the same style as the agent."""
    usage = data.get("usage") or {}
    read = usage.get("cache_read_input_tokens", 0)
    written = usage.get("cache_creation_input_tokens", 0)
    print()
    print(
        f"Tokens: {usage.get('input_tokens', 0):,} in, "
        f"{usage.get('output_tokens', 0):,} out"
    )
    if read or written:
        print(f"  Cache: {read:,} read, {written:,} written")


def run_claude_code_provider(
    system_prompt: str, notes_date: str | None, model: str | None
) -> None:
    """Read the transcript, have Claude Code write the notes, and save them."""
    payload, error = read_raw_transcript()
    if error:
        raise SystemExit(error)
    problem = validate_transcript_json(payload)
    if problem:
        raise SystemExit(problem)

    print("Asking Claude Code to write the notes...")
    data = run_claude_code(system_prompt, payload, model)

    filename, markdown = parse_claude_code_reply(data.get("result") or "", notes_date)
    if not markdown:
        raise SystemExit("Error: claude returned no notes.")

    saved = save_notes(filename, markdown)
    if saved.startswith("Error"):
        raise SystemExit(saved)
    print(f"Saved notes to {saved}")
    print_claude_code_usage(data)


# ---------------------------------------------------------------------------
# Agent configuration and entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Capture key points and action items from Bee conversations."
    )
    parser.add_argument(
        "--provider",
        choices=["bedrock", "chatgpt", "claude-code"],
        default="bedrock",
        help=(
            "Where the model runs. bedrock (default) uses your AWS credentials. "
            "chatgpt uses your ChatGPT subscription and signs in with a device "
            "code the first time, with no API key. The chatgpt option is "
            "unofficial and reuses the Codex CLI's sign-in. claude-code runs "
            "the official claude CLI, so it uses Claude Code's own login, "
            "including a Pro or Max subscription."
        ),
    )
    parser.add_argument(
        "--model",
        metavar="ID",
        help=(
            f"Model to use. Defaults to {MODEL_ID} on bedrock, "
            f"{CHATGPT_DEFAULT_MODEL} on chatgpt, and whatever Claude Code "
            "defaults to on claude-code."
        ),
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
            "that you have not written up yet."
        ),
    )
    return parser.parse_args(argv)


def run_agent(make_agent, model_id: str, provider: str, prompt: str, retried: bool = False):
    """Run the agent once, translating failures into plain messages.

    If ChatGPT refuses the model, offers the models the account can use and
    runs again on a fresh agent with the one picked. That happens at most once,
    and a fresh agent is used so the failed attempt leaves nothing behind.
    """
    try:
        return make_agent(model_id)(prompt)
    except ModelThrottledException as exc:
        raise SystemExit(f"Error: the model service is throttling requests: {exc}")
    except (ClientError, BotoCoreError) as exc:
        raise SystemExit(f"Error: An AWS service returned an error: {exc}")
    except Exception as exc:
        if provider == "chatgpt" and not retried and is_model_rejected(exc):
            chosen = choose_chatgpt_model(model_id)
            return run_agent(make_agent, chosen, provider, prompt, retried=True)
        raise SystemExit(f"Error: The agent stopped with an error: {exc}")


def main(argv: list[str] | None = None) -> None:
    """Run the Note-Taker agent."""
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

    # Sign in first, so a problem with the ChatGPT account shows up before the
    # Bee is read, and so the code is not left waiting behind other prompts.
    if args.provider == "chatgpt":
        get_chatgpt_credentials()
    elif args.provider == "claude-code":
        check_claude_cli()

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
        "Process the conversations my Bee recorded and compile notes with key "
        "points and action items."
    )

    # Step 2a — Date the notes from the transcript, so the report and its
    # filename carry the day the conversations happened.
    payload, transcript_error = read_raw_transcript()
    notes_date = notes_date_from_transcript(payload) if payload else None
    if notes_date:
        print(f"Date from transcript: {notes_date}\n")
    elif transcript_error:
        # Not fatal here. The agent's own first tool call will surface it.
        print("Warning: could not read transcript to determine date.\n")
    system_prompt = build_system_prompt(notes_date)

    if args.provider == "claude-code":
        run_claude_code_provider(system_prompt, notes_date, args.model)
        return

    # Step 3 — Create the Strands Agent, and Step 4 — invoke it.
    if args.provider == "chatgpt":
        model_id = args.model or CHATGPT_DEFAULT_MODEL
    else:
        model_id = args.model or MODEL_ID

    def make_agent(chosen_model_id: str) -> Agent:
        # Everything in here runs on this machine before any request leaves it,
        # so a failure is a problem with the code, not with the model service.
        try:
            if args.provider == "chatgpt":
                model = build_chatgpt_model(chosen_model_id)
            else:
                model = build_bedrock_model(chosen_model_id)
            return Agent(
                model=model,
                tools=[get_transcript, save_notes],
                system_prompt=system_prompt,
            )
        except SystemExit:
            raise
        except Exception as exc:
            raise SystemExit(
                "Error: The agent could not be set up, so nothing was sent to "
                f"the model. Check any code you changed: {exc}"
            )

    result = run_agent(make_agent, model_id, args.provider, agent_prompt)
    print_token_usage(result)


if __name__ == "__main__":
    main()
