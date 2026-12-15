# notetaker.py

Turns your [Bee wearable's](https://bee.computer) recordings into concise notes: a summary, the key points, any decisions, action items, and open questions. It reads a day of Bee conversations, has a model write the notes, and saves them as a markdown file.

It is a general-purpose version of `reinvent_notetaker.py`, which focuses on keynote announcements.

## What you get

A file named `YYYY-MM-DD-<topic>.md` in a `notes/` folder (created in the directory you run it from):

```markdown
# Q1 Launch Planning — 2025-12-15

## Summary
## Key Points
## Decisions          (only if any were made)
## Action Items       (- [ ] task — Owner — Due; owner and due date only if said aloud)
## Open Questions     (only if any were left open)
```

Notes are written only from what was said. Owners and due dates are never guessed, and an unassigned task is marked "Owner: unassigned". An existing file is never overwritten; a rerun saves as `-2`, `-3` and so on.

## Requirements

**Always:**

- Python 3.10 or newer (developed on 3.13)
- Python packages from `requirements.txt`:
  ```
  pip install -r requirements.txt
  ```
- The Bee CLI, installed and signed in, unless you use `--transcript-file`:
  ```
  npm install -g @beeai/cli
  bee login
  ```

**Plus one model provider** (see below): Bedrock, a ChatGPT subscription, or Claude Code.

## Choosing a model provider

Pick one with `--provider`. The default is `bedrock`.

| Provider | Uses | Needs |
|---|---|---|
| `bedrock` (default) | Claude on Amazon Bedrock | AWS credentials in your environment or profile, with access to the model in `MODEL_ID` |
| `chatgpt` | Your ChatGPT subscription | A ChatGPT plan, device code sign-in enabled (below), and the `openai` package |
| `claude-code` | Your Claude Code login, including a Pro or Max subscription | The `claude` CLI installed and signed in |

### bedrock

Set AWS credentials the usual way (`AWS_PROFILE`, environment variables, or SSO). The default model is `global.anthropic.claude-sonnet-5`; change it with `--model`.

### chatgpt

No API key. On the first run the script prints a short code and a URL:

```
  1. Open https://auth.openai.com/codex/device
  2. Enter the code: ABCD-1234
```

Open the URL on any device, sign in, and enter the code. This works over SSH because nothing needs to reach your machine.

Before first use, turn on device code sign-in in ChatGPT under **Settings > Security**. Without it the script stops and tells you so.

- Tokens are saved to `~/.config/notetaker/chatgpt-auth.json` (mode `0600`). The access token lasts about 10 days and refreshes automatically. If a refresh is rejected, the script asks you to sign in again. Delete the file to sign out.
- The script keeps its own sign-in and never reads or changes `~/.codex/auth.json`.
- If ChatGPT rejects the model, the script lists the models your account can use and lets you pick one. Pass `--model <name>` to skip the prompt. In a non-interactive run it prints the list and exits.
- The default model is set by `CHATGPT_DEFAULT_MODEL` near the top of the ChatGPT section in `notetaker.py`.

> **Unofficial.** This reuses the Codex CLI's public OAuth client ID and the ChatGPT backend that Codex uses. Neither was issued to this script, and the backend is not a documented API for third-party apps. It can stop working if OpenAI changes either, and whether it fits your plan's terms is for you to judge.

### claude-code

Runs the official `claude` CLI once in print mode, so the call uses Claude Code's own login. This script never sees or stores those credentials. If you are not signed in, run `claude` once and sign in.

Tools, MCP servers and session saving are off, and it runs from an empty temp directory. Claude Code does the single call, not the Strands agent loop, which is enough here because the transcript goes in and the notes come out. `--model` is passed through to `claude`.

> Using a Claude subscription's sign-in inside other tools is not permitted by Anthropic, which is why this runs the official CLI instead. Check that scripted use fits your plan's terms.

## Usage

```
python notetaker.py [--provider {bedrock,chatgpt,claude-code}] [--model ID]
                    [--transcript-file PATH | --conversation-id ID | --date YYYY-MM-DD]
```

| Option | What it does |
|---|---|
| `--provider` | Where the model runs. Default `bedrock`. |
| `--model ID` | Override the model for the chosen provider. |
| `--date YYYY-MM-DD` | Read every conversation from that day instead of your most recent one. |
| `--conversation-id ID` | Read one conversation. Find IDs with `bee conversations list`. Cannot be combined with `--date`. |
| `--transcript-file PATH` | Read a local JSON transcript instead of calling Bee. No Bee device or CLI needed. |

### Examples

```
# Notes for your most recent day of recordings, on Bedrock
python notetaker.py

# Same, using your ChatGPT subscription
python notetaker.py --provider chatgpt

# Same, using Claude Code
python notetaker.py --provider claude-code

# A specific day
python notetaker.py --date 2026-12-10

# One conversation
python notetaker.py --conversation-id 12345

# Without a Bee device
python notetaker.py --transcript-file my-transcript.json
```

## How a day is read

With no `--date` or `--conversation-id`, the script takes the calendar day of your most recent conversation, in your Bee account's timezone, and reads every completed conversation from it, oldest first. It prints what it is about to read.

- **Still recording:** if the Bee is still capturing a conversation, an interactive run asks you to stop it, then press Enter to include it or `s` to skip it. Non-interactive runs warn and carry on without it.
- **Still transcribing:** it waits up to two minutes for these to finish. Any that are still unfinished are left out, and the notes say so under "Not covered by this report". Rerun in a few minutes to include them.
- **Limit:** more than 25 conversations in a day stops the run and asks you to narrow it with `--date` or `--conversation-id`.

## Transcript file format

`--transcript-file` takes JSON shaped like the Bee payload:

```json
{
  "timezone": "America/Los_Angeles",
  "conversations": [
    {
      "id": "c1",
      "start_time": 1765832400000,
      "end_time": 1765835000000,
      "state": "COMPLETED",
      "short_summary": "Planning the Q1 launch",
      "transcriptions": [
        {
          "utterances": [
            {"speaker": "Speaker 1", "text": "Let's aim for March 12th.", "spoken_at": 1765832401000}
          ]
        }
      ]
    }
  ]
}
```

Times are epoch milliseconds. The notes are dated from the earliest `start_time`, in `timezone` (UTC if absent).

## Privacy

Your transcript is sent to whichever provider you choose: AWS Bedrock, OpenAI via ChatGPT, or Anthropic via Claude Code. The prompt tells the model to leave out sensitive personal details that are not needed to understand the key points, but review the notes before sharing them.

## Other files

- `reinvent_notetaker.py` — the original keynote-focused version, which also needs `mcp` and the AWS MCP server.
- `preflight.py` — checks prerequisites and reports everything that is missing at once. It was written for the original script, so it may not know about the provider options here.
- `publish_site.py` — publishes the notes in `keynote-notes/` as a static site on AWS Amplify. It reads the keynote folder, not `notes/`.

## Credit
This is a modified version of the re:Invent keynote notetaker:  
https://github.com/brookejamieson/reinvent-notetaker