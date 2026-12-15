#!/usr/bin/env python3
"""Publish your keynote notes as a static website on AWS Amplify Hosting.

Lab 4. Reads the markdown files the notetaker wrote into ``keynote-notes/``,
renders the sections you choose to HTML, and deploys the result to AWS Amplify
Hosting as a manual zip deployment.

There is no build step, no git repository and no Node. Amplify accepts a zip of
finished files, which is the whole reason this fits in 35 minutes.

Two things in this file are meant to be edited, and they are both near the top:
``PUBLISH_SECTIONS`` decides which sections go on the page, and ``PAGE_TEMPLATE``
decides what it looks like.

    python3 publish_site.py --no-deploy     # build into site/ and read it first
    python3 publish_site.py                 # build, then publish
"""

import argparse
import io
import os
import re
import sys
from html import escape
import time
import urllib.request
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# The two things worth editing
# ---------------------------------------------------------------------------

# Which sections of your notes get published. Anything not named here stays on
# the instance.
#
# The default is narrow because it reads better, not because the rest is
# secret. A page that opens with a summary and then the launches is a page
# someone reads; the same page with a reading list bolted on the end is a page
# someone skims. Try both and pick.
#
# The one case where this matters more than editing: point the Bee at a meeting
# rather than a keynote and the notes can hold whatever was in the room. Then
# this list is what stands between that and a public URL.
#
# The full set of sections the notetaker can write is:
#   "Summary", "Not covered by this report", "Announcements", "Reading List"
PUBLISH_SECTIONS = [
    "Summary",
    "Announcements",
]

# Lab 3 adds a "Why this matters to you" line under each announcement, written
# from your own Bee facts. That line sits inside Announcements rather than in a
# section of its own, so PUBLISH_SECTIONS above cannot exclude it. Set this to
# False to keep your personal angle in your own copy of the notes and off the
# page you share.
INCLUDE_PERSONAL_NOTES = True

# The bullet label the notetaker writes for those lines. Matching on the label
# rather than the exact string means a reworded prompt still gets filtered.
PERSONAL_NOTE_LABEL = "why this matters to you"

SITE_TITLE = "My re:Invent 2026 notes"

SITE_BLURB = (
    "Generated from keynote audio captured on a Bee wearable, then researched "
    "against live AWS documentation. Every link here was returned by a "
    "documentation search rather than recalled by a model."
)

# ---------------------------------------------------------------------------
# Everything below is plumbing. You can read it, but you do not have to.
# ---------------------------------------------------------------------------

NOTES_DIR = Path("keynote-notes")
SITE_DIR = Path("site")
DEFAULT_REGION = "us-west-2"
BRANCH_NAME = "main"

# Amplify polls as a job, so give it a ceiling rather than looping forever.
DEPLOY_TIMEOUT = 300  # seconds
DEPLOY_POLL_INTERVAL = 5  # seconds

STYLE = """
:root {
  color-scheme: light dark;
  --bg: #ffffff;
  --fg: #1b1b1f;
  --muted: #5c5f66;
  --rule: #e3e4e8;
  --link: #0b5cab;
  --card: #f7f8fa;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #15161a;
    --fg: #e9eaee;
    --muted: #a0a3ab;
    --rule: #2c2e35;
    --link: #78b6ff;
    --card: #1d1f25;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 3rem 1.25rem 6rem;
  background: var(--bg);
  color: var(--fg);
  font: 16px/1.65 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
main { max-width: 46rem; margin: 0 auto; }
h1 { font-size: 1.9rem; line-height: 1.25; margin: 0 0 0.5rem; letter-spacing: -0.01em; }
h2 {
  font-size: 1.25rem;
  margin: 2.75rem 0 1rem;
  padding-bottom: 0.4rem;
  border-bottom: 1px solid var(--rule);
}
h3 { font-size: 1.05rem; margin: 2rem 0 0.4rem; }
p { margin: 0 0 1rem; }
a { color: var(--link); text-decoration-thickness: 1px; text-underline-offset: 2px; }
ul { padding-left: 1.2rem; }
li { margin-bottom: 0.3rem; }
code {
  background: var(--card);
  padding: 0.1rem 0.35rem;
  border-radius: 4px;
  font-size: 0.9em;
}
.blurb { color: var(--muted); margin-bottom: 2.5rem; }
.back { display: inline-block; margin-bottom: 2rem; color: var(--muted); }
.index-list { list-style: none; padding: 0; }
.index-list li {
  padding: 1rem 1.1rem;
  margin-bottom: 0.75rem;
  background: var(--card);
  border-radius: 8px;
}
.index-list a { font-weight: 600; text-decoration: none; }
.index-list .date { display: block; color: var(--muted); font-size: 0.88rem; }
footer { max-width: 46rem; margin: 4rem auto 0; color: var(--muted); font-size: 0.85rem; }
"""

PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>{title}</title>
<style>{style}</style>
</head>
<body>
<main>
{body}
</main>
<footer>Built from a Bee transcript with Amazon Bedrock. Published sections: {sections}.</footer>
</body>
</html>
"""


def normalise(heading: str) -> str:
    """Strip emoji, punctuation and case so headings compare predictably.

    Matching on the literal string means a heading that gains a stray character
    silently publishes nothing, and a silent nothing reads as a bug rather than
    as a filter miss.
    """
    return re.sub(r"[^a-z0-9 ]", "", heading.lower()).strip()


def split_sections(markdown_text: str):
    """Return (title, [(heading, body), ...]) for one notes file."""
    lines = markdown_text.splitlines()
    title = ""
    sections: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None

    for line in lines:
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            if current:
                sections.append(current)
            current = (line[3:].strip(), [])
            continue
        if current:
            current[1].append(line)

    if current:
        sections.append(current)
    return title, sections


def select_sections(sections):
    """Keep only the sections named in PUBLISH_SECTIONS, in that order."""
    wanted = [normalise(s) for s in PUBLISH_SECTIONS]
    by_key = {normalise(h): (h, body) for h, body in sections}
    return [by_key[key] for key in wanted if key in by_key]


def strip_personal_notes(body: list[str]) -> tuple[list[str], int]:
    """Drop "Why this matters to you" bullets. Returns (body, removed count).

    The line is a bullet inside Announcements, so it has to be filtered line by
    line rather than by section. A bullet can wrap, so once one is found every
    following indented continuation line goes with it.
    """
    out: list[str] = []
    removed = 0
    dropping = False

    for line in body:
        stripped = line.strip()
        is_bullet = stripped.startswith(("-", "*"))

        if is_bullet:
            label = normalise(stripped.lstrip("-* "))
            if label.startswith(PERSONAL_NOTE_LABEL):
                dropping = True
                removed += 1
                continue
            dropping = False
        elif dropping:
            # Continuation of the bullet we are dropping, or the blank line
            # that ends it.
            if stripped and line[:1] in (" ", "\t"):
                continue
            dropping = False

        out.append(line)

    return out, removed


def render_markdown(markdown_text: str) -> str:
    try:
        import markdown
    except ImportError:
        # markdown is in requirements.txt and the instance bootstrap both
        # installs and import-checks it, so reaching here means the virtualenv
        # is not the one the bootstrap built. Worth saying that rather than just
        # printing the install command, because installing it by hand into the
        # wrong environment is how someone spends ten minutes going in circles.
        sys.exit(
            "Could not import 'markdown', which the workshop installs for you.\n"
            f"Running on: {sys.executable}\n\n"
            "That is probably not the project virtualenv. Find a facilitator, or "
            "install it into this environment with:\n\n"
            "    pip install markdown==3.8.1\n"
        )
    return markdown.markdown(markdown_text, extensions=["tables", "sane_lists"])


def build_page(title: str, sections) -> tuple[str, int]:
    """Render one notes file. Returns (html, personal lines removed).

    Titles, headings and dates come out of the model, so they are escaped
    before they reach the page. SITE_TITLE and SITE_BLURB are not: those are
    constants you edit yourself, and escaping them would stop you putting a
    link in your own blurb. Escape what the model wrote, trust what you typed.
    """
    parts = [f"<h1>{escape(title)}</h1>", f'<p class="blurb">{SITE_BLURB}</p>']
    parts.append('<a class="back" href="./index.html">&larr; All notes</a>')
    removed = 0
    for heading, body in sections:
        if not INCLUDE_PERSONAL_NOTES:
            body, dropped = strip_personal_notes(body)
            removed += dropped
        parts.append(f"<h2>{escape(heading)}</h2>")
        parts.append(render_markdown("\n".join(body)))
    html = PAGE_TEMPLATE.format(
        title=escape(title),
        style=STYLE,
        body="\n".join(parts),
        sections=", ".join(PUBLISH_SECTIONS),
    )
    return html, removed


def build_index(entries) -> str:
    items = []
    for slug, title, date in entries:
        items.append(
            f'<li><a href="./{escape(slug)}.html">{escape(title)}</a>'
            f'<span class="date">{escape(date)}</span></li>'
        )
    body = (
        f"<h1>{SITE_TITLE}</h1>"
        f'<p class="blurb">{SITE_BLURB}</p>'
        f'<ul class="index-list">{"".join(items)}</ul>'
    )
    return PAGE_TEMPLATE.format(
        title=SITE_TITLE,
        style=STYLE,
        body=body,
        sections=", ".join(PUBLISH_SECTIONS),
    )


def build_site(out_dir: Path) -> list[Path]:
    """Render every notes file into out_dir. Returns the files written."""
    if not NOTES_DIR.is_dir():
        sys.exit(
            f"No {NOTES_DIR}/ directory. Run the notetaker first, in Lab 2, so "
            "there is something to publish."
        )

    notes = sorted(NOTES_DIR.glob("*.md"), reverse=True)
    if not notes:
        sys.exit(f"No markdown files in {NOTES_DIR}/. Nothing to publish.")

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    entries = []

    for path in notes:
        title, sections = split_sections(path.read_text(encoding="utf-8"))
        kept = select_sections(sections)

        if not kept:
            found = ", ".join(h for h, _ in sections) or "none"
            print(
                f"  skipped {path.name}: none of PUBLISH_SECTIONS matched. "
                f"That file has: {found}"
            )
            continue

        slug = path.stem
        page = out_dir / f"{slug}.html"
        html, personal_removed = build_page(title or slug, kept)
        page.write_text(html, encoding="utf-8")
        written.append(page)
        entries.append((slug, title or slug, slug[:10]))

        kept_headings = {heading for heading, _ in kept}
        held_back = [h for h, _ in sections if h not in kept_headings]
        note = ""
        if personal_removed:
            note = f", removed {personal_removed} personal line(s)"
        print(
            f"  {page}  published {len(kept)} section(s), "
            f"held back {len(held_back)}{note}"
        )

    if not entries:
        sys.exit(
            "Nothing was published. Check PUBLISH_SECTIONS against the headings "
            "printed above."
        )

    index = out_dir / "index.html"
    index.write_text(build_index(entries), encoding="utf-8")
    written.append(index)
    print(f"  {index}")
    return written


def zip_site(out_dir: Path) -> bytes:
    """Zip the site with files at the archive root, which is what Amplify wants."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(out_dir))
    return buf.getvalue()


def _amplify_client():
    """An Amplify client in the region the workshop runs in."""
    import boto3

    region = os.environ.get("AWS_REGION") or os.environ.get(
        "AWS_DEFAULT_REGION", DEFAULT_REGION
    )
    return boto3.client("amplify", region_name=region)


def ensure_app(app_name: str) -> tuple[str, str]:
    """Create or reuse the Amplify app and its branch. Returns (app_id, url).

    Deliberately separate from deploy() so the app can exist before any content
    does. Lab 4 creates the app, sets access control on it in the console, and
    confirms an anonymous request is refused before publishing anything. The
    notes carry "Why this matters to you" lines written from the attendee's own
    Bee facts, so they must never sit on an open URL, not even briefly.
    """
    amplify = _amplify_client()

    app_id = None
    paginator = amplify.get_paginator("list_apps")
    for page in paginator.paginate():
        for app in page["apps"]:
            if app["name"] == app_name:
                app_id = app["appId"]
                break

    if app_id:
        print(f"Reusing Amplify app {app_name} ({app_id})")
    else:
        app = amplify.create_app(name=app_name, platform="WEB")
        app_id = app["app"]["appId"]
        print(f"Created Amplify app {app_name} ({app_id})")

    try:
        amplify.get_branch(appId=app_id, branchName=BRANCH_NAME)
    except amplify.exceptions.NotFoundException:
        amplify.create_branch(appId=app_id, branchName=BRANCH_NAME)
        print(f"Created branch {BRANCH_NAME}")

    return app_id, f"https://{BRANCH_NAME}.{app_id}.amplifyapp.com"


def deploy(out_dir: Path, app_name: str) -> str:
    """Upload the built site to the Amplify app, return the site URL."""
    amplify = _amplify_client()
    app_id, site_url = ensure_app(app_name)

    deployment = amplify.create_deployment(appId=app_id, branchName=BRANCH_NAME)
    payload = zip_site(out_dir)

    request = urllib.request.Request(
        deployment["zipUploadUrl"],
        data=payload,
        method="PUT",
        headers={"Content-Type": "application/zip"},
    )
    with urllib.request.urlopen(request) as response:
        if response.status not in (200, 204):
            sys.exit(f"Upload failed with HTTP {response.status}")
    print(f"Uploaded {len(payload) / 1024:.0f} KB")

    job = amplify.start_deployment(
        appId=app_id, branchName=BRANCH_NAME, jobId=deployment["jobId"]
    )
    job_id = job["jobSummary"]["jobId"]

    deadline = time.time() + DEPLOY_TIMEOUT
    status = "PENDING"
    while time.time() < deadline:
        summary = amplify.get_job(
            appId=app_id, branchName=BRANCH_NAME, jobId=job_id
        )["job"]["summary"]
        status = summary["status"]
        if status in ("SUCCEED", "FAILED", "CANCELLED"):
            break
        print(f"  {status}...")
        time.sleep(DEPLOY_POLL_INTERVAL)

    if status != "SUCCEED":
        sys.exit(
            f"Deployment finished as {status}. Find a facilitator. The job log "
            "is in the Amplify console."
        )

    return site_url


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish keynote notes as a static site on AWS Amplify."
    )
    parser.add_argument(
        "--no-deploy",
        action="store_true",
        help="Build into site/ and stop, so you can read it before publishing.",
    )
    parser.add_argument(
        "--create-only",
        action="store_true",
        help=(
            "Create the Amplify app and branch and upload nothing, so you can "
            "set access control before your notes exist."
        ),
    )
    parser.add_argument(
        "--app-name",
        default="reinvent-notes",
        help="Amplify app name. Reused if it already exists.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SITE_DIR,
        help="Where to write the built site.",
    )
    args = parser.parse_args()

    if args.create_only and args.no_deploy:
        sys.exit(
            "Error: --create-only and --no-deploy do different things. "
            "--no-deploy builds the page without touching AWS. --create-only "
            "makes the Amplify app without building the page. Use one."
        )

    if args.create_only:
        _, site_url = ensure_app(args.app_name)
        print(
            f"\nApp created. Nothing has been published to it.\n\n"
            f"Your site will live at:\n\n    {site_url}\n\n"
            "Right now there is nothing there, and there should be no way in\n"
            "without a password. Set Access control in the Amplify console,\n"
            "then load that URL and confirm you are asked for one before you\n"
            "publish anything. Lab 4, steps 4 and 5."
        )
        return

    print(f"Publishing sections: {', '.join(PUBLISH_SECTIONS)}")
    print("Building:")
    build_site(args.out)

    if args.no_deploy:
        # Code Editor has no HTML preview, so serve it and view it through the
        # Code Editor address. See Lab 4 step 2.
        print(
            f"\nBuilt into {args.out}/ and stopped.\n\n"
            "To look at it, serve it:\n\n"
            f"    python3 -m http.server 8000 --bind 127.0.0.1 --directory {args.out}\n\n"
            "Code Editor will offer to open it in a browser. If you miss that,\n"
            "append /ports/8000/ to your Code Editor domain. Ctrl+C stops the\n"
            "server.\n\n"
            "Then run again without --no-deploy to publish."
        )
        return

    url = deploy(args.out, args.app_name)
    print(f"\nLive at {url}")
    print(
        "That URL is behind the access control you set in step 4, so you will "
        "be asked for your password. Anyone you share the link with needs it "
        "too."
    )


if __name__ == "__main__":
    main()