"""Check every prerequisite for the notetaker and report all of them at once.

    python3 preflight.py

It tells you exactly what is missing and the command that fixes it, and it
reports every problem at once instead of stopping at the first.

Failures are either blocking or degraded. Blocking means you cannot continue.
Degraded only costs you live capture, and you can still complete the whole
workshop from the provided transcript.

Exit code is 0 when nothing is blocking, even if there are degraded checks.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

MIN_PYTHON = (3, 10)
# A literal, not an import from reinvent_notetaker, because this script has to
# run even when the dependencies are missing.
DEFAULT_MODEL = "global.anthropic.claude-sonnet-5"
DEFAULT_FIXTURE = "fixtures/mini-keynote-2026.json"
CLI_TIMEOUT = 30

# Status values. BLOCKING stops the workshop, DEGRADED costs live capture only.
OK = "ok"
BLOCKING = "BLOCK"
DEGRADED = "WARN"


class Check:
    """One prerequisite, its status, and how to fix it.

    ``key`` is a stable identifier used to reason about combinations of
    failures, since some only matter together.
    """

    def __init__(
        self, name: str, status: str, detail: str = "", fix: str = "", key: str = ""
    ):
        self.name = name
        self.status = status
        self.detail = detail
        self.fix = fix
        self.key = key or name.lower().replace(" ", "_")


def check_python() -> Check:
    v = sys.version_info
    version = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) < MIN_PYTHON:
        return Check(
            "Python",
            BLOCKING,
            f"{version}, need {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+",
            "install a newer Python, then rebuild the virtualenv",
        )
    return Check("Python", OK, version)


def check_node() -> Check:
    if not shutil.which("node"):
        return Check(
            "Node.js",
            DEGRADED,
            "not found",
            "install Node.js — only needed to install the Bee CLI",
        )
    try:
        out = subprocess.run(
            ["node", "--version"], capture_output=True, text=True, timeout=CLI_TIMEOUT
        )
        return Check("Node.js", OK, out.stdout.strip())
    except (subprocess.TimeoutExpired, OSError):
        return Check("Node.js", DEGRADED, "present but did not respond")


def check_dependencies() -> Check:
    """Confirm the Python packages the agent imports are installed."""
    missing = []
    for module, package in (("strands", "strands-agents"), ("mcp", "mcp"), ("boto3", "boto3")):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        return Check(
            "Python packages",
            BLOCKING,
            f"missing: {', '.join(missing)}",
            "pip install -r requirements.txt",
        )
    return Check("Python packages", OK, "strands-agents, mcp, boto3")


def check_bee() -> tuple[Check, Check]:
    """Return (CLI present, authenticated). Reuses the agent's own checks."""
    if not shutil.which("bee"):
        cli = Check(
            "bee CLI",
            DEGRADED,
            "not found",
            "npm install -g @beeai/cli",
        )
        return cli, Check("Bee auth", DEGRADED, "skipped, CLI missing")

    version = ""
    try:
        out = subprocess.run(
            ["bee", "version"], capture_output=True, text=True, timeout=CLI_TIMEOUT
        )
        version = out.stdout.strip()
    except (subprocess.TimeoutExpired, OSError):
        pass
    cli = Check("bee CLI", OK, version or "present")

    # check_bee_cli() lives in the agent module so there is one implementation
    # of "is Bee usable", shared between the agent and this script.
    from reinvent_notetaker import check_bee_cli

    problems = check_bee_cli()
    if problems:
        first = problems[0]
        detail, _, fixline = first.partition("\n")
        return cli, Check("Bee auth", DEGRADED, detail.strip(), fixline.strip() or "bee login")
    return cli, Check("Bee auth", OK, "verified")


def check_aws_credentials() -> tuple[Check, Check]:
    """Return (credentials, region)."""
    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        return (
            Check("AWS credentials", BLOCKING, "boto3 not installed", "pip install -r requirements.txt"),
            Check("AWS region", BLOCKING, "unknown"),
        )

    try:
        session = boto3.session.Session()
        identity = session.client("sts").get_caller_identity()
        creds = Check("AWS credentials", OK, identity.get("Arn", "resolved"))
    except (BotoCoreError, ClientError, Exception) as exc:  # noqa: BLE001
        creds = Check(
            "AWS credentials",
            BLOCKING,
            type(exc).__name__,
            "aws configure, or use the workshop account credentials provided",
        )
        session = None

    region = (session.region_name if session else None) or os.environ.get("AWS_REGION")
    if region:
        region_check = Check("AWS region", OK, region)
    else:
        region_check = Check(
            "AWS region",
            BLOCKING,
            "not set",
            "export AWS_REGION=us-west-2",
        )
    return creds, region_check


def check_bedrock(model_id: str) -> Check:
    """Confirm the model is actually invokable, not merely listed.

    Sends a one-token request, because access being granted and access working
    are different things and only a real call tells them apart.
    """
    try:
        import boto3
        from botocore.exceptions import ClientError
    except ImportError:
        return Check("Bedrock model", BLOCKING, "boto3 not installed")

    try:
        # Pass the region explicitly. boto3 reads AWS_DEFAULT_REGION and not
        # AWS_REGION.
        region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION")
        client = boto3.client("bedrock-runtime", region_name=region)
        client.converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": "hi"}]}],
            inferenceConfig={"maxTokens": 1},
        )
        return Check("Bedrock model", OK, model_id)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "ClientError")
        fix = "should be pre-enabled on your workshop account — flag a facilitator"
        if code == "ThrottlingException":
            fix = "Bedrock is throttling — wait a moment and rerun, or flag a facilitator"
        return Check("Bedrock model", BLOCKING, f"{code} for {model_id}", fix)
    except Exception as exc:  # noqa: BLE001
        return Check("Bedrock model", BLOCKING, type(exc).__name__, "flag a facilitator")


def check_uvx() -> Check:
    """Confirm `uvx` exists, because the MCP proxy is launched through it.

    Checked separately from the server itself so the report distinguishes "you
    are missing a tool" from "the server is unreachable". Those have completely
    different fixes and conflating them sends people to the wrong one.
    """
    if not shutil.which("uvx"):
        return Check(
            "uvx",
            BLOCKING,
            "not found",
            "curl -LsSf https://astral.sh/uv/install.sh | sh",
            key="uvx",
        )
    return Check("uvx", OK, shutil.which("uvx"), key="uvx")


def check_aws_mcp() -> Check:
    """Confirm the AWS MCP Server is reachable through the proxy the agent uses.

    Every detail here is imported from the agent rather than restated, so this
    checks the same endpoint, proxy version and region that the agent uses.
    """
    try:
        from mcp import StdioServerParameters, stdio_client
        from strands.tools.mcp import MCPClient

        from reinvent_notetaker import (
            AWS_MCP_ENDPOINT,
            AWS_MCP_PROXY_VERSION,
            AWS_MCP_REGION,
            REQUIRED_MCP_TOOLS,
            aws_mcp_env,
            validate_mcp_tools,
        )
    except ImportError as exc:
        return Check("AWS MCP Server", BLOCKING, f"import failed: {exc}", key="aws_mcp")

    if not shutil.which("uvx"):
        return Check(
            "AWS MCP Server",
            BLOCKING,
            "cannot test without uvx",
            "fix the uvx check above first",
            key="aws_mcp",
        )

    client = MCPClient(
        lambda: stdio_client(
            StdioServerParameters(
                env=aws_mcp_env(),
                command="uvx",
                args=[
                    f"mcp-proxy-for-aws@{AWS_MCP_PROXY_VERSION}",
                    AWS_MCP_ENDPOINT,
                    "--metadata",
                    f"AWS_REGION={AWS_MCP_REGION}",
                    "--read-only",
                ],
            )
        ),
        # Generous on purpose: a cold cache downloads the proxy package first,
        # and timing out here would report a slow network as a broken server.
        startup_timeout=120,
    )
    try:
        client.__enter__()
    except Exception as exc:  # noqa: BLE001
        return Check(
            "AWS MCP Server",
            BLOCKING,
            f"unreachable: {type(exc).__name__}",
            "the proxy signs with SigV4, so check AWS credentials above first, "
            "then the network",
            key="aws_mcp",
        )

    try:
        discovered = [t.tool_name for t in client.list_tools_sync()]
        ok, missing = validate_mcp_tools(discovered, REQUIRED_MCP_TOOLS)
        if not ok:
            return Check(
                "AWS MCP Server",
                BLOCKING,
                f"missing tools: {', '.join(missing)}",
                "the server surface changed — flag a facilitator",
                key="aws_mcp",
            )
        return Check(
            "AWS MCP Server",
            OK,
            f"reachable via proxy {AWS_MCP_PROXY_VERSION}, {len(discovered)} tools",
            key="aws_mcp",
        )
    except Exception as exc:  # noqa: BLE001
        return Check("AWS MCP Server", BLOCKING, type(exc).__name__, key="aws_mcp")
    finally:
        try:
            client.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass


def check_fixture(path: str) -> Check:
    """Confirm the fallback transcript exists and parses."""
    if not os.path.isfile(path):
        return Check(
            "Fixture fallback",
            DEGRADED,
            f"{path} not found",
            "flag a facilitator",
        )
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        n = sum(
            len(t.get("utterances", []))
            for c in data.get("conversations", [])
            for t in c.get("transcriptions", [])
        )
        if n == 0:
            return Check("Fixture fallback", DEGRADED, f"{path} has no utterances")
        return Check("Fixture fallback", OK, f"{os.path.basename(path)}, {n} utterances")
    except (OSError, json.JSONDecodeError) as exc:
        return Check("Fixture fallback", DEGRADED, f"unreadable: {exc}")


def escalate_no_viable_path(checks: list[Check]) -> None:
    """Escalate to blocking when neither live capture nor the fixture works.

    On their own, an unpaired Bee and a missing fixture are each survivable:
    either one leaves you a route to a notes file. Together they leave none, so
    the pair is blocking even though neither is individually. Reporting them as
    two warnings, then advising a fallback that does not exist, is worse than
    saying nothing.
    """
    by_key = {c.key: c for c in checks}
    bee = by_key.get("bee_auth")
    fixture = by_key.get("fixture_fallback")
    if not bee or not fixture:
        return
    if bee.status != OK and fixture.status != OK:
        fixture.status = BLOCKING
        fixture.fix = "flag a facilitator"
        fixture.detail += " — and Bee is unavailable, so there is no way to run"


def render(checks: list[Check], fixture: str) -> int:
    """Print the report. Returns the process exit code."""
    label = {OK: "[ok]", BLOCKING: "[FAIL]", DEGRADED: "[warn]"}

    print("\nBee Notetaker — preflight\n")
    width = max(len(c.name) for c in checks)
    for c in checks:
        print(f"  {label[c.status]:<7} {c.name:<{width}}   {c.detail}")
        if c.fix:
            print(f"  {'':<7} {'':<{width}}   fix:  {c.fix}")

    blocking = [c for c in checks if c.status == BLOCKING]
    degraded = [c for c in checks if c.status == DEGRADED]
    passed = len(checks) - len(blocking) - len(degraded)

    print()
    if not blocking and not degraded:
        print(f"All {len(checks)} checks passed. You are ready.")
        print("\nRun:  python reinvent_notetaker.py")
        return 0

    print(f"{passed} of {len(checks)} checks passed.")
    print()

    fixture_ok = any(
        c.key == "fixture_fallback" and c.status == OK for c in checks
    )
    if degraded:
        if fixture_ok:
            print("  Not blocking. Live capture from your own Bee is unavailable,")
            print("  but you can complete the whole workshop:")
            print(f"    python reinvent_notetaker.py --transcript-file {fixture}")
        else:
            print("  Not blocking, but note the warnings above.")
        print()
    if blocking:
        print("  Blocking. These must be fixed before you can run the agent:")
        for c in blocking:
            print(f"    - {c.name}: {c.detail}")
        print()
        print("  Flag a facilitator now rather than waiting.")
        return 1

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model to test-invoke.")
    parser.add_argument("--fixture", default=DEFAULT_FIXTURE, help="Fallback transcript.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip the checks that need network (Bedrock, AWS MCP Server).",
    )
    args = parser.parse_args()

    checks = [check_python(), check_dependencies(), check_node()]

    bee_cli, bee_auth = check_bee()
    checks += [bee_cli, bee_auth]

    creds, region = check_aws_credentials()
    checks += [creds, region]

    checks.append(check_uvx())

    if args.offline:
        print("\n(offline mode: skipping Bedrock and the AWS MCP Server)")
    else:
        checks.append(check_bedrock(args.model))
        checks.append(check_aws_mcp())

    checks.append(check_fixture(args.fixture))

    escalate_no_viable_path(checks)

    return render(checks, args.fixture)


if __name__ == "__main__":
    raise SystemExit(main())