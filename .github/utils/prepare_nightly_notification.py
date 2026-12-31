# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare a Slack notification for a failed GitHub Actions run.

Report the first failed step, a representative error and, for scheduled runs,
the number of consecutive failures. Error extraction is heuristic. If GitHub
cannot serve the logs or history, the notification still links to the step.
"""

import argparse
import json
import os
import re
import subprocess
from html import escape
from operator import itemgetter

MAX_ERROR_LENGTH = 300

# Python exceptions can appear on their own or with pytest's "E" prefix.
EXCEPTION_PATTERN = r"^(?:E +)?([\w.]+(?:Error|Exception): .+)"

FALLBACK_ERROR_PATTERNS = (
    # Git failures and dependency resolution conflicts.
    r"^ *(fatal: .+|cause: Because .+)",
    # Ruff rule codes, mypy diagnostics, generic errors and Docker daemon errors.
    r"^([A-Z]+\d{3,4} .+|.+: error: .+|(?i:error): .+|Error response from daemon: .+)",
    # GitHub Actions annotations, excluding exit summaries and Python raise statements.
    r"^##\[error\](?!Process completed|The process |Final attempt failed| +raise )(.+)",
)

PROVIDER_ACCOUNT_INDICATORS = (
    # Billing and credits
    "insufficient credits",
    "credit limit exceeded",
    "requires more credits",
    "billing hard limit",
    "billing is not enabled",
    "credit balance is too low",
    # Quota and plan limits
    "exceeded your current quota",
    "insufficient_quota",
    "reached your specified api usage limits",
    "exceeds your plan's set usage limit",
    # Invalid or expired credentials
    "authorization failed",
    "invalid token",
    "invalid api key",
    "invalid x-api-key",
    "incorrect api key",
    "api key not valid",
    "api key has expired",
    "api key expired",
    "api key revoked",
    "reported as leaked",
)


def prepare_notification(run_id: int, attempt: int | None) -> dict[str, str | int]:
    """Write the Slack payload in GitHub Actions and return the details for local inspection."""
    repo = os.getenv("GITHUB_REPOSITORY", "deepset-ai/haystack-core-integrations")
    failed_step = find_failed_step(repo, run_id, attempt)
    if not failed_step:
        return {}

    job, step = failed_step
    details: dict[str, str | int] = {
        "workflow": job["workflow_name"],
        "job": job["name"],
        "step": step["name"],
        "url": f"{job['html_url']}#step:{step['number']}:1",
    }

    if os.getenv("GITHUB_EVENT_NAME") == "schedule":
        workflow_ref = os.environ["GITHUB_WORKFLOW_REF"]
        workflow = workflow_ref.partition("@")[0].rsplit("/", 1)[-1]
        count = count_consecutive_failures(repo, workflow, run_id)
        if count is not None:
            details["consecutive_failures"] = count

    # Capture colored logs for parsing
    endpoint = f"repos/{repo}/actions/jobs/{job['id']}/steps/{step['number']}/logs"
    try:
        log = subprocess.check_output(
            ["gh", "api", "--allow-escape-sequences", "-H", "X-GitHub-Api-Version: 2026-03-10", endpoint],
            timeout=30,
        )
        message = extract_error_message(log.decode("utf-8-sig", errors="replace"))
    except subprocess.SubprocessError:
        message = None

    if message:
        # Check the full message for account issues
        normalized = message.lower()
        if any(indicator in normalized for indicator in PROVIDER_ACCOUNT_INDICATORS):
            details["reason"] = "🔑 Provider account issue"
        if len(message) > MAX_ERROR_LENGTH:
            message = message[: MAX_ERROR_LENGTH - 3] + "..."
        details["error_message"] = message

    if "GITHUB_OUTPUT" in os.environ:
        title = os.environ["SLACK_TITLE"]
        blocks = build_slack_blocks(details, title, mention_channel=os.getenv("MENTION_CHANNEL") == "true")
        payload = {"text": title, "blocks": blocks}
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"payload={json.dumps(payload)}", file=output)

    return details


def find_failed_step(repo: str, run_id: int, attempt: int | None) -> tuple[dict, dict] | None:
    """Return the first failed job and step in job ID order."""
    run = f"repos/{repo}/actions/runs/{run_id}"
    if attempt is not None:
        run += f"/attempts/{attempt}"
    response = subprocess.check_output(["gh", "api", f"{run}/jobs?per_page=100"], timeout=30)
    for job in sorted(json.loads(response)["jobs"], key=itemgetter("id")):
        if job["conclusion"] != "failure":
            continue
        for step in job.get("steps") or []:
            if step["conclusion"] == "failure":
                return job, step
    return None


def count_consecutive_failures(repo: str, workflow: str, run_id: int) -> int | str | None:
    """Count failed scheduled runs through this run"""
    endpoint = f"repos/{repo}/actions/workflows/{workflow}/runs?event=schedule&per_page=100"
    try:
        history = json.loads(subprocess.check_output(["gh", "api", endpoint], timeout=30))
    except subprocess.SubprocessError:
        return None

    runs = history["workflow_runs"]
    count = 0
    for run in sorted(runs, key=itemgetter("run_number"), reverse=True):
        if run["id"] == run_id:
            # The notification job is still running, so GitHub hasn't marked this run as failed yet.
            count = 1
        elif count and run["conclusion"] == "success":
            return count
        elif count and run["conclusion"] == "failure":
            count += 1
    if not count:
        return None
    return f"{count}+" if history["total_count"] > len(runs) else count


def extract_error_message(log: str) -> str | None:
    """Return one diagnostic line from a failed step, preferring the pytest summary."""
    # Step 1. Strip timestamps, colors and control characters while preserving lines and indentation.
    log = re.sub(r"(?m)^\d{4}-\d\d-\d\dT\S+Z |\x1b\[[\d;]*m", "", log)
    log = "".join(char for char in log.expandtabs() if char.isprintable() or char == "\n")

    # Step 2. Take the first pytest failure from the summary and shorten the test name.
    summary = re.search(r"^(?:FAILED|ERROR) (.+?\.py::.+?) - (.+)$", log, re.MULTILINE)
    if summary:
        node, message = summary.groups()
        test = node.split("[", 1)[0].split("::")[-1]

        # Step 3. If Haystack wrapped another exception, prefer its explicit cause.
        if message.startswith(("haystack.", "haystack_integrations.")):
            label = node.split("::", 1)[1].replace("::", ".")
            for section in re.split(r"^_+ (?!_ )", log, flags=re.MULTILINE):
                if not section.startswith(f"{label} _"):
                    continue
                cause, chained, _ = section.partition("The above exception was the direct cause")
                errors = re.findall(EXCEPTION_PATTERN, cause, re.MULTILINE)
                if chained and errors:
                    message = errors[-1]
                break
        return f"{test} - {message.strip()}"

    # Step 4. Without a pytest summary, use the last Python exception in the log.
    exceptions = re.findall(EXCEPTION_PATTERN, log, re.MULTILINE)
    if exceptions:
        return exceptions[-1]

    # Step 5. Try other diagnostics in priority order, taking the first match.
    for pattern in FALLBACK_ERROR_PATTERNS:
        match = re.search(pattern, log, re.MULTILINE)
        if match:
            return match[1].strip()

    return None


def build_slack_blocks(details: dict[str, str | int], title: str, *, mention_channel: bool) -> list[dict[str, object]]:
    """Build the Slack notification, omitting unavailable details."""

    def mrkdwn(text: str) -> dict[str, str]:
        return {"type": "mrkdwn", "text": text}

    header = f"<!channel>\n{title}" if mention_channel else title
    blocks: list[dict[str, object]] = [
        {"type": "section", "text": mrkdwn(header)},
        {"type": "divider"},
    ]

    fields = []
    if count := details.get("consecutive_failures"):
        fields.append(mrkdwn(f"🔁 *Consecutive failed runs:* {count}"))
    if reason := details.get("reason"):
        if not fields:
            fields.append(mrkdwn("\u200b"))  # Keep the reason on the right when history is unavailable.
        fields.append(mrkdwn(f"*{reason}*"))
    if fields:
        blocks.append({"type": "section", "fields": fields})

    job = escape(str(details["job"]), quote=False)
    step = escape(str(details["step"]), quote=False)
    blocks.append({"type": "section", "fields": [mrkdwn(f"*Job*\n{job}"), mrkdwn(f"*Step*\n{step}")]})
    if message := details.get("error_message"):
        error = escape(str(message), quote=False).replace("```", "'''")
        blocks.append({"type": "section", "text": mrkdwn(f"*Error*\n```{error}```")})
    blocks.append({"type": "context", "elements": [mrkdwn(f"<{details['url']}|View logs>")]})
    return blocks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int)
    parser.add_argument("--attempt", type=int, help="Run attempt number (defaults to the latest)")
    args = parser.parse_args()
    details = prepare_notification(args.run_id, args.attempt)
    if "GITHUB_OUTPUT" not in os.environ:
        print(json.dumps(details))
