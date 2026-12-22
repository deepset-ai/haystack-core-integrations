# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""Print the first failed step of a GitHub Actions run as JSON and expose it to Slack."""

import argparse
import json
import os
import re
import subprocess
from html import escape
from operator import itemgetter


def _extract_error_message(log: str) -> str | None:
    """Return one diagnostic line from a failed step, preferring the pytest summary."""
    # Step 1. Strip timestamps, colors and control characters while preserving lines and indentation.
    log = re.sub(r"(?m)^\d{4}-\d\d-\d\dT\S+Z |\x1b\[[\d;]*m", "", log)
    log = "".join(char for char in log.expandtabs() if char.isprintable() or char == "\n")

    # Python exceptions can appear on their own or with pytest's "E" prefix.
    exception_pattern = r"^(?:E +)?([\w.]+(?:Error|Exception): .+)"

    # Step 2. Take the first pytest failure from the summary and shorten the test name.
    summary = re.search(r"^(?:FAILED|ERROR) (.+?\.py::.+?) - (.+)$", log, re.MULTILINE)
    if summary:
        node, message = summary.groups()
        test = node.split("[", 1)[0].split("::")[-1]

        # Step 3. If Haystack wrapped another exception, prefer its explicit cause.
        if message.startswith(("haystack.", "haystack_integrations.")):
            label = node.split("::", 1)[1].replace("::", ".")
            # Split at pytest test headings, skipping separators between stack frames.
            for section in re.split(r"^_+ (?!_ )", log, flags=re.MULTILINE):
                if not section.startswith(f"{label} _"):
                    continue
                cause, chained, _ = section.partition("The above exception was the direct cause")
                errors = re.findall(exception_pattern, cause, re.MULTILINE)
                if chained and errors:
                    message = errors[-1]
                break
        return f"{test} - {message.strip()}"[:300]

    # Step 4. Without a pytest summary, use the last Python exception in the log.
    exceptions = re.findall(exception_pattern, log, re.MULTILINE)
    if exceptions:
        return exceptions[-1][:300]

    # Step 5. Try other diagnostics in priority order, taking the first match.
    for pattern in (
        # Git failures and dependency resolution conflicts.
        r"^ *(fatal: .+|cause: Because .+)",
        # Ruff rule codes, mypy diagnostics, generic errors and Docker daemon errors.
        r"^([A-Z]+\d{3,4} .+|.+: error: .+|(?i:error): .+|Error response from daemon: .+)",
        # GitHub Actions annotations, excluding exit summaries and Python raise statements.
        r"^##\[error\](?!Process completed|The process |Final attempt failed| +raise )(.+)",
    ):
        match = re.search(pattern, log, re.MULTILINE)
        if match:
            return match[1].strip()[:300]

    # Step 6. Omit the error message when no pattern matches.
    return None


def _failure_details(run_id: int, attempt: int | None) -> dict[str, str]:
    repo = os.getenv("GITHUB_REPOSITORY", "deepset-ai/haystack-core-integrations")
    run = f"repos/{repo}/actions/runs/{run_id}"
    if attempt is not None:
        run += f"/attempts/{attempt}"
    response = subprocess.check_output(["gh", "api", f"{run}/jobs?per_page=100"], timeout=30)
    for job in sorted(json.loads(response)["jobs"], key=itemgetter("id")):
        if job["conclusion"] != "failure":
            continue
        for step in job.get("steps") or []:
            if step["conclusion"] != "failure":
                continue
            details = {
                "workflow": job["workflow_name"],
                "job": job["name"],
                "step": step["name"],
                "url": f"{job['html_url']}#step:{step['number']}:1",
            }
            endpoint = f"repos/{repo}/actions/jobs/{job['id']}/steps/{step['number']}/logs"
            try:
                # Capture colored logs for parsing without printing them to the terminal.
                log = subprocess.check_output(
                    ["gh", "api", "--allow-escape-sequences", "-H", "X-GitHub-Api-Version: 2026-03-10", endpoint],
                    timeout=30,
                )
            except (subprocess.SubprocessError, OSError):
                # The step link is still useful if GitHub cannot serve the log.
                return details
            message = _extract_error_message(log.decode("utf-8-sig", errors="replace"))
            if message:
                details["error_message"] = message
            return details
    return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int)
    parser.add_argument("--attempt", type=int, help="Run attempt number (defaults to the latest)")
    args = parser.parse_args()
    failure = _failure_details(args.run_id, args.attempt)
    print(json.dumps(failure))

    if failure and "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            for field in ("job", "step", "error_message"):
                if field not in failure:
                    continue
                value = " ".join(failure[field].splitlines()).replace("```", "'''")
                print(f"{field}={escape(value, quote=False)}", file=output)
            print(f"url={failure['url']}", file=output)
