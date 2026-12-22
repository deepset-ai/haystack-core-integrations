# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""Print the first failed step of a GitHub Actions run as JSON and expose it to Slack."""

import argparse
import json
import os
import subprocess
from html import escape
from operator import itemgetter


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
            if step["conclusion"] == "failure":
                return {
                    "workflow": job["workflow_name"],
                    "job": job["name"],
                    "step": step["name"],
                    "url": f"{job['html_url']}#step:{step['number']}:1",
                }
    return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int)
    parser.add_argument("--attempt", type=int, help="Run attempt number (defaults to the latest)")
    args = parser.parse_args()
    failure = _failure_details(args.run_id, args.attempt)
    print(json.dumps(failure))

    if failure and "GITHUB_OUTPUT" in os.environ:
        details = f"`{failure['step']}` · {failure['job']}"
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print("details=" + escape(" ".join(details.splitlines()), quote=False), file=output)
            print(f"url={failure['url']}", file=output)
