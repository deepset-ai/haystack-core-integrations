# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Release the integrations touched by a merged pull request that carries a release label.

Used by the workflow `CI_release_on_label.yml`, one subcommand per step. The script only reads from GitHub, PyPI
and the local clone. Creating the release tag is left to the workflow.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from unreleased_changes import BUMPS, REPO_URL, bump_version, last_release_tag, slack_escape, unreleased_commits

_RELEASE_LABELS = {"release:patch": "patch", "release:minor": "minor", "release:major": "major"}
# The roles that may push release tags by hand, see the repository ruleset "Release Tags"
_RELEASE_ROLES = {"maintain", "admin"}
# A release label on a PR that touches more integrations than this is most likely a mistake
_MAX_INTEGRATIONS = 5
_PACKAGED_FILE_REGEX = re.compile(r"^integrations/([a-zA-Z0-9_]+)/(?:src/|pyproject\.toml$)")

_FAILURE_FILE = Path("release_failure.txt")
_SLACK_PAYLOAD_FILE = Path("slack_payload.json")
_POLL_SECONDS = 30
# How long a workflow run may take to show up after the push that triggers it
_RUN_APPEARS_WITHIN_MINUTES = 10


class Refusal(Exception):
    """A release is not started or did not complete, for a reason that the maintainers need to read."""


def _run(*command: str, repo_root: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=repo_root, capture_output=True, text=True, check=False)


def _gh_api(endpoint: str, *, jq: str | None = None, paginate: bool = False) -> str:
    command = ["gh", "api", endpoint]
    if paginate:
        command.append("--paginate")
    if jq:
        command += ["--jq", jq]
    result = _run(*command)
    if result.returncode != 0:
        msg = f"gh api {endpoint} failed: {result.stderr.strip()}"
        raise RuntimeError(msg)
    return result.stdout


def _set_outputs(**outputs: str) -> None:
    for name, value in outputs.items():
        print(f"{name}={value}")
    if output_path := os.environ.get("GITHUB_OUTPUT"):
        with open(output_path, "a") as f:
            for name, value in outputs.items():
                print(f"{name}={value}", file=f)


def _summarize(text: str) -> None:
    print(text)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a") as f:
            print(text + "\n", file=f)


def _mention(login: str) -> str:
    """Mention a GitHub user on Slack if their Slack member ID is known, else just name them."""
    try:
        slack_ids = json.loads(os.environ.get("SLACK_USER_IDS") or "{}")
    except json.JSONDecodeError:
        slack_ids = {}
    slack_ids = {str(key).lower(): value for key, value in slack_ids.items()}
    if slack_id := slack_ids.get(login.lower()):
        return f"<@{slack_id}>"
    return f"@{login}"


def _pr_link(pr_number: int) -> str:
    return f"<{REPO_URL}/pull/{pr_number}|#{pr_number}>"


def _run_link() -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    return f"<{server}/{repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}|Workflow run>"


def _write_slack_payload(text: str) -> None:
    payload = {"text": text, "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]}
    _SLACK_PAYLOAD_FILE.write_text(json.dumps(payload, indent=2))
    _summarize("Slack message:\n\n```\n" + text + "\n```")


def _merged_pull_request(repo: str, *, sha: str, pr_number: int | None) -> dict | None:
    if pr_number is not None:
        pull = json.loads(_gh_api(f"repos/{repo}/pulls/{pr_number}"))
        return pull if pull.get("merged_at") else None
    pulls = json.loads(_gh_api(f"repos/{repo}/commits/{sha}/pulls"))
    return next((pull for pull in pulls if pull.get("merged_at") and pull.get("merge_commit_sha") == sha), None)


def _labeler(repo: str, *, pr_number: int, label: str) -> str | None:
    """Return the login of the user who added `label` most recently."""
    jq = f'.[] | select(.event == "labeled" and .label.name == "{label}") | [.created_at, .actor.login] | @tsv'
    events = _gh_api(f"repos/{repo}/issues/{pr_number}/events?per_page=100", jq=jq, paginate=True)
    lines = sorted(line for line in events.splitlines() if line.strip())
    return lines[-1].split("\t")[1] if lines else None


def _role(repo: str, *, login: str) -> str:
    endpoint = f"repos/{repo}/collaborators/{urllib.parse.quote(login, safe='')}/permission"
    return _gh_api(endpoint, jq=".role_name").strip()


def _touched_integrations(repo: str, *, pr_number: int, sha: str, repo_root: Path) -> list[str]:
    """Return the integrations whose packaged files are changed by the pull request and that exist at `sha`."""
    files = _gh_api(f"repos/{repo}/pulls/{pr_number}/files?per_page=100", jq=".[].filename", paginate=True)
    names = {match[1] for file in files.splitlines() if (match := _PACKAGED_FILE_REGEX.match(file))}
    existing = []
    for name in sorted(names):
        pyproject = f"{sha}:integrations/{name}/pyproject.toml"
        if _run("git", "cat-file", "-e", pyproject, repo_root=repo_root).returncode == 0:
            existing.append(name)
    return existing


def plan(repo: str, *, repo_root: Path, sha: str, pr_number: int | None) -> None:
    """
    Decide if the merged pull request asks for a release, of which integrations and on whose behalf.

    Sets the step outputs `integrations` (JSON list, empty if there is nothing to release), `bump`, `requester`,
    `pr_number`, `sha` and `refused`. A refused request also gets a Slack message.
    """
    pull = _merged_pull_request(repo, sha=sha, pr_number=pr_number)
    if pull is None:
        if pr_number is not None:
            msg = f"The pull request #{pr_number} is not merged."
            raise RuntimeError(msg)
        print(f"No merged pull request found for {sha}. Nothing to do.")
        _set_outputs(integrations="[]", refused="false")
        return

    number = pull["number"]
    merge_sha = pull["merge_commit_sha"]
    labels = sorted(label["name"] for label in pull["labels"] if label["name"] in _RELEASE_LABELS)
    if not labels:
        print(f"The pull request #{number} has no release label. Nothing to do.")
        _set_outputs(integrations="[]", refused="false")
        return

    requester = None
    try:
        if len(labels) > 1:
            msg = f"It has several release labels ({', '.join(labels)}). Keep one of them."
            raise Refusal(msg)
        label = labels[0]
        requester = _labeler(repo, pr_number=number, label=label)
        role = _role(repo, login=requester) if requester else None
        if role not in _RELEASE_ROLES:
            msg = (
                f"The label was added by {requester or 'an unknown user'} (role: {role or 'none'}). Only users with "
                "the `maintain` or `admin` role can release: one of them has to remove the label, add it again "
                "and re-run all jobs of the workflow run."
            )
            raise Refusal(msg)
        integrations = _touched_integrations(repo, pr_number=number, sha=merge_sha, repo_root=repo_root)
        if not integrations:
            msg = "It does not change the `src` folder or the `pyproject.toml` of any integration."
            raise Refusal(msg)
        if len(integrations) > _MAX_INTEGRATIONS:
            msg = (
                f"It changes {len(integrations)} integrations. Releases with a label are limited to "
                f"{_MAX_INTEGRATIONS} integrations per pull request."
            )
            raise Refusal(msg)
    except Refusal as refusal:
        by = f" set by {_mention(requester)}" if requester else ""
        text = f":no_entry: No release for {_pr_link(number)} ({', '.join(f'`{label}`' for label in labels)}{by})\n"
        _write_slack_payload(f"{text}{refusal}\n{_run_link()}")
        _set_outputs(integrations="[]", refused="true")
        return

    _summarize(
        f"Pull request #{number} has the label `{label}`, added by @{requester} (role `{role}`).\n\n"
        f"Integrations to release from {merge_sha}: {', '.join(integrations)}"
    )
    _set_outputs(
        integrations=json.dumps(integrations),
        bump=_RELEASE_LABELS[label],
        requester=requester,
        pr_number=str(number),
        sha=merge_sha,
        refused="false",
    )


def package_name(name: str, *, repo_root: Path, sha: str) -> str:
    pyproject = _run("git", "show", f"{sha}:integrations/{name}/pyproject.toml", repo_root=repo_root)
    pyproject.check_returncode()
    return tomllib.loads(pyproject.stdout)["project"]["name"]


def _latest_pypi_version(package: str) -> str | None:
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=30) as response:
            return json.load(response)["info"]["version"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def check(name: str, *, bump: str, sha: str, repo_root: Path) -> None:
    """
    Make sure that releasing the integration at `sha` with `bump` is safe and compute the version.

    Sets the step outputs `package`, `version` and `tag`.

    :raises Refusal: If the release must not be started.
    """
    package = package_name(name, repo_root=repo_root, sha=sha)
    _set_outputs(package=package)

    latest = _latest_pypi_version(package)
    if latest is None:
        msg = f"{package} is not on PyPI yet. The first release of an integration has to be done by hand."
        raise Refusal(msg)
    if not re.fullmatch(r"\d+\.\d+\.\d+", latest):
        # the release workflow only validates versions that follow X.Y.Z
        msg = f"The latest version of {package} on PyPI is {latest}, which is not of the form X.Y.Z. Release by hand."
        raise Refusal(msg)

    # Comparing the two rules out that a newer commit was released already,
    # and that an earlier release left a tag behind without publishing the package.
    last_tag = last_release_tag(name, repo_root=repo_root, ref=sha)
    if last_tag != f"integrations/{name}-v{latest}":
        msg = (
            f"The latest version of {package} on PyPI is {latest}, but the highest release tag at the merge "
            f"commit is {last_tag or 'missing'}. Either a newer commit was released already or an earlier "
            "release did not complete. Check and release by hand if needed."
        )
        raise Refusal(msg)

    commits = unreleased_commits(name, tag=last_tag, repo_root=repo_root, ref=sha)
    if not commits:
        msg = f"There are no unreleased changes of {name} up to the merge commit."
        raise Refusal(msg)
    too_big = [commit for commit in commits if BUMPS.index(commit.bump) > BUMPS.index(bump)]
    if too_big:
        needed = max((commit.bump for commit in too_big), key=BUMPS.index)
        subjects = "\n".join(f"• {commit.subject.strip()}{commit.note}" for commit in too_big)
        msg = (
            f"`release:{bump}` is too low. The unreleased changes of {name} since {latest} call for at least a "
            f"{needed} release:\n{subjects}\n"
            "Change the label and re-run all jobs of the workflow run, or release by hand."
        )
        raise Refusal(msg)

    version = bump_version(latest, bump=bump)
    if version is None:
        msg = f"Cannot compute the version that follows {latest}. Release by hand."
        raise Refusal(msg)
    tag = f"integrations/{name}-v{version}"
    if _run("git", "rev-parse", "--quiet", "--verify", f"refs/tags/{tag}", repo_root=repo_root).returncode == 0:
        msg = f"The tag {tag} exists already."
        raise Refusal(msg)

    _summarize(f"{package}: {latest} → {version}, tag `{tag}` on {sha}")
    _set_outputs(version=version, tag=tag)


def wait_run(
    repo: str, *, workflow: str, head_sha: str, event: str | None, head_branch: str | None, timeout_minutes: int
) -> None:
    """
    Wait until the run of `workflow` for a commit has completed.

    :raises Refusal: If the run does not show up, does not succeed or takes too long.
    """
    started = time.monotonic()
    what = f"`{workflow}`" + (f" for {head_branch}" if head_branch else "")
    while True:
        runs = json.loads(_gh_api(f"repos/{repo}/actions/workflows/{workflow}/runs?head_sha={head_sha}&per_page=50"))
        matching = [
            run
            for run in runs["workflow_runs"]
            if (event is None or run["event"] == event) and (head_branch is None or run["head_branch"] == head_branch)
        ]
        waited_minutes = (time.monotonic() - started) / 60
        if not matching:
            if waited_minutes > _RUN_APPEARS_WITHIN_MINUTES:
                msg = f"No run of {what} was started for the commit {head_sha}."
                raise Refusal(msg)
            print(f"Waiting for the run of {what} to start...")
        else:
            run = max(matching, key=lambda run: run["created_at"])
            if run["status"] == "completed":
                if run["conclusion"] == "success":
                    print(f"The run of {what} succeeded: {run['html_url']}")
                    return
                msg = f"The run of {what} ended with `{run['conclusion']}`: {run['html_url']}"
                raise Refusal(msg)
            if waited_minutes > timeout_minutes:
                msg = f"The run of {what} did not complete within {timeout_minutes} minutes: {run['html_url']}"
                raise Refusal(msg)
            print(f"The run of {what} is {run['status']}...")
        time.sleep(_POLL_SECONDS)


def slack(
    *, package: str, version: str, bump: str, pr_number: int, requester: str, status: str, dry_run: bool
) -> None:
    """Write the Slack message about the outcome of a release to `slack_payload.json`."""
    what = f"*{package} {version}*" if version else f"*{package}*"
    request = f"{_pr_link(pr_number)} with `release:{bump}`, requested by {_mention(requester)}"
    if status == "success" and dry_run:
        text = f":test_tube: Dry run: would release {what} · {request}"
    elif status == "success":
        pypi = f"<https://pypi.org/project/{package}/{version}/|PyPI>"
        text = f":white_check_mark: {what} released · {pypi} · {request}"
    else:
        reason = _FAILURE_FILE.read_text().strip() if _FAILURE_FILE.exists() else f"The release job ended as {status}."
        text = f":red_circle: Release of {what} did not complete · {request}\n{slack_escape(reason)}\n{_run_link()}"
    _write_slack_payload(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="Find out what a merged pull request asks to release")
    plan_parser.add_argument("--sha", required=True, help="Merge commit on main")
    plan_parser.add_argument("--pr", type=int, help="Number of a merged pull request, takes precedence over --sha")

    check_parser = subparsers.add_parser("check", help="Check that a release is safe and compute its version")
    check_parser.add_argument("--integration", required=True)
    check_parser.add_argument("--bump", required=True, choices=["patch", "minor", "major"])
    check_parser.add_argument("--sha", required=True)

    wait_parser = subparsers.add_parser("wait-run", help="Wait for the run of a workflow for a commit")
    wait_parser.add_argument("--workflow", required=True, help="File name of the workflow")
    wait_parser.add_argument("--head-sha", required=True)
    wait_parser.add_argument("--event")
    wait_parser.add_argument("--head-branch")
    wait_parser.add_argument("--timeout-minutes", type=int, default=60)

    slack_parser = subparsers.add_parser("slack", help="Write the Slack message about the outcome of a release")
    slack_parser.add_argument("--package", required=True)
    slack_parser.add_argument("--version", default="")
    slack_parser.add_argument("--bump", required=True)
    slack_parser.add_argument("--pr", required=True, type=int)
    slack_parser.add_argument("--requester", required=True)
    slack_parser.add_argument("--status", required=True, help="Status of the release job")

    args = parser.parse_args()
    repo = os.environ.get("GITHUB_REPOSITORY", "deepset-ai/haystack-core-integrations")
    repo_root = Path(__file__).resolve().parents[2]

    try:
        if args.command == "plan":
            plan(repo, repo_root=repo_root, sha=args.sha, pr_number=args.pr)
        elif args.command == "check":
            check(args.integration, bump=args.bump, sha=args.sha, repo_root=repo_root)
        elif args.command == "wait-run":
            wait_run(
                repo,
                workflow=args.workflow,
                head_sha=args.head_sha,
                event=args.event,
                head_branch=args.head_branch,
                timeout_minutes=args.timeout_minutes,
            )
        else:
            slack(
                package=args.package,
                version=args.version,
                bump=args.bump,
                pr_number=args.pr,
                requester=args.requester,
                status=args.status,
                dry_run=os.environ.get("DRY_RUN") == "true",
            )
    except Refusal as refusal:
        # the step that writes the Slack message picks the reason up from this file
        _FAILURE_FILE.write_text(str(refusal))
        first_line, _, rest = str(refusal).partition("\n")
        print(f"::error::{first_line}")
        if rest:
            print(rest)
        sys.exit(1)


if __name__ == "__main__":
    main()
