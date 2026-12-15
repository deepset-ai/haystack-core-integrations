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
# A squash merge ends the commit subject with the number of the pull request
_PR_NUMBER_REGEX = re.compile(r"\(#(\d+)\)$")

_FAILURE_FILE = Path("release_failure.txt")
_SLACK_PAYLOAD_FILE = Path("slack_payload.json")
# Slack rejects section blocks with more than 3000 characters
_MAX_REASON_LENGTH = 2000
_MAX_LISTED_COMMITS = 5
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
    if not isinstance(slack_ids, dict):
        slack_ids = {}
    slack_ids = {str(key).lower(): value for key, value in slack_ids.items()}
    if slack_id := slack_ids.get(login.lower()):
        return f"<@{slack_id}>"
    return f"@{login}"


def _pr_link(pr_number: int) -> str:
    return f"<{REPO_URL}/pull/{pr_number}|#{pr_number}>"


def _write_slack_payload(text: str, *, reason: str | None = None) -> None:
    """Write a Slack message. A reason is shortened if needed and followed by a link to the workflow run."""
    if reason is not None:
        # escaping makes the text longer, so the limit applies to the escaped text
        reason = slack_escape(reason)
        if len(reason) > _MAX_REASON_LENGTH:
            reason = re.sub(r"&[a-z]*$", "", reason[:_MAX_REASON_LENGTH]) + "…"
        server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        repo = os.environ.get("GITHUB_REPOSITORY", "")
        run_url = f"{server}/{repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
        text = f"{text}\n{reason}\n<{run_url}|Workflow run>"
    payload = {"text": text, "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]}
    _SLACK_PAYLOAD_FILE.write_text(json.dumps(payload, indent=2))
    _summarize("Slack message:\n\n```\n" + text + "\n```")


def _pull_request_number(repo: str, *, sha: str, repo_root: Path) -> int | None:
    """Return the number of the pull request that was merged as `sha`, or None if there is no sign of one."""
    pulls = json.loads(_gh_api(f"repos/{repo}/commits/{sha}/pulls"))
    for pull in pulls:
        if pull.get("merge_commit_sha") == sha:
            return pull["number"]
    # GitHub may not list the pull request yet right after the merge
    subject = _run("git", "log", "-1", "--format=%s", sha, repo_root=repo_root).stdout.strip()
    match = _PR_NUMBER_REGEX.search(subject)
    return int(match[1]) if match else None


def _release_labels(pull: dict) -> list[str]:
    return sorted(label["name"] for label in pull["labels"] if label["name"] in _RELEASE_LABELS)


def _labeler(repo: str, *, pr_number: int, label: str) -> str | None:
    """Return the login of the user who added `label` most recently."""
    jq = f'.[] | select(.event == "labeled" and .label.name == "{label}") | [.created_at, .actor.login] | @tsv'
    events = _gh_api(f"repos/{repo}/issues/{pr_number}/events?per_page=100", jq=jq, paginate=True)
    lines = sorted(line for line in events.splitlines() if line.strip())
    return lines[-1].split("\t")[1] if lines else None


def _role(repo: str, *, login: str) -> str:
    endpoint = f"repos/{repo}/collaborators/{urllib.parse.quote(login, safe='')}/permission"
    return _gh_api(endpoint, jq=".role_name").strip()


def _check_roles(repo: str, *, pull: dict, requester: str | None) -> None:
    """
    Make sure that the label was added and the pull request was merged by users who may release.

    The label alone is not enough: commits can be pushed after it was added, and users who cannot release can merge.

    :raises Refusal: If the user who added the label or the user who merged lacks the `maintain` or `admin` role.
    """
    role = _role(repo, login=requester) if requester else None
    if role not in _RELEASE_ROLES:
        msg = (
            f"The label was added by {requester or 'an unknown user'} (role: {role or 'none'}). Only users with "
            "the `maintain` or `admin` role can release: one of them has to remove the label, add it again "
            "and re-run all jobs of the workflow run."
        )
        raise Refusal(msg)
    merger = (pull.get("merged_by") or {}).get("login")
    merger_role = role if merger == requester else _role(repo, login=merger) if merger else None
    if merger_role not in _RELEASE_ROLES:
        msg = (
            f"The pull request was merged by {merger or 'an unknown user'} (role: {merger_role or 'none'}). "
            "A release with a label needs a merge by a user with the `maintain` or `admin` role, who has seen "
            "the final changes. Release by hand."
        )
        raise Refusal(msg)


def _touched_integrations(*, sha: str, repo_root: Path) -> list[str]:
    """
    Return the integrations whose packaged files are changed by the commit `sha` and that exist at `sha`.

    The repository only allows squash merges, so the merge commit of a pull request holds all its changes.

    :raises RuntimeError: If git cannot compare the commit with its parent.
    """
    # --no-renames: a file moved out of an integration changes that integration too
    diff = _run("git", "diff", "--name-only", "--no-renames", f"{sha}^1", sha, repo_root=repo_root)
    if diff.returncode != 0:
        msg = f"git diff failed for {sha}: {diff.stderr.strip()}"
        raise RuntimeError(msg)
    names = {match[1] for file in diff.stdout.splitlines() if (match := _PACKAGED_FILE_REGEX.match(file))}
    existing = []
    for name in sorted(names):
        # ls-tree only reads the tree. In a partial clone, a file that cannot be fetched must not look like a
        # missing one
        pyproject = f"integrations/{name}/pyproject.toml"
        if _run("git", "ls-tree", "--name-only", sha, pyproject, repo_root=repo_root).stdout.strip():
            existing.append(name)
    return existing


def package_name(name: str, *, repo_root: Path, sha: str) -> str:
    """
    Return the name of the Python package of an integration.

    :param name: Folder of the integration.
    :param repo_root: Root of the clone.
    :param sha: Commit to read the `pyproject.toml` of the integration from.
    """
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


def _released_from(name: str, *, sha: str, repo_root: Path) -> str | None:
    """Return the tag of the latest version on PyPI if it points at `sha`, else None."""
    tags = _run("git", "tag", "--points-at", sha, "--list", f"integrations/{name}-v[0-9]*", repo_root=repo_root)
    if not tags.stdout.split():
        return None
    latest = _latest_pypi_version(package_name(name, repo_root=repo_root, sha=sha))
    tag = f"integrations/{name}-v{latest}"
    return tag if tag in tags.stdout.split() else None


def plan(repo: str, *, repo_root: Path, sha: str, pr_number: int | None) -> None:
    """
    Decide if a merged pull request asks for a release, of which integrations and on whose behalf.

    Sets the step outputs `integrations` (JSON list, empty if there is nothing to release), `bump`, `requester`,
    `pr_number`, `sha` and `refused`. A refused request also gets a Slack message.

    :param repo: The repository as `owner/name`.
    :param repo_root: Root of the clone, with the full history and the tags.
    :param sha: The pushed commit on main. Ignored if `pr_number` is given.
    :param pr_number: Number of a merged pull request to look at instead of the one that was merged as `sha`.
    :raises RuntimeError: If `pr_number` was not merged into the default branch, or if the pull request named in
        the subject of `sha` has a release label but GitHub does not report `sha` as its merge commit.
    """
    number = pr_number if pr_number is not None else _pull_request_number(repo, sha=sha, repo_root=repo_root)
    if number is None:
        print(f"No pull request found for {sha}. Nothing to do.")
        _set_outputs(integrations="[]", refused="false")
        return

    pull = json.loads(_gh_api(f"repos/{repo}/pulls/{number}"))
    labels = _release_labels(pull)
    merged_into_main = bool(pull.get("merged_at")) and pull["base"]["ref"] == pull["base"]["repo"]["default_branch"]
    if pr_number is not None and not merged_into_main:
        msg = f"The pull request #{number} was not merged into {pull['base']['repo']['default_branch']}."
        raise RuntimeError(msg)
    if pr_number is None and (not merged_into_main or pull["merge_commit_sha"] != sha):
        if labels:
            msg = (
                f"The pull request #{number} has a release label, but GitHub does not report {sha} as its merge "
                "commit. Start the workflow by hand with the number of the pull request."
            )
            raise RuntimeError(msg)
        print(f"The commit {sha} is not the merge commit of the pull request #{number}. Nothing to do.")
        _set_outputs(integrations="[]", refused="false")
        return
    if not labels:
        print(f"The pull request #{number} has no release label. Nothing to do.")
        _set_outputs(integrations="[]", refused="false")
        return

    merge_sha = pull["merge_commit_sha"]
    requester = None
    try:
        if len(labels) > 1:
            msg = f"It has several release labels ({', '.join(labels)}). Keep one of them."
            raise Refusal(msg)
        label = labels[0]
        requester = _labeler(repo, pr_number=number, label=label)
        _check_roles(repo, pull=pull, requester=requester)
        integrations = _touched_integrations(sha=merge_sha, repo_root=repo_root)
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
        text = f":no_entry: No release for {_pr_link(number)} ({', '.join(f'`{label}`' for label in labels)}{by})"
        _write_slack_payload(text, reason=str(refusal))
        _set_outputs(integrations="[]", refused="true")
        return

    # After a re-run of all jobs, the integrations that were released by the earlier attempt are left out
    released = {name: tag for name in integrations if (tag := _released_from(name, sha=merge_sha, repo_root=repo_root))}
    integrations = [name for name in integrations if name not in released]
    _summarize(
        f"Pull request #{number} has the label `{label}`, added by @{requester}.\n\n"
        f"Integrations to release from {merge_sha}: {', '.join(integrations) or 'none'}"
        + (f"\n\nReleased from this commit already: {', '.join(released.values())}" if released else "")
    )
    _set_outputs(
        integrations=json.dumps(integrations),
        bump=_RELEASE_LABELS[label],
        requester=requester,
        pr_number=str(number),
        sha=merge_sha,
        refused="false",
    )


def check(name: str, *, repo: str, pr_number: int, bump: str, sha: str, repo_root: Path) -> None:
    """
    Make sure that releasing an integration is still wanted and safe, and compute the version.

    Sets the step outputs `package`, `version` and `tag`.

    :param name: Folder of the integration.
    :param repo: The repository as `owner/name`.
    :param pr_number: The pull request that asks for the release.
    :param bump: The requested bump: `patch`, `minor` or `major`.
    :param sha: The merge commit to release from.
    :param repo_root: Root of the clone, with the full history and the tags.
    :raises Refusal: If the pull request does not carry exactly the label `release:<bump>` any more, or the label
        or the merge is not by a maintainer. If the release workflow would look for another package name. If the
        package is not on PyPI or its latest version is not X.Y.Z. If the latest version on PyPI is not the highest
        release tag of the integration, overall and at `sha`. If nothing is unreleased at `sha`, or an unreleased
        commit calls for a bigger bump than `bump`. If the tag of the new version exists.
    """
    pull = json.loads(_gh_api(f"repos/{repo}/pulls/{pr_number}"))
    label = f"release:{bump}"
    labels = _release_labels(pull)
    if labels != [label]:
        msg = f"The pull request no longer has exactly the label `{label}` (release labels now: {labels or 'none'})."
        raise Refusal(msg)
    _check_roles(repo, pull=pull, requester=_labeler(repo, pr_number=pr_number, label=label))

    package = package_name(name, repo_root=repo_root, sha=sha)
    _set_outputs(package=package)
    expected_package = f"{name.replace('_', '-')}-haystack"
    if package != expected_package:
        msg = (
            f"The release workflow looks for `{expected_package}` on PyPI (`validate_version.py`), but the package "
            f"of {name} is `{package}`. The release would fail at the version check."
        )
        raise Refusal(msg)

    latest = _latest_pypi_version(package)
    if latest is None:
        msg = f"{package} is not on PyPI yet. The first release of an integration has to be done by hand."
        raise Refusal(msg)
    if not re.fullmatch(r"\d+\.\d+\.\d+", latest):
        # the release workflow only validates versions that follow X.Y.Z
        msg = f"The latest version of {package} on PyPI is {latest}, which is not of the form X.Y.Z. Release by hand."
        raise Refusal(msg)

    # A higher tag anywhere means that another release is under way or did not complete.
    # A lower tag at the merge commit means that a newer commit was released already.
    latest_tag = f"integrations/{name}-v{latest}"
    newest_tag = last_release_tag(name, repo_root=repo_root, ref=None)
    if newest_tag != latest_tag:
        msg = (
            f"The latest version of {package} on PyPI is {latest}, but the newest release tag is "
            f"{newest_tag or 'missing'}. "
            "Another release is under way or did not complete. Check and release by hand if needed."
        )
        raise Refusal(msg)
    last_tag = last_release_tag(name, repo_root=repo_root, ref=sha)
    if last_tag != latest_tag:
        msg = (
            f"The latest version of {package} on PyPI is {latest}, but the highest release tag at the merge "
            f"commit is {last_tag or 'missing'}. A newer commit was released already."
        )
        raise Refusal(msg)

    commits = unreleased_commits(name, tag=last_tag, repo_root=repo_root, ref=sha)
    if not commits:
        msg = f"There are no unreleased changes of {name} up to the merge commit."
        raise Refusal(msg)
    too_big = [commit for commit in commits if BUMPS.index(commit.bump) > BUMPS.index(bump)]
    if too_big:
        needed = max((commit.bump for commit in too_big), key=BUMPS.index)
        subjects = [f"• {commit.subject.strip()}{commit.note}" for commit in too_big[:_MAX_LISTED_COMMITS]]
        if len(too_big) > _MAX_LISTED_COMMITS:
            subjects.append(f"• and {len(too_big) - _MAX_LISTED_COMMITS} more")
        msg = (
            f"`{label}` is too low. The unreleased changes of {name} since {latest} call for at least a "
            f"{needed} release:\n" + "\n".join(subjects) + "\n"
            "Change the label and re-run all jobs of the workflow run, or release by hand."
        )
        raise Refusal(msg)

    version = bump_version(latest, bump=bump)
    tag = f"integrations/{name}-v{version}"
    if _run("git", "rev-parse", "--quiet", "--verify", f"refs/tags/{tag}", repo_root=repo_root).returncode == 0:
        msg = f"The tag {tag} exists already."
        raise Refusal(msg)

    _summarize(f"{package}: {latest} → {version}, tag `{tag}` on {sha}")
    _set_outputs(version=version, tag=tag)


def newest_run_id(repo: str, *, workflow: str) -> None:
    """
    Set the step output `run_id` to the ID of the newest run of a workflow, or to 0 if it never ran.

    Runs with a higher ID were started later.

    :param repo: The repository as `owner/name`.
    :param workflow: File name of the workflow.
    """
    run_id = _gh_api(f"repos/{repo}/actions/workflows/{workflow}/runs?per_page=1", jq=".workflow_runs[0].id // 0")
    _set_outputs(run_id=run_id.strip())


def wait_run(
    repo: str,
    *,
    workflow: str,
    head_sha: str,
    event: str | None,
    head_branch: str | None,
    newer_than: int,
    timeout_minutes: int,
) -> None:
    """
    Wait until the run of a workflow for a commit has completed.

    :param repo: The repository as `owner/name`.
    :param workflow: File name of the workflow.
    :param head_sha: The commit that the run belongs to.
    :param event: If given, only runs that were triggered by this event count.
    :param head_branch: If given, only runs for this branch or tag count.
    :param newer_than: Only runs with a higher ID count. This leaves out the runs of earlier attempts.
    :param timeout_minutes: How long to wait for the run to complete.
    :raises Refusal: If no run shows up within 10 minutes, if the run ends without success, or if it does not
        complete within `timeout_minutes`.
    """
    started = time.monotonic()
    what = f"`{workflow}`" + (f" for {head_branch}" if head_branch else "")
    endpoint = f"repos/{repo}/actions/workflows/{workflow}/runs?head_sha={head_sha}&per_page=50"
    while True:
        waited_minutes = (time.monotonic() - started) / 60
        run = None
        try:
            runs = json.loads(_gh_api(endpoint))["workflow_runs"]
        except (RuntimeError, ValueError, KeyError) as error:
            # A failed request must not end the wait: the release may be under way already
            print(f"Could not get the runs of {what}, trying again: {error}")
        else:
            matching = [
                candidate
                for candidate in runs
                if candidate["id"] > newer_than
                and (event is None or candidate["event"] == event)
                and (head_branch is None or candidate["head_branch"] == head_branch)
            ]
            run = max(matching, key=lambda candidate: candidate["created_at"], default=None)
            if run is None and waited_minutes > _RUN_APPEARS_WITHIN_MINUTES:
                msg = f"No run of {what} was started for the commit {head_sha}."
                raise Refusal(msg)
            if run is not None and run["status"] == "completed":
                if run["conclusion"] == "success":
                    print(f"The run of {what} succeeded: {run['html_url']}")
                    return
                msg = f"The run of {what} ended with `{run['conclusion']}`: {run['html_url']}"
                raise Refusal(msg)
        if waited_minutes > timeout_minutes:
            url = f": {run['html_url']}" if run else "."
            msg = f"The run of {what} did not complete within {timeout_minutes} minutes{url}"
            raise Refusal(msg)
        print(f"The run of {what} is {run['status']}..." if run else f"Waiting for the run of {what}...")
        time.sleep(_POLL_SECONDS)


def slack(
    *, package: str, version: str, bump: str, pr_number: int, requester: str, status: str, dry_run: bool
) -> None:
    """
    Write the Slack message about the outcome of a release to `slack_payload.json`.

    :param package: Name of the Python package, or the folder of the integration if the name is not known.
    :param version: The version that was released or attempted. Empty if it was not computed.
    :param bump: The requested bump: `patch`, `minor` or `major`.
    :param pr_number: The pull request that asks for the release.
    :param requester: Login of the user who added the release label.
    :param status: Status of the release job: `success`, `failure` or `cancelled`.
    :param dry_run: Whether the workflow only shows what it would release.
    """
    what = f"*{package} {version}*" if version else f"*{package}*"
    request = f"{_pr_link(pr_number)} with `release:{bump}`, requested by {_mention(requester)}"
    if status == "success" and dry_run:
        _write_slack_payload(f":test_tube: Dry run: would release {what} · {request}")
    elif status == "success":
        pypi = f"<https://pypi.org/project/{package}/{version}/|PyPI>"
        _write_slack_payload(f":white_check_mark: {what} released · {pypi} · {request}")
    else:
        reason = _FAILURE_FILE.read_text().strip() if _FAILURE_FILE.exists() else f"The release job ended as {status}."
        _write_slack_payload(f":red_circle: Release of {what} did not complete · {request}", reason=reason)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="Find out what a merged pull request asks to release")
    plan_parser.add_argument("--sha", required=True, help="The pushed commit on main")
    plan_parser.add_argument("--pr", type=int, help="Number of a merged pull request, takes precedence over --sha")

    check_parser = subparsers.add_parser("check", help="Check that a release is wanted and safe, compute its version")
    check_parser.add_argument("--integration", required=True)
    check_parser.add_argument("--pr", required=True, type=int)
    check_parser.add_argument("--bump", required=True, choices=["patch", "minor", "major"])
    check_parser.add_argument("--sha", required=True)

    newest_parser = subparsers.add_parser("newest-run-id", help="Get the ID of the newest run of a workflow")
    newest_parser.add_argument("--workflow", required=True, help="File name of the workflow")

    wait_parser = subparsers.add_parser("wait-run", help="Wait for the run of a workflow for a commit")
    wait_parser.add_argument("--workflow", required=True, help="File name of the workflow")
    wait_parser.add_argument("--head-sha", required=True)
    wait_parser.add_argument("--event")
    wait_parser.add_argument("--head-branch")
    wait_parser.add_argument("--newer-than", type=int, default=0, help="Only runs with a higher ID count")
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
            check(args.integration, repo=repo, pr_number=args.pr, bump=args.bump, sha=args.sha, repo_root=repo_root)
        elif args.command == "newest-run-id":
            newest_run_id(repo, workflow=args.workflow)
        elif args.command == "wait-run":
            wait_run(
                repo,
                workflow=args.workflow,
                head_sha=args.head_sha,
                event=args.event,
                head_branch=args.head_branch,
                newer_than=args.newer_than,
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
