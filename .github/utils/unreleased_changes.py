# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Find integrations with changes on main that were merged after their last release.

A change counts as unreleased when a commit after the integration's last release tag touches what ends up in the
package: `integrations/<name>/src` or `integrations/<name>/pyproject.toml`. A release tag only counts if its version
is on PyPI.

Prints a Markdown report (also appended to the GitHub job summary) and can write a Slack payload.
Needs a clone with the full history and the release tags.
"""

import argparse
import json
import os
import re
import subprocess
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_URL = "https://github.com/deepset-ai/haystack-core-integrations"

# From the smallest to the largest. "none" means that the commit alone does not call for a release.
BUMPS = ["none", "patch", "minor", "major"]

# Conventional commit types that change nothing for users of the package
_NO_RELEASE_TYPES = {"build", "chore", "ci", "doc", "docs", "style", "test"}
# The "!" of a breaking change belongs behind the type, but some subjects on main have it in front
_SUBJECT_REGEX = re.compile(r"^(?P<early_breaking>!)?(?P<type>[a-zA-Z]+)(?:\([^)]*\))?(?P<breaking>!)?:")
_VERSION_REGEX = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:\.post(\d+))?$")
_PR_NUMBER_REGEX = re.compile(r"\(#(\d+)\)$")
# The parts of pyproject.toml that decide what users of the package get installed
_REQUIREMENT_KEYS = ("dependencies", "optional-dependencies", "requires-python")

# Slack rejects section blocks with more than 3000 characters
_SLACK_SECTION_LIMIT = 2900
_MAX_COMMITS_PER_INTEGRATION = 3


@dataclass
class Commit:
    sha: str
    timestamp: int
    subject: str
    # Only determined for commits whose subject does not call for a release
    changes_requirements: bool = False

    @property
    def bump(self) -> str:
        bump = implied_bump(self.subject)
        return "patch" if bump == "none" and self.changes_requirements else bump

    @property
    def note(self) -> str:
        """Says why a commit counts although its subject does not call for a release."""
        return " (changes dependencies)" if self.changes_requirements else ""


@dataclass
class Unreleased:
    name: str
    last_version: str
    commits: list[Commit]

    @property
    def bump(self) -> str:
        return max((commit.bump for commit in self.commits), key=BUMPS.index)

    @property
    def next_version(self) -> str | None:
        return bump_version(self.last_version, bump=self.bump)

    @property
    def relevant_commits(self) -> list[Commit]:
        """The commits that call for a release, oldest first."""
        return sorted((c for c in self.commits if c.bump != "none"), key=lambda c: c.timestamp)


@dataclass
class Report:
    unreleased: list[Unreleased]
    never_released: list[str]
    # Newest release tags whose version is not on PyPI, which is what a failed release leaves behind
    unpublished_tags: list[str]

    @property
    def needs_release(self) -> list[Unreleased]:
        """The integrations with commits that call for a release, longest waiting first."""
        items = [item for item in self.unreleased if item.bump != "none"]
        return sorted(items, key=lambda item: item.relevant_commits[0].timestamp)

    @property
    def release_optional(self) -> list[Unreleased]:
        return [item for item in self.unreleased if item.bump == "none"]


def implied_bump(subject: str) -> str:
    """
    Derive the version bump a commit calls for from its conventional commit subject.

    Subjects that do not follow the convention count as "patch", so that they are not overlooked.
    """
    match = _SUBJECT_REGEX.match(subject.strip())
    if match is None:
        return "patch"
    if match["breaking"] or match["early_breaking"]:
        return "major"
    commit_type = match["type"].lower()
    if commit_type == "feat":
        return "minor"
    if commit_type in _NO_RELEASE_TYPES:
        return "none"
    return "patch"


def _version_key(version: str) -> tuple[int, int, int, int] | None:
    match = _VERSION_REGEX.match(version)
    if match is None:
        return None
    major, minor, patch, post = match.groups()
    return int(major), int(minor), int(patch), int(post) if post is not None else -1


def bump_version(version: str, *, bump: str) -> str | None:
    """
    Return the version after `bump`, or None if there is nothing to bump or `version` is not X.Y.Z[.postN].

    A post-release is bumped like the version it belongs to.
    """
    key = _version_key(version)
    if key is None or bump == "none":
        return None
    major, minor, patch, _ = key
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _git(*args: str, repo_root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)


def last_release_tag(
    name: str, *, repo_root: Path, ref: str | None = "HEAD", published: set[str] | None = None
) -> str | None:
    """
    Return the release tag of an integration with the highest version that is reachable from `ref`.

    Tags that are not ancestors of `ref`, like the ones of a backport release, are ignored on purpose.

    :param ref: The commit that the tag has to be reachable from. With None, all tags of the integration count.
    :param published: If given, only tags with one of these versions count.
    :returns: The tag, or None if there is none.
    """
    prefix = f"integrations/{name}-v"
    reachable = ["--merged", ref] if ref is not None else []
    result = _git("tag", *reachable, "--list", f"{prefix}[0-9]*", repo_root=repo_root)
    result.check_returncode()
    candidates = []
    for tag in result.stdout.split():
        version = tag.removeprefix(prefix)
        key = _version_key(version)
        if key is not None and (published is None or version in published):
            candidates.append((key, tag))
    return max(candidates)[1] if candidates else None


def _requirements(name: str, *, revision: str, repo_root: Path) -> dict | None:
    path = f"integrations/{name}/pyproject.toml"
    # Not the exit code of `git show`: in a partial clone it is also non-zero if the file cannot be fetched
    if not _git("ls-tree", "--name-only", revision, path, repo_root=repo_root).stdout.strip():
        return None
    pyproject = _git("show", f"{revision}:{path}", repo_root=repo_root)
    if pyproject.returncode != 0:
        msg = f"git show failed for {revision}:{path}: {pyproject.stderr.strip()}"
        raise RuntimeError(msg)
    project = tomllib.loads(pyproject.stdout).get("project", {})
    return {key: project.get(key) for key in _REQUIREMENT_KEYS}


def unreleased_commits(name: str, *, tag: str, repo_root: Path, ref: str = "HEAD") -> list[Commit]:
    """Return the commits after `tag` and up to `ref` that touch the packaged files of an integration."""
    result = _git(
        "log",
        "-z",
        "--format=%H%x1f%ct%x1f%s",
        f"{tag}..{ref}",
        "--",
        f"integrations/{name}/src",
        f"integrations/{name}/pyproject.toml",
        repo_root=repo_root,
    )
    result.check_returncode()
    commits = []
    # NUL separates the commits: a subject may contain characters that str.splitlines() treats as line breaks
    for entry in result.stdout.split("\0"):
        if not entry:
            continue
        sha, timestamp, subject = entry.split("\x1f", maxsplit=2)
        commit = Commit(sha=sha, timestamp=int(timestamp), subject=subject)
        if commit.bump == "none":
            # dependency changes are often committed as "chore" or "build", but users only get them with a release
            before = _requirements(name, revision=f"{sha}^", repo_root=repo_root)
            commit.changes_requirements = before != _requirements(name, revision=sha, repo_root=repo_root)
        commits.append(commit)
    return commits


def published_versions(package: str) -> set[str]:
    """Return the versions of a package on PyPI. The set is empty if the package is not on PyPI."""
    # PyPI's Index API; the `releases` key of the JSON API (https://pypi.org/pypi/<package>/json) is deprecated
    request = urllib.request.Request(
        f"https://pypi.org/simple/{package}/", headers={"Accept": "application/vnd.pypi.simple.v1+json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return set(json.load(response)["versions"])
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return set()
        raise


def find_unreleased(repo_root: Path) -> Report:
    """
    Check every integration for commits after its last release.

    :raises RuntimeError: If the clone lacks the history or the tags that the check relies on.
    """
    is_shallow = _git("rev-parse", "--is-shallow-repository", repo_root=repo_root).stdout.strip() == "true"
    if is_shallow or not _git("tag", "--list", "integrations/*", repo_root=repo_root).stdout.strip():
        msg = "The check needs the full history and the release tags. Run `git fetch --unshallow --tags` first."
        raise RuntimeError(msg)

    report = Report(unreleased=[], never_released=[], unpublished_tags=[])
    for pyproject in sorted((repo_root / "integrations").glob("*/pyproject.toml")):
        name = pyproject.parent.name
        package = tomllib.loads(pyproject.read_text())["project"]["name"]
        tag = last_release_tag(name, repo_root=repo_root, published=published_versions(package))
        newest_tag = last_release_tag(name, repo_root=repo_root)
        if newest_tag != tag:
            report.unpublished_tags.append(newest_tag)
        if tag is None:
            report.never_released.append(name)
            continue
        commits = unreleased_commits(name, tag=tag, repo_root=repo_root)
        if commits:
            last_version = tag.removeprefix(f"integrations/{name}-v")
            report.unreleased.append(Unreleased(name=name, last_version=last_version, commits=commits))
    return report


def _age(timestamp: int) -> str:
    days = int((time.time() - timestamp) // 86400)
    if days == 0:
        return "less than a day"
    return "1 day" if days == 1 else f"{days} days"


def _suggestion(item: Unreleased) -> str:
    if item.next_version is None:
        return item.bump
    return f"{item.next_version} ({item.bump})"


def to_markdown(report: Report) -> str:
    lines = ["## Unreleased changes", ""]
    if not report.needs_release:
        lines += ["No integration needs a release.", ""]
    else:
        lines += [
            "### Needs a release",
            "",
            "| Integration | Last release | Suggested | Waiting for | Changes |",
            "|---|---|---|---|---|",
        ]
        for item in report.needs_release:
            subjects = [commit.subject.strip().replace("|", "\\|") + commit.note for commit in item.commits]
            changes = "<br>".join(subjects)
            waiting = _age(item.relevant_commits[0].timestamp)
            lines.append(f"| {item.name} | {item.last_version} | {_suggestion(item)} | {waiting} | {changes} |")
        lines.append("")
    if report.release_optional:
        names = ", ".join(item.name for item in report.release_optional)
        lines += ["### Only docs, chore or test changes (release optional)", "", names, ""]
    if report.never_released:
        lines += ["### Never released", "", ", ".join(report.never_released), ""]
    if report.unpublished_tags:
        lines += ["### Release tags without a release on PyPI", "", ", ".join(report.unpublished_tags), ""]
    return "\n".join(lines)


def slack_escape(text: str) -> str:
    """Escape the characters that have a special meaning in Slack messages."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _slack_entry(item: Unreleased) -> str:
    relevant = item.relevant_commits
    waiting = _age(relevant[0].timestamp)
    lines = [f"• *{item.name}* {item.last_version} → *{_suggestion(item)}* · waiting for {waiting}"]
    # the commits that call for the biggest bump come first, so that the reason for the suggestion is always shown
    by_bump = sorted(relevant, key=lambda commit: (-BUMPS.index(commit.bump), commit.timestamp))
    shown = by_bump[:_MAX_COMMITS_PER_INTEGRATION]
    for commit in shown:
        subject = slack_escape(commit.subject.strip())
        subject = _PR_NUMBER_REGEX.sub(lambda match: f"(<{REPO_URL}/pull/{match[1]}|#{match[1]}>)", subject)
        lines.append(f"      {subject}{commit.note}")
    if hidden := len(relevant) - len(shown):
        lines.append(f"      _+{hidden} more_")
    return "\n".join(lines)


def to_slack_payload(report: Report) -> dict:
    title = f"Unreleased changes in {len(report.needs_release)} Haystack core integration(s)"
    entries = [f":package: *{title}*"]
    entries += [_slack_entry(item) for item in report.needs_release]
    if report.release_optional:
        names = ", ".join(item.name for item in report.release_optional)
        entries.append(f"*Only docs, chore or test changes (release optional):* {names}")
    if report.never_released:
        entries.append("*Never released:* " + ", ".join(report.never_released))
    if report.unpublished_tags:
        entries.append("*Release tags without a release on PyPI:* " + ", ".join(report.unpublished_tags))
    entries.append(f"<{REPO_URL}#releasing|How to release>")

    # group the entries into as few section blocks as the size limit allows
    sections: list[str] = []
    for entry in entries:
        if sections and len(sections[-1]) + len(entry) + 1 <= _SLACK_SECTION_LIMIT:
            sections[-1] += "\n" + entry
        else:
            sections.append(entry[:_SLACK_SECTION_LIMIT])
    return {
        "text": title,
        "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": section}} for section in sections],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slack-payload", type=Path, help="Write a Slack message with the result to this file")
    args = parser.parse_args()

    report = find_unreleased(Path(__file__).resolve().parents[2])

    markdown = to_markdown(report)
    print(markdown)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a") as f:
            print(markdown, file=f)
    if output_path := os.environ.get("GITHUB_OUTPUT"):
        with open(output_path, "a") as f:
            print(f"needs_release={'true' if report.needs_release else 'false'}", file=f)
    if args.slack_payload:
        args.slack_payload.write_text(json.dumps(to_slack_payload(report), indent=2))


if __name__ == "__main__":
    main()
