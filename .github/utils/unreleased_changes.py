"""
Find integrations with changes on main that were merged after their last release.

A change counts as unreleased when a commit after the integration's last release tag touches what ends up in the
package: `integrations/<name>/src` or `integrations/<name>/pyproject.toml`.

Prints a Markdown report (also appended to the GitHub job summary) and can write a Slack payload.
"""

import argparse
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

REPO_URL = "https://github.com/deepset-ai/haystack-core-integrations"

# From the smallest to the largest. "none" means that the commit alone does not call for a release.
BUMPS = ["none", "patch", "minor", "major"]

# Conventional commit types that change nothing for users of the package
_NO_RELEASE_TYPES = {"build", "chore", "ci", "doc", "docs", "style", "test"}
_SUBJECT_REGEX = re.compile(r"^(?P<type>[a-zA-Z]+)(?:\([^)]*\))?(?P<breaking>!)?:")
_VERSION_REGEX = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_PR_NUMBER_REGEX = re.compile(r"\(#(\d+)\)$")

# Slack rejects section blocks with more than 3000 characters
_SLACK_SECTION_LIMIT = 2900
_MAX_COMMITS_PER_INTEGRATION = 3


@dataclass
class Commit:
    sha: str
    timestamp: int
    subject: str

    @property
    def bump(self) -> str:
        return implied_bump(self.subject)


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


def implied_bump(subject: str) -> str:
    """
    Derive the version bump a commit calls for from its conventional commit subject.

    Subjects that do not follow the convention count as "patch", so that they are not overlooked.
    """
    match = _SUBJECT_REGEX.match(subject)
    if match is None:
        return "patch"
    if match["breaking"]:
        return "major"
    commit_type = match["type"].lower()
    if commit_type == "feat":
        return "minor"
    if commit_type in _NO_RELEASE_TYPES:
        return "none"
    return "patch"


def bump_version(version: str, *, bump: str) -> str | None:
    """Return the version after `bump`, or None if there is nothing to bump or `version` is not X.Y.Z."""
    match = _VERSION_REGEX.match(version)
    if match is None or bump == "none":
        return None
    major, minor, patch = (int(part) for part in match.groups())
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _git(*args: str, repo_root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)


def last_release_tag(name: str, *, repo_root: Path, ref: str = "HEAD") -> str | None:
    """
    Return the nearest release tag of an integration that is reachable from `ref`, or None if there is none.

    Tags that are not ancestors of `ref`, like the ones of a backport release, are ignored on purpose.
    """
    result = _git("describe", "--tags", "--abbrev=0", "--match", f"integrations/{name}-v[0-9]*", ref, repo_root=repo_root)
    return result.stdout.strip() if result.returncode == 0 else None


def unreleased_commits(name: str, *, tag: str, repo_root: Path, ref: str = "HEAD") -> list[Commit]:
    """Return the commits after `tag` and up to `ref` that touch the packaged files of an integration."""
    result = _git(
        "log",
        "--format=%H%x1f%ct%x1f%s",
        f"{tag}..{ref}",
        "--",
        f"integrations/{name}/src",
        f"integrations/{name}/pyproject.toml",
        repo_root=repo_root,
    )
    result.check_returncode()
    commits = []
    for line in result.stdout.splitlines():
        sha, timestamp, subject = line.split("\x1f", maxsplit=2)
        commits.append(Commit(sha=sha, timestamp=int(timestamp), subject=subject))
    return commits


def find_unreleased(repo_root: Path) -> tuple[list[Unreleased], list[str]]:
    """
    Check every integration for commits after its last release.

    :returns: The integrations with unreleased commits and the names of the integrations without any release.
    """
    unreleased = []
    never_released = []
    for pyproject in sorted((repo_root / "integrations").glob("*/pyproject.toml")):
        name = pyproject.parent.name
        tag = last_release_tag(name, repo_root=repo_root)
        if tag is None:
            never_released.append(name)
            continue
        commits = unreleased_commits(name, tag=tag, repo_root=repo_root)
        if commits:
            last_version = tag.removeprefix(f"integrations/{name}-v")
            unreleased.append(Unreleased(name=name, last_version=last_version, commits=commits))
    return unreleased, never_released


def _age(timestamp: int) -> str:
    days = int((time.time() - timestamp) // 86400)
    if days == 0:
        return "today"
    return "1 day" if days == 1 else f"{days} days"


def _suggestion(item: Unreleased) -> str:
    if item.next_version is None:
        return item.bump
    return f"{item.next_version} ({item.bump})"


def _split(unreleased: list[Unreleased]) -> tuple[list[Unreleased], list[Unreleased]]:
    """Split into the integrations that need a release, longest waiting first, and the ones where it is optional."""
    needs_release = [item for item in unreleased if item.bump != "none"]
    needs_release.sort(key=lambda item: item.relevant_commits[0].timestamp)
    optional = [item for item in unreleased if item.bump == "none"]
    return needs_release, optional


def to_markdown(unreleased: list[Unreleased], never_released: list[str]) -> str:
    needs_release, optional = _split(unreleased)
    lines = ["## Unreleased changes", ""]
    if not needs_release:
        lines += ["No integration needs a release.", ""]
    else:
        lines += [
            "### Needs a release",
            "",
            "| Integration | Last release | Suggested | Waiting for | Changes |",
            "|---|---|---|---|---|",
        ]
        for item in needs_release:
            changes = "<br>".join(commit.subject.replace("|", "\\|") for commit in item.commits)
            waiting = _age(item.relevant_commits[0].timestamp)
            lines.append(f"| {item.name} | {item.last_version} | {_suggestion(item)} | {waiting} | {changes} |")
        lines.append("")
    if optional:
        names = ", ".join(item.name for item in optional)
        lines += ["### Only docs, chore or test changes (release optional)", "", names, ""]
    if never_released:
        lines += ["### Never released", "", ", ".join(never_released), ""]
    return "\n".join(lines)


def slack_escape(text: str) -> str:
    """Escape the characters that have a special meaning in Slack messages."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _slack_subject(subject: str) -> str:
    return _PR_NUMBER_REGEX.sub(lambda match: f"(<{REPO_URL}/pull/{match[1]}|#{match[1]}>)", slack_escape(subject))


def _slack_entry(item: Unreleased) -> str:
    waiting = _age(item.relevant_commits[0].timestamp)
    lines = [f"• *{item.name}* {item.last_version} → *{_suggestion(item)}* · waiting for {waiting}"]
    shown = item.relevant_commits[:_MAX_COMMITS_PER_INTEGRATION]
    lines += [f"      {_slack_subject(commit.subject)}" for commit in shown]
    hidden = len(item.commits) - len(shown)
    if hidden:
        lines.append(f"      _+{hidden} more_")
    return "\n".join(lines)


def to_slack_payload(unreleased: list[Unreleased], never_released: list[str]) -> dict:
    needs_release, optional = _split(unreleased)
    title = f"Unreleased changes in {len(needs_release)} Haystack core integration(s)"
    entries = [f":package: *{title}*"]
    entries += [_slack_entry(item) for item in needs_release]
    if optional:
        entries.append("*Only docs, chore or test changes (release optional):* " + ", ".join(i.name for i in optional))
    if never_released:
        entries.append("*Never released:* " + ", ".join(never_released))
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

    repo_root = Path(__file__).resolve().parents[2]
    unreleased, never_released = find_unreleased(repo_root)
    needs_release, _ = _split(unreleased)

    report = to_markdown(unreleased, never_released)
    print(report)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a") as f:
            print(report, file=f)
    if output_path := os.environ.get("GITHUB_OUTPUT"):
        with open(output_path, "a") as f:
            print(f"needs_release={'true' if needs_release else 'false'}", file=f)
    if args.slack_payload:
        args.slack_payload.write_text(json.dumps(to_slack_payload(unreleased, never_released), indent=2))


if __name__ == "__main__":
    main()
