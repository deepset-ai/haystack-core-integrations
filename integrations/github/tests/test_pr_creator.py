# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import requests
from haystack.utils import Secret

from haystack_integrations.components.connectors.github.pr_creator import GitHubPRCreator


class TestGitHubPRCreator:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        pr_creator = GitHubPRCreator()
        assert pr_creator.github_token is not None
        assert pr_creator.github_token.resolve_value() == "test-token"
        assert pr_creator.raise_on_failure is True

    def test_init_with_parameters(self):
        token = Secret.from_token("test-token")
        pr_creator = GitHubPRCreator(github_token=token, raise_on_failure=False)
        assert pr_creator.github_token == token
        assert pr_creator.raise_on_failure is False

        with pytest.raises(TypeError):
            GitHubPRCreator(github_token="not_a_secret")

    def test_to_dict(self, monkeypatch):
        monkeypatch.setenv("ENV_VAR", "test-token")

        token = Secret.from_env_var("ENV_VAR")

        pr_creator = GitHubPRCreator(github_token=token, raise_on_failure=False)

        data = pr_creator.to_dict()

        assert data == {
            "type": "haystack_integrations.components.connectors.github.pr_creator.GitHubPRCreator",
            "init_parameters": {
                "github_token": {"env_vars": ["ENV_VAR"], "strict": True, "type": "env_var"},
                "raise_on_failure": False,
            },
        }

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("ENV_VAR", "test-token")

        data = {
            "type": "haystack_integrations.components.connectors.github.pr_creator.GitHubPRCreator",
            "init_parameters": {
                "github_token": {"env_vars": ["ENV_VAR"], "strict": True, "type": "env_var"},
                "raise_on_failure": False,
            },
        }

        pr_creator = GitHubPRCreator.from_dict(data)

        assert pr_creator.github_token == Secret.from_env_var("ENV_VAR")
        assert pr_creator.raise_on_failure is False

    @patch("requests.get")
    @patch("requests.post")
    def test_run(self, mock_post, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.return_value.json.return_value = {"login": "test_user"}
        mock_get.return_value.raise_for_status.return_value = None

        mock_post.return_value.json.return_value = {"number": 123}
        mock_post.return_value.raise_for_status.return_value = None

        pr_creator = GitHubPRCreator()

        with patch.object(pr_creator, "_check_fork_exists", return_value=True):
            result = pr_creator.run(
                issue_url="https://github.com/owner/repo/issues/456",
                title="Test PR",
                branch="feature-branch",
                base="main",
                body="Test body",
                draft=False,
            )

            assert result["result"] == "Pull request #123 created successfully and linked to issue #456"

            mock_get.assert_called_once()
            mock_post.assert_called_once_with(
                "https://api.github.com/repos/owner/repo/pulls",
                headers={
                    "Accept": "application/vnd.github.v3+json",
                    "User-Agent": "Haystack/GitHubPRCreator",
                    "Authorization": "Bearer test-token",
                },
                json={
                    "title": "Test PR",
                    "body": "Test body\n\nFixes #456",
                    "head": "test_user:feature-branch",
                    "base": "main",
                    "draft": False,
                    "maintainer_can_modify": True,
                },
                timeout=10,
            )

    @pytest.mark.parametrize(
        "body, expected_body",
        [
            ("", "Fixes #456"),
            ("Addresses issue #456", "Addresses issue #456\n\nFixes #456"),
            ("Fixes #4567", "Fixes #4567\n\nFixes #456"),
            ("Closes #456", "Closes #456"),
            ("resolved: #456 and more", "resolved: #456 and more"),
            ("Fixes https://github.com/owner/repo/issues/456", "Fixes https://github.com/owner/repo/issues/456"),
        ],
    )
    @patch("requests.get")
    @patch("requests.post")
    def test_run_links_the_issue(self, mock_post, mock_get, body, expected_body, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.return_value.json.return_value = {"login": "test_user"}
        mock_post.return_value.json.return_value = {"number": 123}

        pr_creator = GitHubPRCreator()
        with patch.object(pr_creator, "_check_fork_exists", return_value=True):
            pr_creator.run(
                issue_url="https://github.com/owner/repo/issues/456",
                title="Test PR",
                branch="feature-branch",
                base="main",
                body=body,
            )

        assert mock_post.call_args.kwargs["json"]["body"] == expected_body

    @patch("requests.get")
    @patch("requests.post")
    def test_run_error_handling(self, _, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.side_effect = requests.RequestException("API Error")

        pr_creator = GitHubPRCreator(raise_on_failure=False)

        with patch.object(pr_creator, "_check_fork_exists", return_value=True):
            result = pr_creator.run(
                issue_url="https://github.com/owner/repo/issues/456",
                title="Test PR",
                branch="feature-branch",
                base="main",
            )

            assert "Error" in result["result"]

        pr_creator = GitHubPRCreator(raise_on_failure=True)
        with pytest.raises(requests.RequestException):
            pr_creator.run(
                issue_url="https://github.com/owner/repo/issues/456",
                title="Test PR",
                branch="feature-branch",
                base="main",
            )

    def test_get_request_headers_with_empty_token(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "")

        pr_creator = GitHubPRCreator()

        headers = pr_creator._get_request_headers()

        assert "Authorization" not in headers
        assert headers["Accept"] == "application/vnd.github.v3+json"
        assert headers["User-Agent"] == "Haystack/GitHubPRCreator"

    def test_parse_issue_url_invalid(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        pr_creator = GitHubPRCreator()
        with pytest.raises(ValueError, match="Invalid GitHub issue URL format"):
            pr_creator._parse_issue_url("https://github.com/owner/repo/pull/1")

    @pytest.mark.parametrize(
        "issue_url",
        [
            "https://github.com/../evil/issues/1",
            "https://github.com/owner/../issues/1",
            "https://github.com/./repo/issues/1",
        ],
    )
    def test_parse_issue_url_rejects_dot_segments(self, issue_url, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        pr_creator = GitHubPRCreator()
        with pytest.raises(ValueError, match="Invalid repository owner or name"):
            pr_creator._parse_issue_url(issue_url)

    @patch("requests.get")
    def test_run_returns_error_when_fork_not_found(self, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.return_value.json.return_value = {"login": "test_user"}
        mock_get.return_value.raise_for_status.return_value = None

        pr_creator = GitHubPRCreator()
        with patch.object(pr_creator, "_check_fork_exists", return_value=False):
            result = pr_creator.run(
                issue_url="https://github.com/owner/repo/issues/456",
                title="Test PR",
                branch="feature-branch",
                base="main",
            )
        assert result == {"result": "Error: Fork not found at test_user/repo"}

    @pytest.mark.parametrize(
        "fork_payload,raises_request,expected",
        [
            ({"fork": True}, False, True),
            ({"fork": False}, False, False),
            ({}, False, False),
            (None, True, False),
        ],
    )
    @patch("requests.get")
    def test_check_fork_exists(self, mock_get, fork_payload, raises_request, expected, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        if raises_request:
            mock_get.side_effect = requests.RequestException("boom")
        else:
            mock_get.return_value.json.return_value = fork_payload
            mock_get.return_value.raise_for_status.return_value = None

        pr_creator = GitHubPRCreator()
        assert pr_creator._check_fork_exists("repo", "test_user") is expected

    @pytest.mark.parametrize("raise_on_failure", [True, False])
    @patch("requests.post")
    def test_create_fork(self, mock_post, raise_on_failure, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_post.return_value.json.return_value = {"owner": {"login": "test_user"}}
        mock_post.return_value.raise_for_status.return_value = None

        pr_creator = GitHubPRCreator(raise_on_failure=raise_on_failure)
        assert pr_creator._create_fork("owner", "repo") == "test_user"

        mock_post.side_effect = requests.RequestException("boom")
        if raise_on_failure:
            with pytest.raises(RuntimeError, match="Failed to create fork"):
                pr_creator._create_fork("owner", "repo")
        else:
            assert pr_creator._create_fork("owner", "repo") is None

    @pytest.mark.parametrize("raise_on_failure", [True, False])
    @patch("requests.post")
    @patch("requests.get")
    def test_create_branch(self, mock_get, mock_post, raise_on_failure, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.return_value.json.return_value = {"object": {"sha": "abc123"}}
        mock_get.return_value.raise_for_status.return_value = None
        mock_post.return_value.raise_for_status.return_value = None

        pr_creator = GitHubPRCreator(raise_on_failure=raise_on_failure)
        assert pr_creator._create_branch("owner", "repo", "feature", "main") is True

        mock_get.side_effect = requests.RequestException("boom")
        if raise_on_failure:
            with pytest.raises(RuntimeError, match="Failed to create branch"):
                pr_creator._create_branch("owner", "repo", "feature", "main")
        else:
            assert pr_creator._create_branch("owner", "repo", "feature", "main") is False

    @patch("requests.patch")
    @patch("requests.post")
    @patch("requests.get")
    def test_branch_with_slash_in_ref_url(self, mock_get, mock_post, mock_patch, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.return_value.json.return_value = {"object": {"sha": "abc123"}}
        mock_post.return_value.json.return_value = {"sha": "def456"}
        ref_url = "https://api.github.com/repos/owner/repo/git/refs/heads/feature/x"

        pr_creator = GitHubPRCreator()
        assert pr_creator._create_branch("owner", "repo", "new-branch", "feature/x") is True
        assert mock_get.call_args.args[0] == ref_url

        assert pr_creator._create_commit("owner", "repo", "feature/x", "f.txt", "Y29udGVudA==", "m") is True
        assert mock_get.call_args.args[0] == ref_url
        assert mock_patch.call_args.args[0] == ref_url

    @patch("requests.patch")
    @patch("requests.post")
    @patch("requests.get")
    def test_invalid_branch_rejected_before_request(self, mock_get, mock_post, mock_patch, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        pr_creator = GitHubPRCreator()
        with pytest.raises(ValueError, match="Invalid branch"):
            pr_creator._create_branch("owner", "repo", "new-branch", "../x")
        with pytest.raises(ValueError, match="Invalid branch"):
            pr_creator._create_commit("owner", "repo", "../x", "f.txt", "Y29udGVudA==", "m")

        mock_get.assert_not_called()
        mock_post.assert_not_called()
        mock_patch.assert_not_called()
