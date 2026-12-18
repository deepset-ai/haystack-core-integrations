# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock, patch

import pytest
import requests
from haystack.utils import Secret

from haystack_integrations.components.connectors.github.issue_viewer import GitHubIssueViewer


class TestGitHubIssueViewer:
    @patch("requests.get")
    def test_fetch_comments_paginates_and_retries_later_page(self, mock_get):
        first = MagicMock()
        first.json.return_value = [{"body": str(i)} for i in range(100)]
        second = MagicMock()
        second.json.return_value = [{"body": "last"}]
        mock_get.side_effect = [first, requests.ConnectionError("reset"), second]

        result = GitHubIssueViewer(retry_attempts=1)._fetch_comments(
            "https://api.github.com/repos/owner/repo/issues/1/comments"
        )

        assert len(result) == 101
        assert result[-1]["body"] == "last"
        assert [call.args[0] for call in mock_get.call_args_list] == [
            "https://api.github.com/repos/owner/repo/issues/1/comments?per_page=100&page=1",
            "https://api.github.com/repos/owner/repo/issues/1/comments?per_page=100&page=2",
            "https://api.github.com/repos/owner/repo/issues/1/comments?per_page=100&page=2",
        ]

    @patch("requests.get")
    def test_fetch_comments_exact_page_boundary(self, mock_get):
        first = MagicMock()
        first.json.return_value = [{"body": str(i)} for i in range(100)]
        last = MagicMock()
        last.json.return_value = []
        mock_get.side_effect = [first, last]
        assert len(GitHubIssueViewer()._fetch_comments("https://api.github.com/comments")) == 100
        assert mock_get.call_count == 2

    @patch("requests.get")
    def test_fetch_comments_fails_if_later_page_fails(self, mock_get):
        first = MagicMock()
        first.json.return_value = [{"body": str(i)} for i in range(100)]
        mock_get.side_effect = [first, requests.ConnectionError("reset")]
        with pytest.raises(requests.ConnectionError):
            GitHubIssueViewer(retry_attempts=0)._fetch_comments("https://api.github.com/comments")

    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        viewer = GitHubIssueViewer()
        assert viewer.github_token is None
        assert viewer.raise_on_failure is True
        assert viewer.retry_attempts == 2

    def test_init_with_parameters(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        token = Secret.from_env_var("GITHUB_TOKEN")
        viewer = GitHubIssueViewer(github_token=token, raise_on_failure=False, retry_attempts=3)
        assert viewer.github_token == token
        assert viewer.raise_on_failure is False
        assert viewer.retry_attempts == 3

    def test_to_dict(self, monkeypatch):
        monkeypatch.setenv("ENV_VAR", "test-token")

        token = Secret.from_env_var("ENV_VAR")

        viewer = GitHubIssueViewer(github_token=token, raise_on_failure=False, retry_attempts=3)

        data = viewer.to_dict()

        assert data == {
            "type": "haystack_integrations.components.connectors.github.issue_viewer.GitHubIssueViewer",
            "init_parameters": {
                "github_token": {"env_vars": ["ENV_VAR"], "strict": True, "type": "env_var"},
                "raise_on_failure": False,
                "retry_attempts": 3,
            },
        }

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("ENV_VAR", "test-token")

        data = {
            "type": "haystack_integrations.components.connectors.github.issue_viewer.GitHubIssueViewer",
            "init_parameters": {
                "github_token": {"env_vars": ["ENV_VAR"], "strict": True, "type": "env_var"},
                "raise_on_failure": False,
                "retry_attempts": 3,
            },
        }

        viewer = GitHubIssueViewer.from_dict(data)

        assert viewer.github_token == Secret.from_env_var("ENV_VAR")
        assert viewer.raise_on_failure is False
        assert viewer.retry_attempts == 3

    @patch("requests.get")
    def test_run(self, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.return_value.json.return_value = {
            "body": "Issue body",
            "title": "Issue title",
            "number": 123,
            "state": "open",
            "created_at": "2023-01-01T00:00:00Z",
            "updated_at": "2023-01-02T00:00:00Z",
            "user": {"login": "test_user"},
            "html_url": "https://github.com/owner/repo/issues/123",
            "comments": 2,
            "comments_url": "https://api.github.com/repos/owner/repo/issues/123/comments",
        }
        mock_get.return_value.raise_for_status.return_value = None

        mock_get.side_effect = [
            mock_get.return_value,  # First call for issue
            type(
                "Response",
                (),
                {
                    "json": lambda: [
                        {
                            "body": "Comment 1",
                            "created_at": "2023-01-01T01:00:00Z",
                            "updated_at": "2023-01-01T01:00:00Z",
                            "user": {"login": "commenter1"},
                            "html_url": "https://github.com/owner/repo/issues/123#issuecomment-1",
                        },
                        {
                            "body": "Comment 2",
                            "created_at": "2023-01-01T02:00:00Z",
                            "updated_at": "2023-01-01T02:00:00Z",
                            "user": {"login": "commenter2"},
                            "html_url": "https://github.com/owner/repo/issues/123#issuecomment-2",
                        },
                    ],
                    "raise_for_status": lambda: None,
                },
            ),
        ]

        viewer = GitHubIssueViewer()

        result = viewer.run(url="https://github.com/owner/repo/issues/123")

        assert len(result["documents"]) == 3  # 1 issue + 2 comments
        assert result["documents"][0].meta["type"] == "issue"
        assert result["documents"][1].meta["type"] == "comment"
        assert result["documents"][2].meta["type"] == "comment"

        assert mock_get.call_count == 2

    @patch("requests.get")
    def test_run_error_handling(self, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.side_effect = requests.RequestException("API Error")

        viewer = GitHubIssueViewer(raise_on_failure=False)

        result = viewer.run(url="https://github.com/owner/repo/issues/123")

        assert len(result["documents"]) == 1
        assert result["documents"][0].meta["type"] == "error"
        assert result["documents"][0].meta["error"] is True

        viewer = GitHubIssueViewer(raise_on_failure=True)
        with pytest.raises(requests.RequestException):
            viewer.run(url="https://github.com/owner/repo/issues/123")

    @patch("requests.get")
    def test_run_retries_on_connection_error(self, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        issue = {
            "body": "b",
            "title": "t",
            "number": 1,
            "state": "open",
            "created_at": "x",
            "updated_at": "y",
            "user": {"login": "u"},
            "html_url": "https://github.com/o/r/issues/1",
            "comments": 0,
            "comments_url": "c",
        }
        ok = MagicMock()
        ok.json.return_value = issue
        ok.raise_for_status.return_value = None
        mock_get.side_effect = [requests.ConnectionError("reset"), ok]

        viewer = GitHubIssueViewer(retry_attempts=3)
        result = viewer.run(url="https://github.com/o/r/issues/1")

        assert len(result["documents"]) == 1
        assert result["documents"][0].meta["type"] == "issue"
        assert result["documents"][0].content == "b"
        assert mock_get.call_count == 2

    @patch("requests.get")
    def test_run_retries_comment_fetch_on_connection_error(self, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        issue = MagicMock()
        issue.json.return_value = {
            "body": "Issue body",
            "title": "Issue title",
            "number": 123,
            "state": "open",
            "created_at": "2023-01-01T00:00:00Z",
            "updated_at": "2023-01-02T00:00:00Z",
            "user": {"login": "test_user"},
            "html_url": "https://github.com/owner/repo/issues/123",
            "comments": 1,
            "comments_url": "https://api.github.com/repos/owner/repo/issues/123/comments",
        }
        issue.raise_for_status.return_value = None

        comments = MagicMock()
        comments.json.return_value = [
            {
                "body": "Comment 1",
                "created_at": "2023-01-01T01:00:00Z",
                "updated_at": "2023-01-01T01:00:00Z",
                "user": {"login": "commenter1"},
                "html_url": "https://github.com/owner/repo/issues/123#issuecomment-1",
            }
        ]
        comments.raise_for_status.return_value = None
        mock_get.side_effect = [issue, requests.ConnectionError("reset"), comments]

        viewer = GitHubIssueViewer(retry_attempts=3)
        result = viewer.run(url="https://github.com/owner/repo/issues/123")

        assert len(result["documents"]) == 2
        assert result["documents"][0].meta["type"] == "issue"
        assert result["documents"][1].meta["type"] == "comment"
        assert mock_get.call_count == 3

    @pytest.mark.parametrize(("retry_attempts", "expected_requests"), [(-1, 1), (0, 1), (1, 2), (2, 3)])
    @patch("requests.get")
    def test_run_sends_one_request_plus_retry_attempts(self, mock_get, monkeypatch, retry_attempts, expected_requests):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.side_effect = requests.ConnectionError("reset")

        viewer = GitHubIssueViewer(retry_attempts=retry_attempts)
        with pytest.raises(requests.ConnectionError):
            viewer.run(url="https://github.com/o/r/issues/1")

        assert mock_get.call_count == expected_requests

    def test_parse_github_url(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        viewer = GitHubIssueViewer()

        owner, repo, issue_number = viewer._parse_github_url("https://github.com/owner/repo/issues/123")
        assert owner == "owner"
        assert repo == "repo"
        assert issue_number == 123

        with pytest.raises(ValueError):
            viewer._parse_github_url("https://github.com/invalid/url")

    @pytest.mark.parametrize(
        "url",
        [
            "https://github.com/../evil/issues/1",
            "https://github.com/owner/../issues/1",
            "https://github.com/./repo/issues/1",
        ],
    )
    def test_parse_github_url_rejects_dot_segments(self, url):
        viewer = GitHubIssueViewer()
        with pytest.raises(ValueError, match="Invalid repository owner or name"):
            viewer._parse_github_url(url)

    def test_get_request_headers_with_valid_token(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token-value")

        token = Secret.from_env_var("GITHUB_TOKEN")
        viewer = GitHubIssueViewer(github_token=token)

        headers = viewer._get_request_headers()

        assert "Authorization" in headers
        assert headers["Authorization"] == "Bearer test-token-value"
        assert headers["Accept"] == "application/vnd.github.v3+json"
        assert headers["User-Agent"] == "Haystack/GitHubIssueViewer"

    def test_get_request_headers_without_token(self):
        viewer = GitHubIssueViewer(github_token=None)

        headers = viewer._get_request_headers()

        assert "Authorization" not in headers
        assert headers["Accept"] == "application/vnd.github.v3+json"
        assert headers["User-Agent"] == "Haystack/GitHubIssueViewer"

    def test_get_request_headers_with_empty_token(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "")

        token = Secret.from_env_var("GITHUB_TOKEN")
        viewer = GitHubIssueViewer(github_token=token)

        headers = viewer._get_request_headers()

        assert "Authorization" not in headers
        assert headers["Accept"] == "application/vnd.github.v3+json"
        assert headers["User-Agent"] == "Haystack/GitHubIssueViewer"
