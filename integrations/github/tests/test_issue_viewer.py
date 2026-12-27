# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock, patch

import pytest
import requests
from haystack.utils import Secret

from haystack_integrations.components.connectors.github.issue_viewer import GitHubIssueViewer


def _comments_page(size: int) -> MagicMock:
    response = MagicMock()
    response.json.return_value = [{"body": "comment"}] * size
    return response


class TestGitHubIssueViewer:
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

    @pytest.mark.parametrize(
        ("issue_author", "comment_author"),
        [("test_user", "commenter1"), (None, "commenter1"), ("test_user", None)],
    )
    @patch("requests.get")
    def test_run(self, mock_get, monkeypatch, issue_author, comment_author):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.return_value.json.return_value = {
            "body": "Issue body",
            "title": "Issue title",
            "number": 123,
            "state": "open",
            "created_at": "2023-01-01T00:00:00Z",
            "updated_at": "2023-01-02T00:00:00Z",
            "user": {"login": issue_author} if issue_author else None,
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
                            "user": {"login": comment_author} if comment_author else None,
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

        assert [doc.meta["author"] for doc in result["documents"]] == [issue_author, comment_author, "commenter2"]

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

    @patch("requests.get")
    def test_fetch_comments_with_exactly_one_full_page(self, mock_get):
        mock_get.return_value = _comments_page(100)

        comments = GitHubIssueViewer()._fetch_comments("https://api.github.com/comments", 100)

        assert len(comments) == 100
        mock_get.assert_called_once()
        assert mock_get.call_args.kwargs["params"] == {"page": 1, "per_page": 100}

    @patch("requests.get")
    def test_fetch_comments_with_two_pages(self, mock_get):
        mock_get.side_effect = [_comments_page(100), _comments_page(1)]

        comments = GitHubIssueViewer()._fetch_comments("https://api.github.com/comments", 101)

        assert len(comments) == 101
        assert [c.kwargs["params"] for c in mock_get.call_args_list] == [
            {"page": 1, "per_page": 100},
            {"page": 2, "per_page": 100},
        ]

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
