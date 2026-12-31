# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock, patch

import pytest
import requests
from haystack.utils import Secret

from haystack_integrations.components.connectors.github.file_editor import Command, GitHubFileEditor


class TestGitHubFileEditor:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        editor = GitHubFileEditor()
        assert editor.github_token is not None
        assert editor.github_token.resolve_value() == "test-token"
        assert editor.default_repo is None
        assert editor.default_branch == "main"
        assert editor.raise_on_failure is True

    def test_init_with_parameters(self):
        token = Secret.from_token("test-token")
        editor = GitHubFileEditor(github_token=token, repo="owner/repo", branch="feature", raise_on_failure=False)
        assert editor.github_token == token
        assert editor.default_repo == "owner/repo"
        assert editor.default_branch == "feature"
        assert editor.raise_on_failure is False

        with pytest.raises(TypeError):
            GitHubFileEditor(github_token="not_a_secret")

    def test_to_dict(self, monkeypatch):
        monkeypatch.setenv("ENV_VAR", "test-token")

        token = Secret.from_env_var("ENV_VAR")

        editor = GitHubFileEditor(github_token=token, repo="owner/repo", branch="feature", raise_on_failure=False)

        data = editor.to_dict()

        assert data == {
            "type": "haystack_integrations.components.connectors.github.file_editor.GitHubFileEditor",
            "init_parameters": {
                "github_token": {"env_vars": ["ENV_VAR"], "strict": True, "type": "env_var"},
                "repo": "owner/repo",
                "branch": "feature",
                "raise_on_failure": False,
            },
        }

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("ENV_VAR", "test-token")
        data = {
            "type": "haystack_integrations.components.connectors.github.file_editor.GitHubFileEditor",
            "init_parameters": {
                "github_token": {"env_vars": ["ENV_VAR"], "strict": True, "type": "env_var"},
                "repo": "owner/repo",
                "branch": "feature",
                "raise_on_failure": False,
            },
        }

        editor = GitHubFileEditor.from_dict(data)

        assert editor.github_token == Secret.from_env_var("ENV_VAR")
        assert editor.default_repo == "owner/repo"
        assert editor.default_branch == "feature"
        assert editor.raise_on_failure is False

    @patch("requests.get")
    @patch("requests.put")
    def test_run_edit(self, mock_put, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.return_value.json.return_value = {
            "content": "SGVsbG8gV29ybGQ=",  # Base64 encoded "Hello World"
            "sha": "abc123",
        }
        mock_get.return_value.raise_for_status.return_value = None
        mock_put.return_value.raise_for_status.return_value = None

        editor = GitHubFileEditor()

        result = editor.run(
            command=Command.EDIT,
            payload={"path": "test.txt", "original": "Hello", "replacement": "Hi", "message": "Update greeting"},
            repo="owner/repo",
            branch="main",
        )

        assert result["result"] == "Edit successful"

        mock_get.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/contents/test.txt",
            headers={
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "Haystack/GitHubFileEditor",
                "Authorization": "Bearer test-token",
            },
            params={"ref": "main"},
            timeout=10,
        )

        mock_put.assert_called_once()
        put_call = mock_put.call_args
        assert put_call[0][0] == "https://api.github.com/repos/owner/repo/contents/test.txt"
        assert put_call[1]["json"]["message"] == "Update greeting"
        assert put_call[1]["json"]["sha"] == "abc123"
        assert put_call[1]["json"]["branch"] == "main"

    @pytest.mark.parametrize("parents", [["def456"], ["def456", "fed321"]])
    @patch("requests.get")
    @patch("requests.patch")
    def test_run_undo(self, mock_patch, mock_get, monkeypatch, parents):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        # On a merge, the merged branch's tip can precede the first parent in the commit list.
        commits = [
            {"author": {"login": "testuser"}, "sha": "abc123", "parents": [{"sha": sha} for sha in parents]},
            {"sha": parents[-1]},
        ]

        def get_side_effect(url, **kwargs):
            response = Mock()
            if url == "https://api.github.com/user":
                response.json.return_value = {"login": "testuser"}
            else:
                response.json.return_value = commits[: kwargs["params"]["per_page"]]
            return response

        mock_get.side_effect = get_side_effect
        mock_patch.return_value.raise_for_status.return_value = None

        editor = GitHubFileEditor()

        result = editor.run(
            command=Command.UNDO, payload={"message": "Undo last change"}, repo="owner/repo", branch="main"
        )

        assert result["result"] == "Successfully undid last change"

        mock_patch.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/git/refs/heads/main",
            headers={
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "Haystack/GitHubFileEditor",
                "Authorization": "Bearer test-token",
            },
            json={"sha": "def456", "force": True},
            timeout=10,
        )

    @patch("requests.put")
    def test_run_create(self, mock_put, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_put.return_value.raise_for_status.return_value = None

        editor = GitHubFileEditor()

        result = editor.run(
            command=Command.CREATE,
            payload={"path": "new.txt", "content": "New file content", "message": "Create new file"},
            repo="owner/repo",
            branch="main",
        )

        assert result["result"] == "File created successfully"

        mock_put.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/contents/new.txt",
            headers={
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "Haystack/GitHubFileEditor",
                "Authorization": "Bearer test-token",
            },
            json={
                "message": "Create new file",
                "content": "TmV3IGZpbGUgY29udGVudA==",  # Base64 encoded "New file content"
                "branch": "main",
            },
            timeout=10,
        )

    @patch("requests.get")
    @patch("requests.delete")
    def test_run_delete(self, mock_delete, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.return_value.json.return_value = {
            "content": "SGVsbG8gV29ybGQ=",  # Base64 encoded "Hello World"
            "sha": "abc123",
        }
        mock_get.return_value.raise_for_status.return_value = None

        mock_delete.return_value.raise_for_status.return_value = None

        editor = GitHubFileEditor()

        result = editor.run(
            command=Command.DELETE,
            payload={"path": "test.txt", "message": "Delete file"},
            repo="owner/repo",
            branch="main",
        )

        assert result["result"] == "File deleted successfully"

        mock_get.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/contents/test.txt",
            headers={
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "Haystack/GitHubFileEditor",
                "Authorization": "Bearer test-token",
            },
            params={"ref": "main"},
            timeout=10,
        )

        mock_delete.assert_called_once_with(
            "https://api.github.com/repos/owner/repo/contents/test.txt",
            headers={
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "Haystack/GitHubFileEditor",
                "Authorization": "Bearer test-token",
            },
            json={"message": "Delete file", "sha": "abc123", "branch": "main"},
            timeout=10,
        )

    @patch("requests.get")
    def test_run_error_handling(self, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.side_effect = requests.RequestException("API Error")

        editor = GitHubFileEditor(raise_on_failure=False)

        result = editor.run(
            command=Command.EDIT,
            payload={"path": "test.txt", "original": "Hello", "replacement": "Hi", "message": "Update greeting"},
            repo="owner/repo",
            branch="main",
        )

        assert "Error: API Error" in result["result"]

        editor = GitHubFileEditor(raise_on_failure=True)
        with pytest.raises(requests.RequestException):
            editor.run(
                command=Command.EDIT,
                payload={"path": "test.txt", "original": "Hello", "replacement": "Hi", "message": "Update greeting"},
                repo="owner/repo",
                branch="main",
            )

    def test_get_request_headers_with_empty_token(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "")

        editor = GitHubFileEditor()

        headers = editor._get_request_headers()

        assert "Authorization" not in headers
        assert headers["Accept"] == "application/vnd.github.v3+json"
        assert headers["User-Agent"] == "Haystack/GitHubFileEditor"

    @pytest.mark.parametrize(
        "file_b64,original,expected",
        [
            ("SGVsbG8gV29ybGQ=", "missing", "Error: Original string not found in file"),
            ("SGVsbG8gSGVsbG8=", "Hello", "Error: Original string appears multiple times. Please provide more context"),
        ],
    )
    @patch("requests.get")
    def test_run_edit_string_edge_cases(self, mock_get, file_b64, original, expected, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.return_value.json.return_value = {"content": file_b64, "sha": "abc123"}
        mock_get.return_value.raise_for_status.return_value = None

        editor = GitHubFileEditor()
        result = editor.run(
            command=Command.EDIT,
            payload={"path": "f.txt", "original": original, "replacement": "X", "message": "m"},
            repo="owner/repo",
            branch="main",
        )
        assert result["result"] == expected

    @patch("requests.patch")
    @patch("requests.get")
    def test_run_undo_initial_commit(self, mock_get, mock_patch, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.return_value.json.side_effect = [
            [{"author": {"login": "testuser"}, "sha": "abc123", "parents": []}],
            {"login": "testuser"},
        ]

        result = GitHubFileEditor().run(command=Command.UNDO, payload={}, repo="owner/repo")

        assert result["result"] == "Error: Cannot undo the initial commit"
        mock_patch.assert_not_called()

    @pytest.mark.parametrize("author", [{"login": "different_user"}, None])
    @patch("requests.get")
    def test_run_undo_not_last_user(self, mock_get, monkeypatch, author):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        mock_get.return_value.raise_for_status.return_value = None
        mock_get.return_value.json.side_effect = [
            [{"author": author, "sha": "sha1"}],
            {"login": "another_user"},
        ]

        editor = GitHubFileEditor()
        result = editor.run(command=Command.UNDO, payload={"message": "m"}, repo="owner/repo", branch="main")
        assert result["result"] == "Error: Last commit was not made by the current user"

    @pytest.mark.parametrize(
        "kwargs,expected_substring",
        [
            ({"command": Command.EDIT, "payload": {}}, "Error: No repository specified"),
            (
                {"command": "bogus", "payload": {}, "repo": "owner/repo"},
                None,
            ),
        ],
    )
    def test_run_validation_errors(self, kwargs, expected_substring, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        editor = GitHubFileEditor()
        if expected_substring is None:
            with pytest.raises(ValueError):
                editor.run(**kwargs)
        else:
            result = editor.run(**kwargs)
            assert expected_substring in result["result"]

    @patch("requests.get")
    def test_run_command_as_string(self, mock_get, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.return_value.json.return_value = {"content": "SGVsbG8=", "sha": "abc"}
        mock_get.return_value.raise_for_status.return_value = None

        editor = GitHubFileEditor(repo="owner/repo")
        with patch.object(editor, "_update_file", return_value=True):
            result = editor.run(
                command="EDIT",
                payload={"path": "f.txt", "original": "Hello", "replacement": "Hi", "message": "m"},
            )
        assert result["result"] == "Edit successful"

    @pytest.mark.parametrize(
        "command,payload",
        [
            (Command.UNDO, {"message": "m"}),
            (Command.CREATE, {"path": "n.txt", "content": "x", "message": "m"}),
            (Command.DELETE, {"path": "n.txt", "message": "m"}),
        ],
    )
    @patch("requests.get")
    def test_run_command_error_handling_no_raise(self, mock_get, command, payload, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.side_effect = requests.RequestException("API Error")

        editor = GitHubFileEditor(raise_on_failure=False)
        with (
            patch("requests.put", side_effect=requests.RequestException("API Error")),
            patch("requests.delete", side_effect=requests.RequestException("API Error")),
        ):
            result = editor.run(command=command, payload=payload, repo="owner/repo", branch="main")
        assert "Error: API Error" in result["result"]

    @pytest.mark.parametrize("path", ["../../../other/repo/contents/x", "a/../b", "./x", "a//b"])
    @pytest.mark.parametrize(
        "command,payload",
        [
            (Command.EDIT, {"original": "Hello", "replacement": "Hi", "message": "m"}),
            (Command.CREATE, {"content": "x", "message": "m"}),
            (Command.DELETE, {"message": "m"}),
        ],
    )
    @patch("requests.delete")
    @patch("requests.put")
    @patch("requests.get")
    def test_run_rejects_invalid_path(self, mock_get, mock_put, mock_delete, command, payload, path, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        payload = {**payload, "path": path}

        editor = GitHubFileEditor(repo="owner/repo", raise_on_failure=False)
        result = editor.run(command=command, payload=payload)
        assert result["result"].startswith("Error")

        editor = GitHubFileEditor(repo="owner/repo", raise_on_failure=True)
        with pytest.raises(ValueError, match="Invalid path"):
            editor.run(command=command, payload=payload)

        mock_get.assert_not_called()
        mock_put.assert_not_called()
        mock_delete.assert_not_called()

    @pytest.mark.parametrize(
        "path,expected_url",
        [
            ("src/app.py", "https://api.github.com/repos/owner/repo/contents/src/app.py"),
            ("docs/a b#1?.md", "https://api.github.com/repos/owner/repo/contents/docs/a%20b%231%3F.md"),
            # A literal "%2e%2e" is a file name, not an encoded dot segment
            ("%2e%2e/x", "https://api.github.com/repos/owner/repo/contents/%252e%252e/x"),
        ],
    )
    @pytest.mark.parametrize(
        "command,payload",
        [
            (Command.EDIT, {"original": "Hello", "replacement": "Hi", "message": "m"}),
            (Command.CREATE, {"content": "x", "message": "m"}),
            (Command.DELETE, {"message": "m"}),
        ],
    )
    @patch("requests.delete")
    @patch("requests.put")
    @patch("requests.get")
    def test_run_encodes_path(self, mock_get, mock_put, mock_delete, command, payload, path, expected_url, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
        mock_get.return_value.json.return_value = {"content": "SGVsbG8gV29ybGQ=", "sha": "abc123"}

        editor = GitHubFileEditor(repo="owner/repo")
        editor.run(command=command, payload={**payload, "path": path})

        urls = [call.args[0] for mock in (mock_get, mock_put, mock_delete) for call in mock.call_args_list]
        assert urls
        for url in urls:
            assert url == expected_url
            # requests/urllib3 normalize the URL before sending it, so check the URL that actually goes out
            prepared_url = requests.Request("PUT", url).prepare().url
            assert prepared_url.startswith("https://api.github.com/repos/owner/repo/contents/")
            assert prepared_url == expected_url

    @patch("requests.patch")
    @patch("requests.get")
    def test_run_undo_rejects_invalid_branch(self, mock_get, mock_patch, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        editor = GitHubFileEditor(repo="owner/repo", raise_on_failure=False)
        result = editor.run(command=Command.UNDO, payload={"message": "m"}, branch="../../other/x")

        assert result["result"].startswith("Error: Invalid branch")
        mock_get.assert_not_called()
        mock_patch.assert_not_called()

    @pytest.mark.parametrize("repo", ["../evil", "owner/..", "a/b/c", "."])
    @patch("requests.put")
    def test_run_rejects_invalid_repo(self, mock_put, repo, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")

        editor = GitHubFileEditor(raise_on_failure=False)
        with pytest.raises(ValueError):
            editor.run(command=Command.CREATE, payload={"path": "x.txt", "content": "x", "message": "m"}, repo=repo)

        mock_put.assert_not_called()
