# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from haystack.utils import Secret

from haystack_integrations.components.generators.imagineart import ImagineArtImageGenerator

MODULE = "haystack_integrations.components.generators.imagineart.imagineart_image_generator"


def _response(data):
    response = MagicMock()
    response.json.return_value = {"data": data}
    return response


def _generator(**kwargs):
    kwargs.setdefault("api_key", Secret.from_token("test-key"))
    kwargs.setdefault("poll_interval", 0.01)
    return ImagineArtImageGenerator(**kwargs)


class TestInit:
    def test_defaults(self):
        generator = _generator()
        assert generator.model == "imagineart-2.0"
        assert generator.api_base_url == "https://api.imagine.art/v1"

    def test_unsupported_model(self):
        with pytest.raises(ValueError, match="Unsupported model"):
            _generator(model="imagineart-2.0-edit")

    def test_style_rejected_for_model_without_styles(self):
        with pytest.raises(ValueError, match="does not accept a style"):
            _generator(style="vivid")

    def test_to_dict_from_dict_round_trip(self, monkeypatch):
        monkeypatch.setenv("IMAGINE_API_KEY", "test-key")
        generator = _generator(
            api_key=Secret.from_env_var("IMAGINE_API_KEY"),
            model="imagineart-1.5",
            aspect_ratio="16:9",
            style="vivid",
            timeout=45,
        )
        restored = ImagineArtImageGenerator.from_dict(generator.to_dict())
        assert restored.model == "imagineart-1.5"
        assert restored.aspect_ratio == "16:9"
        assert restored.style == "vivid"
        assert restored.timeout == 45
        assert restored.api_key.resolve_value() == "test-key"


class TestRun:
    @patch(f"{MODULE}.request_with_retry")
    def test_submit_poll_completed(self, mock_request):
        mock_request.side_effect = [
            _response({"id": "gen_1", "status": "pending", "model": "imagineart-2.0"}),
            _response({"id": "gen_1", "status": "processing"}),
            _response(
                {
                    "id": "gen_1",
                    "status": "completed",
                    "model": "imagineart-2.0",
                    "images": ["https://example.com/a.png"],
                }
            ),
        ]
        result = _generator().run(prompt="a lighthouse", aspect_ratio="16:9")
        assert result["images"] == ["https://example.com/a.png"]
        assert result["meta"] == {"id": "gen_1", "model": "imagineart-2.0", "status": "completed"}
        submit = mock_request.call_args_list[0].kwargs
        assert submit["method"] == "POST"
        assert submit["url"] == "https://api.imagine.art/v1/image/generate"
        assert submit["headers"]["Authorization"] == "Bearer test-key"
        assert submit["json"] == {
            "model": "imagineart-2.0",
            "input": {"prompt": "a lighthouse", "aspect_ratio": "16:9"},
        }
        poll = mock_request.call_args_list[1].kwargs
        assert poll["method"] == "GET"
        assert poll["url"] == "https://api.imagine.art/v1/generations/gen_1/status"

    @patch(f"{MODULE}.request_with_retry")
    def test_image_objects_and_style(self, mock_request):
        mock_request.return_value = _response(
            {"id": "gen_2", "status": "completed", "images": [{"url": "https://example.com/b.png"}]}
        )
        result = _generator(model="imagineart-1.5", style="kodak").run(prompt="a street")
        assert result["images"] == ["https://example.com/b.png"]
        assert mock_request.call_args.kwargs["json"]["input"]["style"] == "kodak"

    @patch(f"{MODULE}.request_with_retry")
    def test_failed_generation(self, mock_request):
        mock_request.side_effect = [
            _response({"id": "gen_3", "status": "pending"}),
            _response({"id": "gen_3", "status": "failed", "error": "upstream error"}),
        ]
        with pytest.raises(RuntimeError, match="failed: upstream error"):
            _generator().run(prompt="a lighthouse")

    @patch(f"{MODULE}.request_with_retry")
    def test_timeout(self, mock_request):
        mock_request.return_value = _response({"id": "gen_4", "status": "processing"})
        with pytest.raises(TimeoutError, match="did not finish"):
            _generator(max_poll_time=0.001).run(prompt="a lighthouse")

    def test_empty_prompt(self):
        with pytest.raises(ValueError, match="must not be empty"):
            _generator().run(prompt="  ")


class TestRunAsync:
    @pytest.mark.asyncio
    @patch(f"{MODULE}.async_request_with_retry", new_callable=AsyncMock)
    async def test_submit_poll_completed(self, mock_request):
        mock_request.side_effect = [
            _response({"id": "gen_5", "status": "pending"}),
            _response({"id": "gen_5", "status": "completed", "images": ["https://example.com/c.png"]}),
        ]
        result = await _generator().run_async(prompt="a lighthouse")
        assert result["images"] == ["https://example.com/c.png"]


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("IMAGINE_API_KEY"), reason="IMAGINE_API_KEY not set")
def test_live_generation():
    result = ImagineArtImageGenerator(model="z-image-turbo").run(prompt="a red paper plane on a white background")
    assert result["images"][0].startswith("https://")
