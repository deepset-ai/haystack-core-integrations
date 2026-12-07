# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, ClassVar

from haystack import component, logging
from haystack.components.generators.chat import OpenAIResponsesChatGenerator
from haystack.dataclasses import StreamingCallbackT
from haystack.tools import ToolsType
from haystack.utils.auth import Secret

logger = logging.getLogger(__name__)


@component
class MistralResponsesChatGenerator(OpenAIResponsesChatGenerator):
    """
    Completes chats using Mistral AI models.

    Powered by the Mistral Responses API (`POST /v1/responses`, OpenAI Responses-compatible).
    See the [Mistral API docs](https://docs.mistral.ai/api/) for details.

    It uses the [ChatMessage](https://docs.haystack.deepset.ai/docs/chatmessage) format in input and output.
    You can customize generation by passing Mistral Responses API parameters through `generation_kwargs`.
    Enable reasoning with `{"reasoning": {"effort": "high"}}`. The API ignores the `reasoning_effort` and
    `prompt_mode` parameters that `MistralChatGenerator` uses.

    ### Usage example

    ```python
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.components.generators.mistral import MistralResponsesChatGenerator

    client = MistralResponsesChatGenerator(
        model="mistral-small-latest",
        generation_kwargs={"reasoning": {"effort": "high"}},
    )
    response = client.run([ChatMessage.from_user("What is 17 * 23? Answer with just the number.")])
    reply = response["replies"][0]
    print(reply.reasoning.reasoning_text)
    print(reply.text)

    >> I need to calculate 17 multiplied by 23. Let me break it down using the distributive property ...
    >> 391
    ```
    """

    SUPPORTED_MODELS: ClassVar[list[str]] = [
        "mistral-medium-latest",
        "mistral-medium",
        "mistral-medium-2604",
        "mistral-medium-3",
        "mistral-medium-3-5",
        "mistral-medium-3.5",
        "mistral-vibe-cli-with-tools",
        "codestral-2508",
        "codestral-latest",
        "mistral-code-latest",
        "mistral-code-fim-latest",
        "mistral-vibe-cli-latest",
        "mistral-small-latest",
        "mistral-small-2603",
        "mistral-vibe-cli-fast",
        "magistral-medium-latest",
        "magistral-small-latest",
        "voxtral-small-2507",
        "voxtral-small-latest",
        "mistral-large-2512",
        "mistral-large-latest",
        "mistral-large-4",
        "mistral-large-4-0",
        "ministral-3b-2512",
        "ministral-3b-latest",
        "ministral-8b-2512",
        "ministral-8b-latest",
        "ministral-14b-2512",
        "ministral-14b-latest",
    ]
    """A list of models supported by Mistral AI
    see [Mistral AI docs](https://docs.mistral.ai/getting-started/models) for more information
    and send a GET HTTP request to "https://api.mistral.ai/v1/models" for a full list of model IDs."""

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("MISTRAL_API_KEY"),
        model: str = "mistral-small-latest",
        streaming_callback: StreamingCallbackT | None = None,
        api_base_url: str | None = "https://api.mistral.ai/v1",
        generation_kwargs: dict[str, Any] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        tools: ToolsType | list[dict] | None = None,
        tools_strict: bool = False,
        http_client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Creates an instance of MistralResponsesChatGenerator.

        :param api_key:
            The Mistral API key.
        :param model:
            The name of the Mistral model to use.
        :param streaming_callback:
            A callback function that is called when a new token is received from the stream.
            The callback function accepts `StreamingChunk` as an argument.
        :param api_base_url:
            The Mistral API base URL.
        :param generation_kwargs:
            Other parameters sent directly to the Mistral Responses endpoint. Some of the supported parameters:
            - `reasoning`: Reasoning configuration for models that support it, for example `{"effort": "high"}`.
                See [Mistral reasoning docs](https://docs.mistral.ai/capabilities/reasoning/).
            - `max_output_tokens`: The maximum number of tokens the output can have.
            - `temperature`: The sampling temperature. Higher values make the output more random.
            - `top_p`: Nucleus sampling, where the model considers the tokens with `top_p` probability mass.
            - `instructions`: A system message added before the conversation.
            - `text_format`: A Pydantic model that enforces the structure of the model's response.
            - `text`: A JSON schema that enforces the structure of the model's response, passed as
                `{"format": {"type": "json_schema", ...}}`.
        :param timeout:
            The timeout for the Mistral API call. If not set, it defaults to either the `OPENAI_TIMEOUT`
            environment variable, or 30 seconds.
        :param max_retries:
            Maximum number of retries to contact Mistral after an internal error.
            If not set, it defaults to either the `OPENAI_MAX_RETRIES` environment variable, or 5.
        :param tools:
            A list of Tool and/or Toolset objects, or a single Toolset, for which the model can prepare calls.
            Each tool should have a unique name.
        :param tools_strict:
            Whether to enable strict schema adherence for tool calls.
        :param http_client_kwargs:
            A dictionary of keyword arguments to configure a custom `httpx.Client` or `httpx.AsyncClient`.
            For more information, see the [HTTPX documentation](https://www.python-httpx.org/api/#client).
        """
        super(MistralResponsesChatGenerator, self).__init__(  # noqa: UP008
            api_key=api_key,
            model=model,
            streaming_callback=streaming_callback,
            api_base_url=api_base_url,
            organization=None,
            generation_kwargs=generation_kwargs,
            timeout=timeout,
            max_retries=max_retries,
            tools=tools,
            tools_strict=tools_strict,
            http_client_kwargs=http_client_kwargs,
        )

        # The Responses API accepts these Chat Completions parameters without applying them
        for param in ("reasoning_effort", "prompt_mode"):
            if param in self.generation_kwargs:
                logger.warning(
                    "The Mistral Responses API ignores the `{param}` parameter. "
                    'Use `generation_kwargs={{"reasoning": {{"effort": ...}}}}` to enable reasoning.',
                    param=param,
                )

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this component to a dictionary.

        :returns:
            The serialized component as a dictionary.
        """
        data = super(MistralResponsesChatGenerator, self).to_dict()  # noqa: UP008
        # `organization` is an OpenAI-only init parameter that this component does not accept
        data["init_parameters"].pop("organization", None)
        return data
