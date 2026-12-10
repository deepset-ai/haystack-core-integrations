# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import inspect
import json
from collections.abc import AsyncIterable, Iterable
from datetime import UTC, datetime
from typing import Any

from haystack import component, default_from_dict, default_to_dict, logging
from haystack.components.generators.utils import _convert_streaming_chunks_to_chat_message, _normalize_messages
from haystack.dataclasses import (
    ChatMessage,
    ComponentInfo,
    ReasoningContent,
    StreamingCallbackT,
    StreamingChunk,
    SyncStreamingCallbackT,
    ToolCall,
    ToolCallDelta,
    select_streaming_callback,
)
from haystack.dataclasses.streaming_chunk import FinishReason
from haystack.tools import (
    ToolsType,
    _check_duplicate_tool_names,
    deserialize_tools_or_toolset_inplace,
    flatten_tools_or_toolsets,
    serialize_tools_or_toolset,
)
from haystack.utils import Secret, deserialize_callable, serialize_callable
from haystack.utils.hf import convert_message_to_hf_format
from haystack.utils.url_validation import is_valid_http_url
from huggingface_hub import (
    AsyncInferenceClient,
    ChatCompletionInputFunctionDefinition,
    ChatCompletionInputStreamOptions,
    ChatCompletionInputTool,
    ChatCompletionOutput,
    ChatCompletionOutputToolCall,
    ChatCompletionStreamOutput,
    InferenceClient,
)

from haystack_integrations.common.huggingface_api.utils import (
    HFGenerationAPIType,
    HFModelType,
    _check_valid_model,
    _check_valid_model_async,
)

logger = logging.getLogger(__name__)


def _convert_message_to_hf_format_with_json_tool_arguments(message: ChatMessage) -> dict[str, Any]:
    hf_message = convert_message_to_hf_format(message)
    for tool_call in hf_message.get("tool_calls", []):
        arguments = tool_call["function"]["arguments"]
        if isinstance(arguments, dict):
            tool_call["function"]["arguments"] = json.dumps(arguments)
    return hf_message


def _convert_hfapi_tool_calls(hfapi_tool_calls: list["ChatCompletionOutputToolCall"] | None) -> list[ToolCall]:
    """
    Convert HuggingFace API tool calls to a list of Haystack ToolCall.

    :param hfapi_tool_calls: The HuggingFace API tool calls to convert.
    :returns: A list of ToolCall objects.

    """
    if not hfapi_tool_calls:
        return []

    tool_calls = []

    for hfapi_tc in hfapi_tool_calls:
        hf_arguments = hfapi_tc.function.arguments

        arguments: dict[str, Any] | None = None
        if isinstance(hf_arguments, dict):
            arguments = hf_arguments
        elif isinstance(hf_arguments, str):
            try:
                parsed_arguments = json.loads(hf_arguments) if hf_arguments else {}
            except json.JSONDecodeError:
                logger.warning(
                    "HuggingFace API returned a malformed JSON string for tool call arguments. This tool call "
                    "will be skipped. Tool call ID: {_id}, Tool name: {_name}, Arguments: {_arguments}",
                    _id=hfapi_tc.id,
                    _name=hfapi_tc.function.name,
                    _arguments=hf_arguments,
                )
            else:
                if isinstance(parsed_arguments, dict):
                    arguments = parsed_arguments
                else:
                    logger.warning(
                        "HuggingFace API returned tool call arguments that did not decode to a JSON object. This tool "
                        "call will be skipped. Tool call ID: {_id}, Tool name: {_name}, Arguments: {_arguments}",
                        _id=hfapi_tc.id,
                        _name=hfapi_tc.function.name,
                        _arguments=hf_arguments,
                    )
        else:
            logger.warning(
                "HuggingFace API returned tool call arguments of type {_type}. Valid types are dict and str. This tool "
                "call will be skipped. Tool call ID: {_id}, Tool name: {_name}, Arguments: {_arguments}",
                _type=type(hf_arguments).__name__,
                _id=hfapi_tc.id,
                _name=hfapi_tc.function.name,
                _arguments=hf_arguments,
            )

        if arguments is not None:
            tool_calls.append(ToolCall(tool_name=hfapi_tc.function.name, arguments=arguments, id=hfapi_tc.id))

    return tool_calls


def _extract_reasoning_content(message_or_delta: Any) -> ReasoningContent | None:
    """
    Extract reasoning content from a HuggingFace API message or delta object.

    :param message_or_delta: The HuggingFace message or delta object that may contain reasoning.
    :returns: ReasoningContent if reasoning is present, None otherwise.
    """
    if hasattr(message_or_delta, "reasoning") and message_or_delta.reasoning:
        return ReasoningContent(reasoning_text=message_or_delta.reasoning)
    return None


def _resolve_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """
    Resolve ``$ref`` references in a JSON schema by inlining ``$defs`` definitions.

    The HuggingFace API does not support ``$defs`` and ``$ref`` in tool parameter schemas.
    This function expands all ``$ref`` pointers and removes the ``$defs`` section.

    :param schema: A JSON schema dict potentially containing ``$defs`` and ``$ref``.
    :returns: A new schema dict with all references resolved and ``$defs`` removed.
    """
    defs = schema.get("$defs", {})
    if not defs:
        return schema

    def _resolve(obj: Any, resolving: set[str] | None = None) -> Any:
        if resolving is None:
            resolving = set()
        if isinstance(obj, dict):
            if "$ref" in obj:
                ref_path = obj["$ref"]
                ref_prefix = "#/$defs/"
                if isinstance(ref_path, str) and ref_path.startswith(ref_prefix):
                    def_name = ref_path.removeprefix(ref_prefix)
                    if def_name in defs and def_name not in resolving:
                        return _resolve(defs[def_name], resolving | {def_name})
            return {k: _resolve(v, resolving) for k, v in obj.items() if k != "$defs"}
        if isinstance(obj, list):
            return [_resolve(item, resolving) for item in obj]
        return obj

    return _resolve(schema)


def _convert_tools_to_hfapi_tools(tools: ToolsType | None) -> list["ChatCompletionInputTool"] | None:
    if not tools:
        return None

    hf_tools = []
    for tool in flatten_tools_or_toolsets(tools):
        hf_tools.append(
            ChatCompletionInputTool(
                function=ChatCompletionInputFunctionDefinition(
                    name=tool.name,
                    description=tool.description,
                    parameters=_resolve_schema_refs(tool.parameters),
                ),
                type="function",
            )
        )

    return hf_tools


def _map_hf_finish_reason_to_haystack(
    finish_reason: str | None,
    has_tool_calls: bool = False,
) -> FinishReason | None:
    """
    Map HuggingFace finish reasons to Haystack FinishReason literals.

    HuggingFace finish reasons (can be found here https://huggingface.github.io/text-generation-inference/ under
    FinishReason):
    - "length": number of generated tokens == `max_new_tokens`
    - "eos_token": the model generated its end of sequence token
    - "stop_sequence": the model generated a text included in `stop_sequences`

    :param finish_reason: The provider's finish reason, or `None` for an unfinished response.
    :param has_tool_calls: Whether the response contains tool calls, including earlier streaming chunks.
    :returns: The corresponding Haystack FinishReason or None.
    """
    if finish_reason is None:
        return None

    # A partial tool call does not turn truncation or filtering into a successful tool completion.
    if finish_reason == "length":
        return "length"
    if finish_reason == "content_filter":
        return "content_filter"

    if has_tool_calls or finish_reason == "tool_calls":
        return "tool_calls"

    # "stop", "eos_token" and "stop_sequence" all indicate a natural stop.
    return "stop"


def _get_streaming_block_info(
    content: str,
    reasoning: ReasoningContent | None,
    tool_calls: list[ToolCallDelta],
    last_content_chunk: StreamingChunk | None,
) -> tuple[int | None, bool]:
    """Return the display block index and whether a new block starts."""
    if tool_calls:
        # The function name marks the start of a tool call.
        start = last_content_chunk is None or not last_content_chunk.tool_calls or bool(tool_calls[0].tool_name)
    elif reasoning:
        start = last_content_chunk is None or not last_content_chunk.reasoning
    elif not content:
        return None, False
    elif not content.strip():
        # Whitespace continues existing text but does not open a block.
        if last_content_chunk is not None and last_content_chunk.content:
            return last_content_chunk.index, False
        return None, False
    else:
        start = last_content_chunk is None or not last_content_chunk.content

    index = last_content_chunk.index if last_content_chunk is not None else None
    if start:
        index = index + 1 if index is not None else 0

    return index, start


def _convert_chat_completion_stream_output_to_streaming_chunk(
    chunk: "ChatCompletionStreamOutput",
    last_content_chunk: StreamingChunk | None = None,
    component_info: ComponentInfo | None = None,
    tool_calls_seen: bool = False,
    last_finish_reason: FinishReason | None = None,
) -> StreamingChunk:
    """
    Converts the Hugging Face API ChatCompletionStreamOutput to a StreamingChunk.
    """
    meta: dict[str, Any] = {"model": chunk.model, "received_at": datetime.now(UTC).isoformat()}
    usage = None
    if chunk.usage:
        usage = {"prompt_tokens": chunk.usage.prompt_tokens, "completion_tokens": chunk.usage.completion_tokens}
        meta["usage"] = usage

    # Choices is empty if include_usage is set to True where the usage information is returned.
    if len(chunk.choices) == 0:
        meta["usage"] = usage
        return StreamingChunk(
            content="",
            meta=meta,
            component_info=component_info,
        )

    # n is unused, so the API always returns only one choice
    # the argument is probably allowed for compatibility with OpenAI
    # see https://huggingface.co/docs/huggingface_hub/package_reference/inference_client#huggingface_hub.InferenceClient.chat_completion.n
    choice = chunk.choices[0]
    meta["finish_reason"] = choice.finish_reason
    tool_calls = []
    for tool_call in choice.delta.tool_calls or []:
        if tool_call.index is None:
            msg = "Hugging Face returned a streaming tool call without an index."
            raise ValueError(msg)
        function = tool_call.function
        tool_calls.append(
            ToolCallDelta(
                index=tool_call.index,
                id=tool_call.id,
                tool_name=function.name if function else None,
                arguments=function.arguments if function else None,
            )
        )

    content = choice.delta.content or ""
    reasoning = _extract_reasoning_content(choice.delta)
    index, start = _get_streaming_block_info(content, reasoning, tool_calls, last_content_chunk)

    mapped_finish_reason = _map_hf_finish_reason_to_haystack(
        choice.finish_reason,
        has_tool_calls=tool_calls_seen or bool(tool_calls) or choice.delta.tool_call_id is not None,
    )
    if mapped_finish_reason == last_finish_reason:
        # Some providers repeat the terminal reason in a later event.
        mapped_finish_reason = None

    return StreamingChunk(
        content=content,
        meta=meta,
        component_info=component_info,
        index=index,
        start=start,
        tool_calls=tool_calls or None,
        finish_reason=mapped_finish_reason,
        reasoning=reasoning,
    )


@component
class HuggingFaceAPIChatGenerator:
    """
    Completes chats using Hugging Face APIs.

    HuggingFaceAPIChatGenerator uses the [ChatMessage](https://docs.haystack.deepset.ai/docs/chatmessage)
    format for input and output. Use it to generate text with Hugging Face APIs:
    - [Serverless Inference API (Inference Providers)](https://huggingface.co/docs/inference-providers)
    - [Paid Inference Endpoints](https://huggingface.co/inference-endpoints)
    - [Self-hosted Text Generation Inference](https://github.com/huggingface/text-generation-inference)

    ### Usage examples

    #### With the serverless inference API (Inference Providers) - free tier available

    ```python
    from haystack_integrations.components.generators.huggingface_api import HuggingFaceAPIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack.utils import Secret
    from haystack_integrations.common.huggingface_api.utils import HFGenerationAPIType

    messages = [ChatMessage.from_system("\\nYou are a helpful, respectful and honest assistant"),
                ChatMessage.from_user("What's Natural Language Processing?")]

    # the api_type can be expressed using the HFGenerationAPIType enum or as a string
    api_type = HFGenerationAPIType.SERVERLESS_INFERENCE_API
    api_type = "serverless_inference_api" # this is equivalent to the above

    generator = HuggingFaceAPIChatGenerator(api_type=api_type,
                                            api_params={"model": "Qwen/Qwen3.5-9B"},
                                            token=Secret.from_token("<your-api-key>"))

    result = generator.run(messages)
    print(result)
    ```

    #### With the serverless inference API (Inference Providers) and text+image input

    ```python
    from haystack_integrations.components.generators.huggingface_api import HuggingFaceAPIChatGenerator
    from haystack.dataclasses import ChatMessage, ImageContent
    from haystack.utils import Secret
    from haystack_integrations.common.huggingface_api.utils import HFGenerationAPIType

    # Create an image from file path, URL, or base64
    image = ImageContent.from_file_path("path/to/your/image.jpg")

    # Create a multimodal message with both text and image
    messages = [ChatMessage.from_user(content_parts=["Describe this image in detail", image])]

    generator = HuggingFaceAPIChatGenerator(
        api_type=HFGenerationAPIType.SERVERLESS_INFERENCE_API,
        api_params={
            "model": "Qwen/Qwen3.5-9B",  # Vision Language Model
        },
        token=Secret.from_token("<your-api-key>")
    )

    result = generator.run(messages)
    print(result)
    ```

    #### With paid inference endpoints

    ```python
    from haystack_integrations.components.generators.huggingface_api import HuggingFaceAPIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack.utils import Secret

    messages = [ChatMessage.from_system("\\nYou are a helpful, respectful and honest assistant"),
                ChatMessage.from_user("What's Natural Language Processing?")]

    generator = HuggingFaceAPIChatGenerator(api_type="inference_endpoints",
                                            api_params={"url": "<your-inference-endpoint-url>"},
                                            token=Secret.from_token("<your-api-key>"))

    result = generator.run(messages)
    print(result)
    ```

    #### With self-hosted text generation inference

    ```python
    from haystack_integrations.components.generators.huggingface_api import HuggingFaceAPIChatGenerator
    from haystack.dataclasses import ChatMessage

    messages = [ChatMessage.from_system("\\nYou are a helpful, respectful and honest assistant"),
                ChatMessage.from_user("What's Natural Language Processing?")]

    generator = HuggingFaceAPIChatGenerator(api_type="text_generation_inference",
                                            api_params={"url": "http://localhost:8080"})

    result = generator.run(messages)
    print(result)
    ```
    """

    def __init__(
        self,
        api_type: HFGenerationAPIType | str,
        api_params: dict[str, Any],
        token: Secret | None = Secret.from_env_var(["HF_API_TOKEN", "HF_TOKEN"], strict=False),
        generation_kwargs: dict[str, Any] | None = None,
        stop_words: list[str] | None = None,
        streaming_callback: StreamingCallbackT | None = None,
        tools: ToolsType | None = None,
        *,
        timeout: float | None = None,
    ) -> None:
        """
        Initialize the HuggingFaceAPIChatGenerator instance.

        :param api_type:
            The type of Hugging Face API to use. Available types:
            - `text_generation_inference`: See [TGI](https://github.com/huggingface/text-generation-inference).
            - `inference_endpoints`: See [Inference Endpoints](https://huggingface.co/inference-endpoints).
            - `serverless_inference_api`: See
            [Serverless Inference API - Inference Providers](https://huggingface.co/docs/inference-providers).
        :param api_params:
            A dictionary with the following keys:
            - `model`: Hugging Face model ID. Required when `api_type` is `SERVERLESS_INFERENCE_API`.
            A routing suffix such as `model:provider` or `model:fastest` is supported.
            - `provider`: Optional serverless provider name. Omit it or use `"auto"` for automatic routing.
            - `url`: URL of the inference endpoint. Required when `api_type` is `INFERENCE_ENDPOINTS` or
            `TEXT_GENERATION_INFERENCE`.
            - Other parameters specific to the chosen API type, such as `timeout`, `headers`, etc.
        :param timeout:
            Inference request timeout in seconds. `None` disables the timeout.
        :param token:
            The Hugging Face token to use as HTTP bearer authorization.
            Check your HF token in your [account settings](https://huggingface.co/settings/tokens).
        :param generation_kwargs:
            A dictionary with keyword arguments to customize text generation.
                Some examples: `max_tokens`, `temperature`, `top_p`.
                For details, see [Hugging Face chat_completion documentation](https://huggingface.co/docs/huggingface_hub/package_reference/inference_client#huggingface_hub.InferenceClient.chat_completion).
        :param stop_words:
            An optional list of strings representing the stop words.
        :param streaming_callback:
            An optional callable for handling streaming responses.
        :param tools:
            A list of Tool and/or Toolset objects, or a single Toolset for which the model can prepare calls.
            The chosen model and provider must support tool/function calling, including streaming when a callback
            is supplied. See [Hugging Face tool calling](https://huggingface.co/docs/inference-providers/guides/function-calling).
        :raises ValueError:
            If the required `model` or `url` is missing from `api_params`, the `url` is invalid, the `api_type`
            is unknown, or duplicate tool names are provided.
        """
        if isinstance(api_type, str):
            api_type = HFGenerationAPIType.from_str(api_type)

        if api_type == HFGenerationAPIType.SERVERLESS_INFERENCE_API:
            model = api_params.get("model")
            if model is None:
                msg = "To use the Serverless Inference API, you need to specify the `model` parameter in `api_params`."
                raise ValueError(msg)
            model_or_url = model
        elif api_type in [HFGenerationAPIType.INFERENCE_ENDPOINTS, HFGenerationAPIType.TEXT_GENERATION_INFERENCE]:
            url = api_params.get("url")
            if url is None:
                msg = (
                    "To use Text Generation Inference or Inference Endpoints, you need to specify the `url` parameter "
                    "in `api_params`."
                )
                raise ValueError(msg)
            if not is_valid_http_url(url):
                msg = f"Invalid URL: {url}"
                raise ValueError(msg)
            model_or_url = url
        else:
            msg = f"Unknown api_type {api_type}"
            raise ValueError(msg)

        _check_duplicate_tool_names(flatten_tools_or_toolsets(tools))

        # handle generation kwargs setup
        generation_kwargs = generation_kwargs.copy() if generation_kwargs else {}
        generation_kwargs["stop"] = generation_kwargs.get("stop", [])
        generation_kwargs["stop"].extend(stop_words or [])
        generation_kwargs.setdefault("max_tokens", 512)

        self.api_type = api_type
        self.api_params = api_params
        self.timeout = timeout
        self.token = token
        self.generation_kwargs = generation_kwargs
        self.streaming_callback = streaming_callback
        self.tools = tools
        self._model_or_url = model_or_url
        self._client: InferenceClient | None = None
        self._async_client: AsyncInferenceClient | None = None

    def _client_kwargs(self) -> dict[str, Any]:
        """Build the keyword arguments used to create Hugging Face clients."""
        return {
            "model": self._model_or_url,
            "timeout": self.timeout,
            "token": self.token.resolve_value() if self.token else None,
            **{k: v for k, v in self.api_params.items() if k not in ("model", "url")},
        }

    def warm_up(self) -> None:
        """Create the synchronous Hugging Face client."""
        if self._client is None:
            if self.api_type == HFGenerationAPIType.SERVERLESS_INFERENCE_API:
                _check_valid_model(self._model_or_url.partition(":")[0], HFModelType.GENERATION, self.token)
            self._client = InferenceClient(**self._client_kwargs())

    async def warm_up_async(self) -> None:
        """Create the asynchronous Hugging Face client."""
        if self._async_client is None:
            if self.api_type == HFGenerationAPIType.SERVERLESS_INFERENCE_API:
                await _check_valid_model_async(self._model_or_url.partition(":")[0], HFModelType.GENERATION, self.token)
            self._async_client = AsyncInferenceClient(**self._client_kwargs())

    def close(self) -> None:
        """Close the synchronous Hugging Face client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """Close the asynchronous Hugging Face client."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this component to a dictionary.

        :returns:
            A dictionary containing the serialized component.
        """
        callback_name = serialize_callable(self.streaming_callback) if self.streaming_callback else None
        return default_to_dict(
            self,
            api_type=str(self.api_type),
            api_params=self.api_params,
            timeout=self.timeout,
            token=self.token,
            generation_kwargs=self.generation_kwargs,
            streaming_callback=callback_name,
            tools=serialize_tools_or_toolset(self.tools),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HuggingFaceAPIChatGenerator":
        """
        Deserialize this component from a dictionary.
        """
        deserialize_tools_or_toolset_inplace(data["init_parameters"], key="tools")
        init_params = data.get("init_parameters", {})
        serialized_callback_handler = init_params.get("streaming_callback")
        if serialized_callback_handler:
            data["init_parameters"]["streaming_callback"] = deserialize_callable(serialized_callback_handler)
        return default_from_dict(cls, data)

    @component.output_types(replies=list[ChatMessage])
    def run(
        self,
        messages: list[ChatMessage] | str,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        streaming_callback: StreamingCallbackT | None = None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Invoke the text generation inference based on the provided messages and generation parameters.

        :param messages:
            A list of ChatMessage objects representing the input messages. If a string is provided, it is converted
            to a list containing a ChatMessage with user role.
        :param generation_kwargs:
            Additional keyword arguments for text generation. These are merged per key with the
            `generation_kwargs` passed at initialization: keys provided here take precedence, keys set only
            at initialization are kept.
        :param tools:
            A list of tools or a Toolset for which the model can prepare calls. If set, it will override
            the `tools` parameter set during component initialization. This parameter can accept either a
            list of `Tool` objects or a `Toolset` instance.
        :param streaming_callback:
            An optional callable for handling streaming responses. If set, it will override the `streaming_callback`
            parameter set during component initialization.
        :raises ValueError:
            If duplicate tool names are provided.
        :returns: A dictionary with the following keys:
            - `replies`: A list containing the generated responses as ChatMessage objects.
        """
        self.warm_up()
        assert self._client is not None  # noqa: S101

        messages = _normalize_messages(messages)

        # update generation kwargs by merging with the default ones
        generation_kwargs = {**self.generation_kwargs, **(generation_kwargs or {})}

        formatted_messages = [_convert_message_to_hf_format_with_json_tool_arguments(message) for message in messages]

        tools = tools if tools is not None else self.tools
        flat_tools = flatten_tools_or_toolsets(tools)
        _check_duplicate_tool_names(flat_tools)

        # validate and select the streaming callback
        streaming_callback = select_streaming_callback(
            self.streaming_callback, streaming_callback, requires_async=False
        )

        hf_tools = _convert_tools_to_hfapi_tools(tools)

        if streaming_callback:
            return self._run_streaming(formatted_messages, generation_kwargs, streaming_callback, hf_tools)

        return self._run_non_streaming(formatted_messages, generation_kwargs, hf_tools)

    @component.output_types(replies=list[ChatMessage])
    async def run_async(
        self,
        messages: list[ChatMessage] | str,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        streaming_callback: StreamingCallbackT | None = None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Asynchronously invokes the text generation inference based on the provided messages and generation parameters.

        This is the asynchronous version of the `run` method. It has the same parameters
        and return values but can be used with `await` in an async code.

        :param messages:
            A list of ChatMessage objects representing the input messages. If a string is provided, it is converted
            to a list containing a ChatMessage with user role.
        :param generation_kwargs:
            Additional keyword arguments for text generation. These are merged per key with the
            `generation_kwargs` passed at initialization: keys provided here take precedence, keys set only
            at initialization are kept.
        :param tools:
            A list of tools or a Toolset for which the model can prepare calls. If set, it will override the `tools`
            parameter set during component initialization. This parameter can accept either a list of `Tool` objects
            or a `Toolset` instance.
        :param streaming_callback:
            An optional callable for handling streaming responses. If set, it will override the `streaming_callback`
            parameter set during component initialization.
        :raises ValueError:
            If duplicate tool names are provided.
        :returns: A dictionary with the following keys:
            - `replies`: A list containing the generated responses as ChatMessage objects.
        """
        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101

        messages = _normalize_messages(messages)

        # update generation kwargs by merging with the default ones
        generation_kwargs = {**self.generation_kwargs, **(generation_kwargs or {})}

        formatted_messages = [_convert_message_to_hf_format_with_json_tool_arguments(message) for message in messages]

        tools = tools if tools is not None else self.tools
        flat_tools = flatten_tools_or_toolsets(tools)
        _check_duplicate_tool_names(flat_tools)

        # validate and select the streaming callback
        streaming_callback = select_streaming_callback(self.streaming_callback, streaming_callback, requires_async=True)

        hf_tools = _convert_tools_to_hfapi_tools(tools)

        if streaming_callback:
            return await self._run_streaming_async(formatted_messages, generation_kwargs, streaming_callback, hf_tools)

        return await self._run_non_streaming_async(formatted_messages, generation_kwargs, hf_tools)

    def _run_streaming(
        self,
        messages: list[dict[str, str]],
        generation_kwargs: dict[str, Any],
        streaming_callback: SyncStreamingCallbackT,
        tools: list["ChatCompletionInputTool"] | None = None,
    ) -> dict[str, list[ChatMessage]]:
        assert self._client is not None  # noqa: S101
        api_output: Iterable[ChatCompletionStreamOutput] = self._client.chat_completion(
            messages,
            tools=tools,
            stream=True,
            stream_options=ChatCompletionInputStreamOptions(include_usage=True),
            **generation_kwargs,
        )

        component_info = ComponentInfo.from_component(self)
        streaming_chunks: list[StreamingChunk] = []
        last_content_chunk = None
        tool_calls_seen = False
        last_finish_reason = None
        for chunk in api_output:
            streaming_chunk = _convert_chat_completion_stream_output_to_streaming_chunk(
                chunk=chunk,
                last_content_chunk=last_content_chunk,
                component_info=component_info,
                tool_calls_seen=tool_calls_seen,
                last_finish_reason=last_finish_reason,
            )
            if streaming_chunk.index is not None:
                last_content_chunk = streaming_chunk
            tool_calls_seen = tool_calls_seen or bool(streaming_chunk.tool_calls)
            last_finish_reason = streaming_chunk.finish_reason or last_finish_reason
            streaming_chunks.append(streaming_chunk)
            streaming_callback(streaming_chunk)

        message = _convert_streaming_chunks_to_chat_message(chunks=streaming_chunks)
        if message.meta.get("usage") is None:
            message.meta["usage"] = {"prompt_tokens": 0, "completion_tokens": 0}

        return {"replies": [message]}

    def _run_non_streaming(
        self,
        messages: list[dict[str, str]],
        generation_kwargs: dict[str, Any],
        tools: list["ChatCompletionInputTool"] | None = None,
    ) -> dict[str, list[ChatMessage]]:
        assert self._client is not None  # noqa: S101
        api_chat_output: ChatCompletionOutput = self._client.chat_completion(
            messages=messages, tools=tools, **generation_kwargs
        )

        if api_chat_output.choices is None or len(api_chat_output.choices) == 0:
            return {"replies": []}

        # n is unused, so the API always returns only one choice
        # the argument is probably allowed for compatibility with OpenAI
        # see https://huggingface.co/docs/huggingface_hub/package_reference/inference_client#huggingface_hub.InferenceClient.chat_completion.n
        choice = api_chat_output.choices[0]

        text = choice.message.content

        tool_calls = _convert_hfapi_tool_calls(choice.message.tool_calls)

        # Extract reasoning content if present
        reasoning = _extract_reasoning_content(choice.message)

        mapped_finish_reason = _map_hf_finish_reason_to_haystack(
            choice.finish_reason or None,
            has_tool_calls=bool(choice.message.tool_calls) or choice.message.tool_call_id is not None,
        )
        meta: dict[str, Any] = {
            "model": self._client.model,
            "finish_reason": mapped_finish_reason,
            "index": choice.index,
        }

        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        if api_chat_output.usage:
            usage = {
                "prompt_tokens": api_chat_output.usage.prompt_tokens,
                "completion_tokens": api_chat_output.usage.completion_tokens,
            }
        meta["usage"] = usage

        message = ChatMessage.from_assistant(text=text, tool_calls=tool_calls, reasoning=reasoning, meta=meta)
        return {"replies": [message]}

    async def _run_streaming_async(
        self,
        messages: list[dict[str, str]],
        generation_kwargs: dict[str, Any],
        streaming_callback: StreamingCallbackT,
        tools: list["ChatCompletionInputTool"] | None = None,
    ) -> dict[str, list[ChatMessage]]:
        assert self._async_client is not None  # noqa: S101
        api_output: AsyncIterable[ChatCompletionStreamOutput] = await self._async_client.chat_completion(
            messages,
            tools=tools,
            stream=True,
            stream_options=ChatCompletionInputStreamOptions(include_usage=True),
            **generation_kwargs,
        )

        component_info = ComponentInfo.from_component(self)
        streaming_chunks: list[StreamingChunk] = []
        last_content_chunk = None
        tool_calls_seen = False
        last_finish_reason = None
        async for chunk in api_output:
            stream_chunk = _convert_chat_completion_stream_output_to_streaming_chunk(
                chunk=chunk,
                last_content_chunk=last_content_chunk,
                component_info=component_info,
                tool_calls_seen=tool_calls_seen,
                last_finish_reason=last_finish_reason,
            )
            if stream_chunk.index is not None:
                last_content_chunk = stream_chunk
            tool_calls_seen = tool_calls_seen or bool(stream_chunk.tool_calls)
            last_finish_reason = stream_chunk.finish_reason or last_finish_reason
            streaming_chunks.append(stream_chunk)
            # sync callbacks are allowed in async contexts with Haystack >= 3.0, so only await async ones
            callback_result = streaming_callback(stream_chunk)
            if inspect.isawaitable(callback_result):
                await callback_result

        message = _convert_streaming_chunks_to_chat_message(chunks=streaming_chunks)
        if message.meta.get("usage") is None:
            message.meta["usage"] = {"prompt_tokens": 0, "completion_tokens": 0}

        return {"replies": [message]}

    async def _run_non_streaming_async(
        self,
        messages: list[dict[str, str]],
        generation_kwargs: dict[str, Any],
        tools: list["ChatCompletionInputTool"] | None = None,
    ) -> dict[str, list[ChatMessage]]:
        assert self._async_client is not None  # noqa: S101
        api_chat_output: ChatCompletionOutput = await self._async_client.chat_completion(
            messages=messages, tools=tools, **generation_kwargs
        )

        if api_chat_output.choices is None or len(api_chat_output.choices) == 0:
            return {"replies": []}

        choice = api_chat_output.choices[0]

        text = choice.message.content

        tool_calls = _convert_hfapi_tool_calls(choice.message.tool_calls)

        # Extract reasoning content if present
        reasoning = _extract_reasoning_content(choice.message)

        mapped_finish_reason = _map_hf_finish_reason_to_haystack(
            choice.finish_reason or None,
            has_tool_calls=bool(choice.message.tool_calls) or choice.message.tool_call_id is not None,
        )
        meta: dict[str, Any] = {
            "model": self._async_client.model,
            "finish_reason": mapped_finish_reason,
            "index": choice.index,
        }

        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        if api_chat_output.usage:
            usage = {
                "prompt_tokens": api_chat_output.usage.prompt_tokens,
                "completion_tokens": api_chat_output.usage.completion_tokens,
            }
        meta["usage"] = usage

        message = ChatMessage.from_assistant(text=text, tool_calls=tool_calls, reasoning=reasoning, meta=meta)
        return {"replies": [message]}
