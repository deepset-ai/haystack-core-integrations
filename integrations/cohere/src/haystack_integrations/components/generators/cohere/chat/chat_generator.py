import inspect
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any, ClassVar, Literal, get_args

from haystack import component, default_from_dict, default_to_dict, logging
from haystack.components.generators.utils import _convert_streaming_chunks_to_chat_message, _normalize_messages
from haystack.dataclasses import ChatMessage, ComponentInfo, ImageContent, TextContent, ToolCall
from haystack.dataclasses.chat_message import ToolCallResultContentT
from haystack.dataclasses.streaming_chunk import (
    FinishReason,
    StreamingCallbackT,
    StreamingChunk,
    SyncStreamingCallbackT,
    ToolCallDelta,
    select_streaming_callback,
)
from haystack.tools import (
    Tool,
    ToolsType,
    _check_duplicate_tool_names,
    deserialize_tools_or_toolset_inplace,
    flatten_tools_or_toolsets,
    serialize_tools_or_toolset,
)
from haystack.utils import Secret
from haystack.utils.callable_serialization import deserialize_callable, serialize_callable

from cohere import AsyncClientV2, ChatResponse, ClientV2, StreamedChatResponseV2
from haystack_integrations.utils.cohere import validate_api_base_url

logger = logging.getLogger(__name__)


# Supported image formats based on Cohere's documentation
# See: https://docs.cohere.com/docs/image-inputs
ImageFormat = Literal["image/png", "image/jpeg", "image/webp", "image/gif"]
IMAGE_SUPPORTED_FORMATS: list[ImageFormat] = list(get_args(ImageFormat))

FINISH_REASON_MAPPING: dict[str, FinishReason] = {
    "COMPLETE": "stop",
    "STOP_SEQUENCE": "stop",
    "MAX_TOKENS": "length",
    "TOOL_CALL": "tool_calls",
}


def _format_tool(tool: Tool) -> dict[str, Any]:
    """
    Formats a Haystack Tool into Cohere's function specification format.

    The function transforms the tool's properties (name, description, parameters)
    into the structure expected by Cohere's API.

    :param tool: The Haystack Tool to format.
    :return: Dictionary formatted according to Cohere's function specification.
    """
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    }


def _format_tool_result_content(result: ToolCallResultContentT) -> str | list[dict[str, str]]:
    """
    Format a tool result as the `content` of a Cohere tool message.

    A string result is sent as a JSON object string. A list of content blocks is sent as Cohere text tool content
    blocks, since Cohere only accepts text in tool results.

    :param result: The tool result to format.
    :returns: The content of the Cohere tool message.
    :raises ValueError: If the result contains non-text content, such as an image or a file.
    """
    if isinstance(result, str):
        return json.dumps({"result": result}, ensure_ascii=False)

    content: list[dict[str, str]] = []
    for part in result:
        if isinstance(part, TextContent):
            content.append({"type": "text", "text": part.text})
        else:
            msg = f"Cohere does not support `{type(part).__name__}` in tool results. Only text is supported."
            raise ValueError(msg)
    return content


def _format_message(message: ChatMessage) -> dict[str, Any]:
    """
    Formats a Haystack ChatMessage into Cohere's chat format.

    The function handles message components including:
    - Text content
    - Image content (multimodal)
    - Tool calls
    - Tool call results

    :param message: Haystack ChatMessage to format.
    :return: A dict representing a Cohere message.
    """
    if not message.texts and not message.tool_calls and not message.tool_call_results and not message.images:
        msg = (
            "A `ChatMessage` must contain at least one `TextContent`, `ImageContent`, `ToolCall`, or `ToolCallResult`."
        )
        raise ValueError(msg)

    if message.images and not message.role.value == "user":
        msg = "`ImageContent` is only supported for user messages."
        raise ValueError(msg)

    # Format the message based on its content type
    if message.tool_call_results:
        result = message.tool_call_results[0]  # We expect one result at a time
        if result.origin.id is None:
            msg = "`ToolCall` must have a non-null `id` attribute to be used with Cohere."
            raise ValueError(msg)
        return {"role": "tool", "tool_call_id": result.origin.id, "content": _format_tool_result_content(result.result)}

    if message.tool_calls:
        tool_calls = []
        for tool_call in message.tool_calls:
            if tool_call.id is None:
                msg = "`ToolCall` must have a non-null `id` attribute to be used with Cohere."
                raise ValueError(msg)
            tool_calls.append(
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.tool_name,
                        "arguments": json.dumps(tool_call.arguments, ensure_ascii=False),
                    },
                }
            )
        return {"role": "assistant", "tool_calls": tool_calls, "tool_plan": message.text if message.text else ""}

    if message.role.value == "user":
        if not message.images and not message.text:
            msg = "A `ChatMessage` from user must contain at least one non-empty `TextContent` or `ImageContent`."
            raise ValueError(msg)

        # Handle multimodal content (text + images)
        if message.images:
            # Validate image formats
            for image in message.images:
                if image.mime_type not in IMAGE_SUPPORTED_FORMATS:
                    supported_formats = ", ".join(IMAGE_SUPPORTED_FORMATS)
                    msg = (
                        f"Unsupported image format: {image.mime_type}. "
                        f"Cohere supports the following formats: {supported_formats}"
                    )
                    raise ValueError(msg)

        # Build multimodal content following Cohere's API specification
        content_parts: list[dict[str, Any]] = []
        for part in message._content:
            if isinstance(part, TextContent) and part.text:
                content_parts.append({"type": "text", "text": part.text})
            elif isinstance(part, ImageContent):
                # Cohere expects base64 data URI format
                # See: https://docs.cohere.com/docs/image-inputs
                image_url = f"data:{part.mime_type};base64,{part.base64_image}"
                content_parts.append({"type": "image_url", "image_url": {"url": image_url}})

        return {"role": "user", "content": content_parts}

    if message.role.value == "assistant":
        if not message.text:
            msg = "A `ChatMessage` from assistant without tool calls must contain a non-empty `TextContent`."
            raise ValueError(msg)
        return {"role": "assistant", "content": [{"type": "text", "text": message.text}]}

    if message.role.value == "system":
        if not message.text:
            msg = "A `ChatMessage` from system calls must contain a non-empty `TextContent`."
            raise ValueError(msg)
        return {"role": "system", "content": [{"type": "text", "text": message.text}]}

    msg = f"Unsupported message role: {message.role.value}"
    raise ValueError(msg)


def _parse_response(chat_response: ChatResponse, model: str) -> ChatMessage:
    """
    Parses Cohere's chat response into a Haystack ChatMessage.

    Extracts and organizes various response components including:
    - Text content
    - Tool calls
    - Usage statistics
    - Citations
    - Metadata

    :param chat_response: Response from Cohere's chat API.
    :param model: The name of the model that generated the response.
    :return: A Haystack ChatMessage containing the formatted response.
    """
    # Extract text content from the response
    text_content = ""
    if chat_response.message.content:
        for content_item in chat_response.message.content:
            if content_item.type == "text":
                text_content = content_item.text

    # Extract tool calls if present in the response
    tool_calls = None
    if chat_response.message.tool_calls:
        tool_calls = []
        for tc in chat_response.message.tool_calls:
            if tc.function and tc.function.name and tc.function.arguments and isinstance(tc.function.arguments, str):
                tool_calls.append(
                    ToolCall(id=tc.id, tool_name=tc.function.name, arguments=json.loads(tc.function.arguments))
                )
        # If a tool plan is provided we use that as our text content over the default text content
        text_content = chat_response.message.tool_plan or text_content

    # Create metadata for the message
    resolved_finish_reason = None
    if chat_response.finish_reason:
        resolved_finish_reason = FINISH_REASON_MAPPING.get(chat_response.finish_reason, chat_response.finish_reason)
    base_meta = {
        "model": model,
        "index": 0,
        "finish_reason": resolved_finish_reason,
        "citations": chat_response.message.citations,
    }
    # In V2, token usage is part of the response object, not the message
    if chat_response.usage and chat_response.usage.billed_units:
        base_meta["usage"] = {
            "prompt_tokens": chat_response.usage.billed_units.input_tokens,
            "completion_tokens": chat_response.usage.billed_units.output_tokens,
        }

    message = ChatMessage.from_assistant(text=text_content, tool_calls=tool_calls, meta=base_meta)
    return message


def _convert_cohere_chunk_to_streaming_chunk(
    chunk: StreamedChatResponseV2,
    model: str,
    component_info: ComponentInfo | None = None,
    global_index: int = 0,
    previous_original_chunks: list[StreamedChatResponseV2] | None = None,
) -> StreamingChunk:
    """
    Converts a Cohere streaming response chunk to a StreamingChunk.

    References the Cohere API documentation for the structure of the chunk.

    https://docs.cohere.com/reference/chat-stream
    https://docs.cohere.com/reference/chat#response.body.finish_reason

    :param chunk: The chunk returned by the Cohere API.
    :param component_info: An optional `ComponentInfo` object containing information about the component that
        generated the chunk, such as the component name and type.
    :param model: The model name for metadata.
    :param global_index: The index of the current block in the sequence of chunks.

    :returns:
        A StreamingChunk object representing the content of the chunk from the Cohere API.
    """
    # Initialize default values
    content = ""
    index = global_index
    start = False
    finish_reason = None
    tool_calls = None
    meta: dict[str, Any] = {"model": model}

    if chunk.type == "content-delta" and chunk.delta and chunk.delta.message:
        if chunk.delta.message and chunk.delta.message.content and chunk.delta.message.content.text is not None:
            content = chunk.delta.message.content.text
        # If the previous chunk is a content-start chunk, we set start to True for the first content-delta chunk
        if previous_original_chunks and previous_original_chunks[-1].type == "content-start":
            start = True

    elif chunk.type == "tool-plan-delta" and chunk.delta and chunk.delta.message:
        if chunk.delta.message and chunk.delta.message.tool_plan is not None:
            content = chunk.delta.message.tool_plan
        # If the previous chunk is a message-start chunk, we set start to True for the first tool-plan-delta chunk
        if previous_original_chunks and previous_original_chunks[-1].type == "message-start":
            start = True

    elif chunk.type == "tool-call-start" and chunk.delta and chunk.delta.message:
        if chunk.delta.message and chunk.delta.message.tool_calls:
            tool_call = chunk.delta.message.tool_calls
            function = tool_call.function
            if function is not None and function.name is not None:
                tool_calls = [ToolCallDelta(index=global_index, id=tool_call.id, tool_name=function.name)]
                start = True  # This starts a tool call
                if tool_call.id is not None:
                    meta["tool_call_id"] = tool_call.id

    elif chunk.type == "tool-call-delta" and chunk.delta and chunk.delta.message:
        if (
            chunk.delta.message
            and chunk.delta.message.tool_calls
            and chunk.delta.message.tool_calls.function
            and chunk.delta.message.tool_calls.function.arguments is not None
        ):
            arguments = chunk.delta.message.tool_calls.function.arguments
            tool_calls = [ToolCallDelta(index=global_index, arguments=arguments)]

    elif chunk.type == "citation-start":
        # Each citation-start chunk carries one Citation object in delta.message.citations.
        # Collect it here so _parse_streaming_response can aggregate them into the final message
        # meta, matching the behavior of the non-streaming path which returns citations via
        # chat_response.message.citations.
        delta = getattr(chunk, "delta", None)
        if delta and delta.message:
            citation = getattr(delta.message, "citations", None)
            if citation is not None:
                meta["citations"] = [citation]

    elif chunk.type == "message-end":
        finish_reason_raw = getattr(chunk.delta, "finish_reason", None)
        finish_reason = FINISH_REASON_MAPPING.get(finish_reason_raw) if finish_reason_raw else None

        # The Cohere API is subject to changes in how usage data is returned. We try to support both dict and objects.
        usage_data = getattr(chunk.delta, "usage", None)
        prompt_tokens, completion_tokens = 0.0, 0.0
        if isinstance(usage_data, dict):
            try:
                prompt_tokens = usage_data["billed_units"]["input_tokens"]
                completion_tokens = usage_data["billed_units"]["output_tokens"]
            except KeyError:
                pass
        elif (
            usage_data is not None
            and hasattr(usage_data, "billed_units")
            and usage_data.billed_units
            and usage_data.billed_units.input_tokens is not None
            and usage_data.billed_units.output_tokens is not None
        ):
            prompt_tokens = usage_data.billed_units.input_tokens
            completion_tokens = usage_data.billed_units.output_tokens

        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}

        meta["finish_reason"] = finish_reason_raw
        meta["usage"] = usage

    return StreamingChunk(
        content=content,
        component_info=component_info,
        index=index,
        tool_calls=tool_calls,
        start=start,
        finish_reason=finish_reason,
        meta=meta,
    )


def _parse_streaming_response(
    response: Iterator[StreamedChatResponseV2],
    model: str,
    streaming_callback: SyncStreamingCallbackT,
    component_info: ComponentInfo,
) -> ChatMessage:
    """
    Parses Cohere's streaming chat response.

    Loops through each stream object from Cohere and converts it into a StreamingChunk.
    """
    original_chunks: list[StreamedChatResponseV2] = []
    chunks: list[StreamingChunk] = []
    global_index = 0

    for chunk in response:
        if chunk.type in ["tool-call-start", "content-start", "citation-start"]:
            global_index += 1

        streaming_chunk = _convert_cohere_chunk_to_streaming_chunk(
            chunk=chunk,
            component_info=component_info,
            model=model,
            global_index=global_index,
            previous_original_chunks=original_chunks,
        )

        original_chunks.append(chunk)
        chunks.append(streaming_chunk)
        streaming_callback(streaming_chunk)

    message = _convert_streaming_chunks_to_chat_message(chunks=chunks)

    # Aggregate citations collected from citation-start chunks into the message meta,
    # mirroring the non-streaming path which sets meta["citations"] from chat_response.message.citations.
    citations = [c for sc in chunks for c in (sc.meta.get("citations") or [])]
    message.meta["citations"] = citations if citations else None

    return message


async def _parse_async_streaming_response(
    response: AsyncIterator[StreamedChatResponseV2],
    model: str,
    streaming_callback: StreamingCallbackT,
    component_info: ComponentInfo,
) -> ChatMessage:
    """
    Parses Cohere's async streaming chat response into a Haystack ChatMessage.
    """
    original_chunks: list[StreamedChatResponseV2] = []
    chunks: list[StreamingChunk] = []
    global_index = 0

    async for chunk in response:
        if chunk.type in ["tool-call-start", "content-start", "citation-start"]:
            global_index += 1

        streaming_chunk = _convert_cohere_chunk_to_streaming_chunk(
            chunk=chunk,
            component_info=component_info,
            model=model,
            global_index=global_index,
            previous_original_chunks=original_chunks,
        )

        original_chunks.append(chunk)
        chunks.append(streaming_chunk)
        # sync callbacks are allowed in async contexts with Haystack >= 3.0, so only await async ones
        callback_result = streaming_callback(streaming_chunk)
        if inspect.isawaitable(callback_result):
            await callback_result

    message = _convert_streaming_chunks_to_chat_message(chunks=chunks)

    citations = [c for sc in chunks for c in (sc.meta.get("citations") or [])]
    message.meta["citations"] = citations if citations else None

    return message


@component
class CohereChatGenerator:
    """
    Completes chats using Cohere's models using cohere.ClientV2 `chat` endpoint.

    This component supports both text-only and multimodal (text + image) conversations
    using Cohere's vision models like Command A Vision.

    Supported image formats: PNG, JPEG, WEBP, GIF (non-animated).
    Maximum 20 images per request with 20MB total limit.

    You can customize how the chat response is generated by passing parameters to the
    Cohere API through the `**generation_kwargs` parameter. You can do this when
    initializing or running the component. Any parameter that works with
     `cohere.ClientV2.chat` will work here too.
    For details, see [Cohere API](https://docs.cohere.com/reference/chat).

    Below is an example of how to use the component:

    ### Simple example
    ```python
    from haystack.dataclasses import ChatMessage
    from haystack.utils import Secret
    from haystack_integrations.components.generators.cohere import CohereChatGenerator

    client = CohereChatGenerator(api_key=Secret.from_env_var("COHERE_API_KEY"))
    messages = [ChatMessage.from_user("What's Natural Language Processing?")]
    client.run(messages)

    # Output: {'replies': [ChatMessage(_role=<ChatRole.ASSISTANT: 'assistant'>,
    # _content=[TextContent(text='Natural Language Processing (NLP) is an interdisciplinary...
    ```

    ### Multimodal example
    ```python
    from haystack.dataclasses import ChatMessage, ImageContent
    from haystack.utils import Secret
    from haystack_integrations.components.generators.cohere import CohereChatGenerator

    # Create an image from file path or base64
    image_content = ImageContent.from_file_path("path/to/your/image.jpg")

    # Create a multimodal message with both text and image
    messages = [ChatMessage.from_user(content_parts=["What's in this image?", image_content])]

    # Use a multimodal model like Command A Vision
    client = CohereChatGenerator(model="command-a-vision-07-2025", api_key=Secret.from_env_var("COHERE_API_KEY"))
    response = client.run(messages)
    print(response)
    ```

    ### Advanced example

    CohereChatGenerator supports Haystack's tooling architecture, so it can drive tool calls in an `Agent`.

    ```python
    from haystack.components.agents import Agent
    from haystack.dataclasses import ChatMessage
    from haystack.tools import Tool
    from haystack_integrations.components.generators.cohere import CohereChatGenerator

    # Create a weather tool
    def weather(city: str) -> str:
        return f"The weather in {city} is sunny and 32°C"

    weather_tool = Tool(
        name="weather",
        description="useful to determine the weather in a given location",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The name of the city to get weather for, e.g. Paris, London",
                }
            },
            "required": ["city"],
        },
        function=weather,
    )

    # The Agent calls the tool and feeds the result back to the model
    agent = Agent(chat_generator=CohereChatGenerator(), tools=[weather_tool])
    result = agent.run(messages=[ChatMessage.from_user("What's the weather like in Paris?")])

    print(result["last_message"].text)
    # Output: "The weather in Paris is sunny and 32°C."
    ```
    """

    SUPPORTED_MODELS: ClassVar[list[str]] = [
        "command-a-03-2025",
        "command-r7b-12-2024",
        "command-a-translate-08-2025",
        "command-a-reasoning-08-2025",
        "command-a-vision-07-2025",
        "command-r-08-2024",
        "command-r-plus-08-2024",
        "command-r-03-2024",
        "command-r-plus-04-2024",
        "command-r-plus",
        "command-r",
        "command-light",
        "command",
    ]
    """A non-exhaustive list of chat models supported by this component.
    See https://docs.cohere.com/docs/models#command for the full list."""

    def __init__(
        self,
        api_key: Secret = Secret.from_env_var(["COHERE_API_KEY", "CO_API_KEY"]),
        model: str = "command-a-03-2025",
        streaming_callback: StreamingCallbackT | None = None,
        api_base_url: str | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        """
        Initialize the CohereChatGenerator instance.

        :param api_key: The API key for the Cohere API.
        :param model: The name of the model to use. You can use models from the `command` family.
        :param streaming_callback: A callback function that is called when a new token is received from the stream.
            The callback function accepts [StreamingChunk](https://docs.haystack.deepset.ai/docs/data-classes#streamingchunk)
            as an argument.
        :param api_base_url: The base URL of the Cohere API. The Cohere client appends the endpoint path to it.
        :param generation_kwargs: Other parameters to use for the model during generation. For a list of parameters,
            see [Cohere Chat endpoint](https://docs.cohere.com/reference/chat).
            Some of the parameters are:
            - 'messages': A list of messages between the user and the model, meant to give the model
              conversational context for responding to the user's message.
            - 'system_message': When specified, adds a system message at the beginning of the conversation.
            - 'citation_quality': Defaults to `accurate`. Dictates the approach taken to generating citations
              as part of the RAG flow by allowing the user to specify whether they want
              `accurate` results or `fast` results.
            - 'temperature': A non-negative float that tunes the degree of randomness in generation. Lower temperatures
              mean less random generations.
        :param tools: A list of Tool and/or Toolset objects, or a single Toolset that the model can use.
            Each tool should have a unique name.
        :param timeout:
            Timeout for Cohere client calls. If not set, it defaults to the default set by the Cohere client.
        :param max_retries:
            Maximum number of retries to attempt for failed requests. If not set, it defaults to the default set by
            the Cohere client.

        :raises ValueError: If `api_base_url` is a full endpoint URL rather than a base URL.
        """
        _check_duplicate_tool_names(flatten_tools_or_toolsets(tools))

        if not api_base_url:
            api_base_url = "https://api.cohere.com"
        validate_api_base_url(api_base_url)

        self.api_key = api_key
        self.model = model
        self.streaming_callback = streaming_callback
        self.api_base_url = api_base_url
        self.generation_kwargs = generation_kwargs or {}
        self.tools = tools
        self.timeout = timeout
        self.max_retries = max_retries

        self.client: ClientV2 | None = None
        self.async_client: AsyncClientV2 | None = None

    def _client_kwargs(self) -> dict[str, Any]:
        """Build the keyword arguments used to create a Cohere client."""
        client_kwargs: dict[str, Any] = {
            "api_key": self.api_key.resolve_value(),
            "base_url": self.api_base_url,
            "client_name": "haystack",
        }
        if self.timeout is not None:
            client_kwargs["timeout"] = self.timeout

        if self.max_retries is not None:
            client_kwargs["max_retries"] = self.max_retries
        return client_kwargs

    def warm_up(self) -> None:
        """Create the synchronous Cohere client."""
        if self.client is None:
            self.client = ClientV2(**self._client_kwargs())

    async def warm_up_async(self) -> None:
        """Create the asynchronous Cohere client."""
        if self.async_client is None:
            self.async_client = AsyncClientV2(**self._client_kwargs())

    def _get_telemetry_data(self) -> dict[str, Any]:
        """
        Data that is sent to Posthog for usage analytics.
        """
        return {"model": self.model}

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
                Dictionary with serialized data.
        """
        callback_name = serialize_callable(self.streaming_callback) if self.streaming_callback else None
        return default_to_dict(
            self,
            model=self.model,
            streaming_callback=callback_name,
            api_base_url=self.api_base_url,
            api_key=self.api_key,
            generation_kwargs=self.generation_kwargs,
            tools=serialize_tools_or_toolset(self.tools),
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CohereChatGenerator":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary to deserialize from.
        :returns:
               Deserialized component.
        """
        init_params = data.get("init_parameters", {})
        deserialize_tools_or_toolset_inplace(init_params, key="tools")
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
        Invoke the chat endpoint based on the provided messages and generation parameters.

        :param messages: list of `ChatMessage` instances representing the input messages.
            If a string is provided, it is converted to a list containing a ChatMessage with user role.
        :param generation_kwargs: additional keyword arguments for chat generation. These are merged per key
            with the `generation_kwargs` passed at initialization: keys provided here take precedence, keys set
            only at initialization are kept.
            For more details on the parameters supported by the Cohere API, refer to the
            Cohere [documentation](https://docs.cohere.com/reference/chat).
        :param tools: A list of Tool and/or Toolset objects, or a single Toolset for which the model can prepare calls.
            If set, it will override the `tools` parameter set during component initialization. Pass an empty
            list to disable tools for this call.
        :param streaming_callback: A callback function that is called when a new token is received from the stream.
            The callback function accepts StreamingChunk as an argument.

        :returns: A dictionary with the following keys:
            - `replies`: a list of `ChatMessage` instances representing the generated responses.
        """
        self.warm_up()
        assert self.client is not None
        messages = _normalize_messages(messages)

        # update generation kwargs by merging with the generation kwargs passed to the run method
        generation_kwargs = {**self.generation_kwargs, **(generation_kwargs or {})}

        # Handle tools
        tools = tools if tools is not None else self.tools
        flattened_tools = flatten_tools_or_toolsets(tools)
        if flattened_tools:
            _check_duplicate_tool_names(flattened_tools)
            generation_kwargs["tools"] = [_format_tool(tool) for tool in flattened_tools]

        formatted_messages = [_format_message(message) for message in messages]

        streaming_callback = select_streaming_callback(
            init_callback=self.streaming_callback, runtime_callback=streaming_callback, requires_async=False
        )

        if streaming_callback:
            component_info = ComponentInfo.from_component(self)
            streamed_response = self.client.chat_stream(
                model=self.model,
                # Cohere frequently updates their message type definitions, so we use dicts and ignore mypy here
                messages=formatted_messages,  # type: ignore[arg-type]
                **generation_kwargs,
            )
            chat_message = _parse_streaming_response(
                response=streamed_response,
                model=self.model,
                streaming_callback=streaming_callback,
                component_info=component_info,
            )
        else:
            response = self.client.chat(
                model=self.model,
                # Cohere frequently updates their message type definitions, so we use dicts and ignore mypy here
                messages=formatted_messages,  # type: ignore[arg-type]
                **generation_kwargs,
            )
            chat_message = _parse_response(response, self.model)

        return {"replies": [chat_message]}

    @component.output_types(replies=list[ChatMessage])
    async def run_async(
        self,
        messages: list[ChatMessage] | str,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        streaming_callback: StreamingCallbackT | None = None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Asynchronously invoke the chat endpoint based on the provided messages and generation parameters.

        :param messages: list of `ChatMessage` instances representing the input messages.
            If a string is provided, it is converted to a list containing a ChatMessage with user role.
        :param generation_kwargs: additional keyword arguments for chat generation. These are merged per key
            with the `generation_kwargs` passed at initialization: keys provided here take precedence, keys set
            only at initialization are kept.
            For more details on the parameters supported by the Cohere API, refer to the
            Cohere [documentation](https://docs.cohere.com/reference/chat).
        :param tools: A list of Tool and/or Toolset objects, or a single Toolset for which the model can prepare calls.
            If set, it will override the `tools` parameter set during component initialization. Pass an empty
            list to disable tools for this call.
        :param streaming_callback: A callback function that is called when a new token is received from the stream.
        :returns: A dictionary with the following keys:
            - `replies`: a list of `ChatMessage` instances representing the generated responses.
        """
        await self.warm_up_async()
        assert self.async_client is not None
        messages = _normalize_messages(messages)

        # update generation kwargs by merging with the generation kwargs passed to the run method
        generation_kwargs = {**self.generation_kwargs, **(generation_kwargs or {})}

        # Handle tools
        tools = tools if tools is not None else self.tools
        flattened_tools = flatten_tools_or_toolsets(tools)
        if flattened_tools:
            _check_duplicate_tool_names(flattened_tools)
            generation_kwargs["tools"] = [_format_tool(tool) for tool in flattened_tools]

        formatted_messages = [_format_message(message) for message in messages]

        streaming_callback = select_streaming_callback(
            init_callback=self.streaming_callback, runtime_callback=streaming_callback, requires_async=True
        )

        if streaming_callback:
            component_info = ComponentInfo.from_component(self)
            streamed_response = self.async_client.chat_stream(
                model=self.model,
                # Cohere frequently updates their message type definitions, so we use dicts and ignore mypy here
                messages=formatted_messages,  # type: ignore[arg-type]
                **generation_kwargs,
            )
            chat_message = await _parse_async_streaming_response(
                response=streamed_response,
                model=self.model,
                streaming_callback=streaming_callback,
                component_info=component_info,
            )
        else:
            response = await self.async_client.chat(
                model=self.model,
                # Cohere frequently updates their message type definitions, so we use dicts and ignore mypy here
                messages=formatted_messages,  # type: ignore[arg-type]
                **generation_kwargs,
            )
            chat_message = _parse_response(response, self.model)

        return {"replies": [chat_message]}
