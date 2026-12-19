import inspect
import itertools
import json
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import replace
from typing import Any, Literal

import httpx
from haystack import component, default_from_dict, default_to_dict
from haystack.components.generators.utils import _normalize_messages
from haystack.dataclasses import (
    ChatMessage,
    ChatRole,
    StreamingCallbackT,
    SyncStreamingCallbackT,
    TextContent,
    ToolCall,
    select_streaming_callback,
)
from haystack.dataclasses.chat_message import ReasoningContent
from haystack.dataclasses.streaming_chunk import ComponentInfo, FinishReason, StreamingChunk, ToolCallDelta
from haystack.tools import (
    ToolsType,
    _check_duplicate_tool_names,
    deserialize_tools_or_toolset_inplace,
    flatten_tools_or_toolsets,
    serialize_tools_or_toolset,
)
from haystack.utils.callable_serialization import deserialize_callable, serialize_callable
from pydantic.json_schema import JsonSchemaValue
from tenacity import RetryCallState, retry, retry_if_exception, wait_exponential

from ollama import AsyncClient, ChatResponse, Client, ResponseError

FINISH_REASON_MAPPING: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    # we skip load and unload reasons
}

HTTP_STATUS_TOO_MANY_REQUESTS = 429
HTTP_STATUS_SERVER_ERROR_MIN = 500
HTTP_STATUS_SERVER_ERROR_MAX_EXCLUSIVE = 600


def _stop_after_instance_max_retries(retry_state: RetryCallState) -> bool:
    """
    Stop retries after `self.max_retries + 1` attempts.
    """
    instance = retry_state.args[0]
    return retry_state.attempt_number >= instance.max_retries + 1


def _is_retryable_exception(exc: BaseException) -> bool:
    """
    Return True for transient failures that should be retried.

    Retries are attempted for:
    - HTTP 429 responses
    - HTTP 5xx responses
    - transport-level connection/timeout errors
    """
    if isinstance(exc, ResponseError):
        return exc.status_code == HTTP_STATUS_TOO_MANY_REQUESTS or (
            HTTP_STATUS_SERVER_ERROR_MIN <= exc.status_code < HTTP_STATUS_SERVER_ERROR_MAX_EXCLUSIVE
        )
    # ollama turns `httpx.ConnectError` into `ConnectionError` only for non-streaming requests
    return isinstance(exc, (ConnectionError, TimeoutError, httpx.TimeoutException, httpx.ConnectError))


def _start_stream(stream: Iterator[ChatResponse]) -> Iterator[ChatResponse]:
    """
    Send the streaming request by reading its first chunk, and return the whole stream.

    ollama only sends a streaming request once the returned iterator is first advanced, so reading the first chunk
    here makes request failures raise where they can be retried.
    """
    first_chunk = next(stream, None)
    return stream if first_chunk is None else itertools.chain([first_chunk], stream)


async def _start_stream_async(stream: AsyncIterator[ChatResponse]) -> AsyncIterator[ChatResponse]:
    """
    Send the streaming request by reading its first chunk, and return the whole stream.

    Async counterpart of `_start_stream`.
    """
    try:
        first_chunk = await anext(stream)
    except StopAsyncIteration:
        return stream

    async def _whole_stream() -> AsyncIterator[ChatResponse]:
        yield first_chunk
        async for chunk in stream:
            yield chunk

    return _whole_stream()


def _convert_chatmessage_to_ollama_format(message: ChatMessage) -> dict[str, Any]:
    """
    Convert a ChatMessage to the format expected by the Ollama Chat API.
    """
    text_contents = message.texts
    tool_calls = message.tool_calls
    tool_call_results = message.tool_call_results
    images = message.images

    has_content = bool(text_contents or tool_calls or tool_call_results or images)
    # An assistant message with no content parts is sent with empty content, which the API accepts
    if not has_content and not message.is_from(ChatRole.ASSISTANT):
        msg = (
            f"A `ChatMessage` from `{message.role.value}` must contain at least one `TextContent`, `ToolCall`, "
            "`ToolCallResult`, or `ImageContent`. Only assistant messages can be empty."
        )
        raise ValueError(msg)
    elif len(text_contents) + len(tool_call_results) > 1:
        msg = "For Ollama compatibility, a `ChatMessage` can contain at most one `TextContent` or `ToolCallResult`."
        raise ValueError(msg)

    ollama_msg: dict[str, Any] = {"role": message.role.value}

    if tool_call_results:
        # Ollama does not provide a way to communicate errors in tool invocations, so we ignore the error field
        tool_result = tool_call_results[0].result
        if isinstance(tool_result, str):
            content = tool_result
        elif isinstance(tool_result, Sequence):
            text_parts: list[str] = []
            for part in tool_result:
                if not isinstance(part, TextContent):
                    msg = (
                        "For Ollama compatibility, `ToolCallResult.result` must be a `str` "
                        "or a sequence of `TextContent`."
                    )
                    raise ValueError(msg)
                text_parts.append(part.text)
            content = "".join(text_parts)
        else:
            msg = "For Ollama compatibility, `ToolCallResult.result` must be a `str` or a sequence of `TextContent`."
            raise ValueError(msg)
        ollama_msg["content"] = content
        # `tool_name` tells the model which tool produced the result
        ollama_msg["tool_name"] = tool_call_results[0].origin.tool_name
        return ollama_msg

    if text_contents:
        ollama_msg["content"] = text_contents[0]
    elif not has_content:
        ollama_msg["content"] = ""
    if images:
        ollama_msg["images"] = [image.base64_image for image in images]
    if tool_calls:
        # Ollama does not support tool call id, so we ignore it
        ollama_msg["tool_calls"] = [
            {"type": "function", "function": {"name": tool_call.tool_name, "arguments": tool_call.arguments}}
            for tool_call in tool_calls
        ]
    if message.reasoning:
        ollama_msg["thinking"] = message.reasoning.reasoning_text
    return ollama_msg


def _convert_chatmessages_to_ollama_format(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    """
    Convert a list of ChatMessages to the format expected by the Ollama Chat API.

    A trailing assistant message with no text and no tool calls is left out. Ollama continues a trailing assistant
    message as a prefill, so an empty one makes the model reply with empty content or a stray `<think></think>` block.
    """
    ollama_messages = [_convert_chatmessage_to_ollama_format(m) for m in messages]
    last = ollama_messages[-1] if ollama_messages else None
    if last and last["role"] == ChatRole.ASSISTANT.value and not last.get("content") and not last.get("tool_calls"):
        ollama_messages.pop()
    return ollama_messages


def _convert_ollama_meta_to_openai_format(input_response_dict: dict) -> dict[str, Any]:
    """
    Map Ollama metadata keys onto the OpenAI-compatible names Haystack expects.

    Only build `usage` when both token counts are available. Otherwise, keep any reported count in the Ollama metadata.
    All fields that are not part of the OpenAI metadata are left unchanged in the returned dict.

    Example Ollama metadata:
    {
        'model': 'phi4:14b-q4_K_M',
        'created_at': '2025-03-09T18:38:33.004185821Z',
        'done': True,
        'done_reason': 'stop',
        'total_duration': 86627206961,
        'load_duration': 23585622554,
        'prompt_eval_count': 26,
        'prompt_eval_duration': 3426000000,
        'eval_count': 298,
        'eval_duration': 4799921000
    }
    Example OpenAI metadata:
    {
        'model': 'phi4:14b-q4_K_M',
        'finish_reason': 'stop',
        'usage': {
            'completion_tokens': 298,
            'prompt_tokens': 26,
            'total_tokens': 324,
        }
        'completion_start_time': '2025-03-09T18:38:33.004185821Z',
        'done': True,
        'total_duration': 86627206961,
        'load_duration': 23585622554,
        'prompt_eval_duration': 3426000000,
        'eval_duration': 4799921000,
    }
    """
    meta = {key: value for key, value in input_response_dict.items() if key != "message"}

    if "done_reason" in meta:
        meta["finish_reason"] = FINISH_REASON_MAPPING.get(meta.pop("done_reason") or "")
    if "created_at" in meta:
        meta["completion_start_time"] = meta.pop("created_at")
    if meta.get("eval_count") is not None and meta.get("prompt_eval_count") is not None:
        eval_count = meta.pop("eval_count")
        prompt_eval_count = meta.pop("prompt_eval_count")
        meta["usage"] = {
            "completion_tokens": eval_count,
            "prompt_tokens": prompt_eval_count,
            "total_tokens": eval_count + prompt_eval_count,
        }
    return meta


def _convert_ollama_response_to_chatmessage(ollama_response: ChatResponse) -> ChatMessage:
    """
    Convert non-streaming Ollama Chat API response to Haystack ChatMessage with the assistant role.
    """
    response_dict = ollama_response.model_dump()
    ollama_message = response_dict["message"]
    text = ollama_message["content"]
    tool_calls: list[ToolCall] = []

    if ollama_tool_calls := ollama_message.get("tool_calls"):
        for ollama_tc in ollama_tool_calls:
            tool_calls.append(
                ToolCall(
                    id=ollama_tc.get("id"),
                    tool_name=ollama_tc["function"]["name"],
                    arguments=ollama_tc["function"]["arguments"],
                )
            )

    reasoning = ollama_message.get("thinking", None)

    chat_msg = ChatMessage.from_assistant(
        text=text or None,
        tool_calls=tool_calls,
        reasoning=reasoning,
        meta=_convert_ollama_meta_to_openai_format(response_dict),
    )

    return chat_msg


def _build_chunk(
    chunk_response: ChatResponse, component_info: ComponentInfo, index: int, tool_call_index: int
) -> StreamingChunk:
    """
    Convert one Ollama stream-chunk to Haystack StreamingChunk.
    """
    chunk_response_dict = chunk_response.model_dump()
    finish_reason = FINISH_REASON_MAPPING.get(chunk_response.done_reason or "")
    tool_calls_list = []

    content = chunk_response_dict["message"]["content"]

    meta = {key: value for key, value in chunk_response_dict.items() if key != "message"}
    meta["role"] = chunk_response_dict["message"]["role"]

    thinking = chunk_response_dict["message"].get("thinking", None)
    reasoning = ReasoningContent(reasoning_text=thinking) if thinking else None

    if tool_calls := chunk_response_dict["message"].get("tool_calls"):
        # one chunk can carry several tool calls, each needs its own index
        for offset, tool_call in enumerate(tool_calls):
            tool_calls_list.append(
                ToolCallDelta(
                    index=tool_call_index + offset,
                    id=tool_call.get("id"),
                    tool_name=tool_call["function"]["name"],
                    # a tool without parameters is called with `{}`, which must stay valid JSON
                    arguments=json.dumps(tool_call["function"]["arguments"]),
                )
            )

    return StreamingChunk(
        content=content,
        meta=meta,
        index=index,
        finish_reason=finish_reason,
        component_info=component_info,
        tool_calls=tool_calls_list,
        reasoning=reasoning,
    )


@component
class OllamaChatGenerator:
    """
    Haystack Chat Generator for models served with Ollama (https://ollama.ai).

    Supports streaming, tool calls, reasoning, and structured outputs.

    Usage example:
    ```python
    from haystack_integrations.components.generators.ollama import OllamaChatGenerator
    from haystack.dataclasses import ChatMessage

    llm = OllamaChatGenerator(model="qwen3:0.6b")
    result = llm.run(messages=[ChatMessage.from_user("What is the capital of France?")])
    print(result)
    ```
    """

    def __init__(
        self,
        model: str = "qwen3:0.6b",
        url: str = "http://localhost:11434",
        generation_kwargs: dict[str, Any] | None = None,
        timeout: float = 120,
        max_retries: int = 0,
        keep_alive: float | str | None = None,
        streaming_callback: Callable[[StreamingChunk], None] | None = None,
        tools: ToolsType | None = None,
        response_format: None | Literal["json"] | JsonSchemaValue | None = None,
        think: bool | Literal["low", "medium", "high"] = False,
    ) -> None:
        """
        Create a new OllamaChatGenerator instance.

        :param model:
            The name of the model to use. The model must already be present (pulled) in the running Ollama instance.
        :param url:
            The base URL of the Ollama server (default "http://localhost:11434").
        :param generation_kwargs:
            Optional arguments to pass to the Ollama generation endpoint, such as temperature,
            top_p, and others. See the available arguments in
            [Ollama docs](https://github.com/jmorganca/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values).
        :param timeout:
            The number of seconds before throwing a timeout error from the Ollama API.
        :param max_retries:
            Maximum number of retries to attempt for failed requests (HTTP 429, 5xx, connection/timeout errors).
            Uses exponential backoff between attempts. Set to 0 (default) to disable retries.
        :param think:
            If True, the model will "think" before producing a response.
            Only [thinking models](https://ollama.com/search?c=thinking) support this feature.
            Some models like gpt-oss support different levels of thinking: "low", "medium", "high".
            The intermediate "thinking" output can be found by inspecting the `reasoning` property of the returned
            `ChatMessage`.
        :param keep_alive:
            The option that controls how long the model will stay loaded into memory following the request.
            If not set, it will use the default value from the Ollama (5 minutes).
            The value can be set to:
            - a duration string (such as "10m" or "24h")
            - a number in seconds (such as 3600)
            - any negative number which will keep the model loaded in memory (e.g. -1 or "-1m")
            - '0' which will unload the model immediately after generating a response.
        :param streaming_callback:
            A callback function that is called when a new token is received from the stream.
            The callback function accepts StreamingChunk as an argument.
        :param tools:
            A list of Tool and/or Toolset objects, or a single Toolset for which the model can prepare calls.
            Each tool should have a unique name. Not all models support tools. For a list of models compatible
            with tools, see the [models page](https://ollama.com/search?c=tools).
        :param response_format:
            The format for structured model outputs. The value can be:
            - None: No specific structure or format is applied to the response. The response is returned as-is.
            - "json": The response is formatted as a JSON object.
            - JSON Schema: The response is formatted as a JSON object
                that adheres to the specified JSON Schema. (needs Ollama ≥ 0.1.34)
        """
        flattened_tools = flatten_tools_or_toolsets(tools)
        _check_duplicate_tool_names(flattened_tools)

        self.model = model
        self.url = url
        self.generation_kwargs = generation_kwargs or {}
        self.timeout = timeout
        self.max_retries = max_retries
        self.keep_alive = keep_alive
        self.streaming_callback = streaming_callback
        self.tools = tools  # Store original tools for serialization
        self.think = think
        self.response_format = response_format

        self._client: Client | None = None
        self._async_client: AsyncClient | None = None

    def warm_up(self) -> None:
        """Create the synchronous Ollama client."""
        if self._client is None:
            self._client = Client(host=self.url, timeout=self.timeout)

    async def warm_up_async(self) -> None:
        """Create the asynchronous Ollama client."""
        if self._async_client is None:
            self._async_client = AsyncClient(host=self.url, timeout=self.timeout)

    def close(self) -> None:
        """Close the synchronous Ollama client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """Close the asynchronous Ollama client."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None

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
            url=self.url,
            generation_kwargs=self.generation_kwargs,
            timeout=self.timeout,
            max_retries=self.max_retries,
            keep_alive=self.keep_alive,
            streaming_callback=callback_name,
            tools=serialize_tools_or_toolset(self.tools),
            response_format=self.response_format,
            think=self.think,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OllamaChatGenerator":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary to deserialize from.

        :returns:
            Deserialized component.
        """
        deserialize_tools_or_toolset_inplace(data["init_parameters"], key="tools")
        if callback_ser := data["init_parameters"].get("streaming_callback"):
            data["init_parameters"]["streaming_callback"] = deserialize_callable(callback_ser)
        return default_from_dict(cls, data)

    def _handle_streaming_response(
        self,
        response_iter: Iterator[ChatResponse],
        callback: SyncStreamingCallbackT | None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Merge an Ollama streaming response into a single ChatMessage, preserving tool calls.

        Works even when arguments arrive piecemeal as str fragments or as full JSON dicts.
        """

        component_info = ComponentInfo.from_component(self)
        chunks: list[StreamingChunk] = []

        # Accumulators keyed by tool_call.index (always unique per call, even for repeated tool names)
        arg_by_index: dict[str, str] = {}
        name_by_index: dict[str, str] = {}
        id_by_index: dict[str, str | None] = {}
        index_order: list[str] = []
        tool_call_index: int = 0

        # track reasoning and content blocks to correctly set start=True on the first chunk of each block
        reasoning_started = False
        content_started = False

        # Stream
        for index, raw in enumerate(response_iter):
            chunk = _build_chunk(
                chunk_response=raw, component_info=component_info, index=index, tool_call_index=tool_call_index + 1
            )
            tool_call_index += len(raw.message.tool_calls or [])

            if chunk.reasoning:
                start = not reasoning_started or bool(chunk.tool_calls)
                reasoning_started = True
            else:
                start = (not content_started) or bool(chunk.tool_calls)
                content_started = True

            chunk = replace(chunk, start=start)
            chunks.append(chunk)

            if chunk.tool_calls:
                for tool_call in chunk.tool_calls:
                    key = str(tool_call.index)
                    args = tool_call.arguments or ""

                    if key not in index_order:
                        index_order.append(key)
                        name_by_index[key] = tool_call.tool_name or ""
                        id_by_index[key] = tool_call.id
                    arg_by_index[key] = args

            if callback:
                callback(chunk)

        # Compose final reply
        text = ""
        reasoning = ""
        for c in chunks:
            text += c.content
            reasoning += c.reasoning.reasoning_text if c.reasoning else ""

        tool_calls = []
        for key in index_order:
            arguments: str = arg_by_index.get(key, "")
            tool_calls.append(
                ToolCall(id=id_by_index[key], tool_name=name_by_index[key], arguments=json.loads(arguments))
            )

        # We can't use _convert_streaming_chunks_to_chat_message because
        # we need to map tool_call name and args by order.
        reply = ChatMessage.from_assistant(
            text=text or None,
            tool_calls=tool_calls or None,
            reasoning=reasoning or None,
            meta=_convert_ollama_meta_to_openai_format(chunks[-1].meta) if chunks else {},
        )

        return {"replies": [reply]}

    async def _handle_streaming_response_async(
        self,
        response_iter: AsyncIterator[ChatResponse],
        callback: StreamingCallbackT | None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Merge an Ollama async streaming response into a single ChatMessage, preserving tool calls.

        Works even when arguments arrive piecemeal as str fragments or as full JSON dicts.
        """
        component_info = ComponentInfo.from_component(self)
        chunks: list[StreamingChunk] = []

        # Accumulators keyed by tool_call.index (always unique per call, even for repeated tool names)
        arg_by_index: dict[str, str] = {}
        name_by_index: dict[str, str] = {}
        id_by_index: dict[str, str | None] = {}
        index_order: list[str] = []
        tool_call_index: int = 0

        # track reasoning and content blocks to correctly set start=True on the first chunk of each block
        reasoning_started = False
        content_started = False

        # Stream
        index = 0
        async for raw in response_iter:
            chunk = _build_chunk(
                chunk_response=raw, component_info=component_info, index=index, tool_call_index=tool_call_index + 1
            )
            tool_call_index += len(raw.message.tool_calls or [])

            if chunk.reasoning:
                start = not reasoning_started or bool(chunk.tool_calls)
                reasoning_started = True
            else:
                start = (not content_started) or bool(chunk.tool_calls)
                content_started = True

            chunk = replace(chunk, start=start)
            chunks.append(chunk)

            if chunk.tool_calls:
                for tool_call in chunk.tool_calls:
                    key = str(tool_call.index)
                    args = tool_call.arguments or ""

                    if key not in index_order:
                        index_order.append(key)
                        name_by_index[key] = tool_call.tool_name or ""
                        id_by_index[key] = tool_call.id
                    arg_by_index[key] = args

            if callback is not None:
                # Sync callbacks are allowed in async contexts, so only await async ones.
                callback_result = callback(chunk)
                if inspect.isawaitable(callback_result):
                    await callback_result

            index += 1

        # Compose final reply
        text = ""
        reasoning = ""
        for c in chunks:
            text += c.content
            reasoning += c.reasoning.reasoning_text if c.reasoning else ""

        tool_calls = []
        for key in index_order:
            arguments: str = arg_by_index.get(key, "")
            tool_calls.append(
                ToolCall(id=id_by_index[key], tool_name=name_by_index[key], arguments=json.loads(arguments))
            )

        # We can't use _convert_streaming_chunks_to_chat_message because
        # we need to map tool_call name and args by order.
        reply = ChatMessage.from_assistant(
            text=text or None,
            tool_calls=tool_calls or None,
            reasoning=reasoning or None,
            meta=_convert_ollama_meta_to_openai_format(chunks[-1].meta) if chunks else {},
        )

        return {"replies": [reply]}

    @retry(
        reraise=True,
        stop=_stop_after_instance_max_retries,
        retry=retry_if_exception(_is_retryable_exception),
        wait=wait_exponential(),
    )
    def _chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        is_stream: bool,
        generation_kwargs: dict[str, Any],
    ) -> ChatResponse | Iterator[ChatResponse]:
        assert self._client is not None  # noqa: S101
        response = self._client.chat(
            model=self.model,
            messages=messages,
            tools=tools,
            stream=is_stream,  # type: ignore[call-overload]  # Ollama expects Literal[True] or Literal[False], not bool
            keep_alive=self.keep_alive,
            options=generation_kwargs,
            format=self.response_format,
            think=self.think,
        )
        # Failures after the first chunk are not retried: its chunks may already have reached the callback.
        return _start_stream(response) if isinstance(response, Iterator) else response

    @retry(
        reraise=True,
        stop=_stop_after_instance_max_retries,
        retry=retry_if_exception(_is_retryable_exception),
        wait=wait_exponential(),
    )
    async def _chat_async(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        is_stream: bool,
        generation_kwargs: dict[str, Any],
    ) -> ChatResponse | AsyncIterator[ChatResponse]:
        assert self._async_client is not None  # noqa: S101
        response = await self._async_client.chat(
            model=self.model,
            messages=messages,
            tools=tools,
            stream=is_stream,  # type: ignore[call-overload]  # Ollama expects Literal[True] or Literal[False], not bool
            keep_alive=self.keep_alive,
            options=generation_kwargs,
            format=self.response_format,
            think=self.think,
        )
        # Failures after the first chunk are not retried: its chunks may already have reached the callback.
        return await _start_stream_async(response) if isinstance(response, AsyncIterator) else response

    @component.output_types(replies=list[ChatMessage])
    def run(
        self,
        messages: list[ChatMessage] | str,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        *,
        streaming_callback: StreamingCallbackT | None = None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Runs an Ollama Model on a given chat history.

        :param messages:
            A list of ChatMessage instances representing the input messages. If a string is provided, it is converted
            to a list containing a ChatMessage with user role.
        :param generation_kwargs:
            Per-call overrides for Ollama inference options.
            These are merged on top of the instance-level `generation_kwargs`.
            Optional arguments to pass to the Ollama generation endpoint, such as temperature, top_p, etc. See the
            [Ollama docs](https://github.com/jmorganca/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values).
        :param tools:
            A list of Tool and/or Toolset objects, or a single Toolset for which the model can prepare calls.
            If set, it will override the `tools` parameter set during component initialization.
        :param streaming_callback:
            A callable to receive `StreamingChunk` objects as they
            arrive.  Supplying a callback (here or in the constructor) switches
            the component into streaming mode.
        :returns: A dictionary with the following keys:
            - `replies`: A list of ChatMessages containing the model's response
        """
        self.warm_up()
        assert self._client is not None  # noqa: S101

        messages = _normalize_messages(messages)

        # Validate and select the streaming callback
        callback = select_streaming_callback(
            init_callback=self.streaming_callback, runtime_callback=streaming_callback, requires_async=False
        )
        generation_kwargs = {**self.generation_kwargs, **(generation_kwargs or {})}
        tools_to_use = tools if tools is not None else self.tools
        flattened_tools = flatten_tools_or_toolsets(tools_to_use)
        _check_duplicate_tool_names(flattened_tools)

        ollama_tools = (
            [{"type": "function", "function": {**tool.tool_spec}} for tool in flattened_tools]
            if flattened_tools
            else None
        )

        is_stream = callback is not None

        ollama_messages = _convert_chatmessages_to_ollama_format(messages=messages)

        response = self._chat(
            messages=ollama_messages, tools=ollama_tools, is_stream=is_stream, generation_kwargs=generation_kwargs
        )

        if isinstance(response, Iterator):
            return self._handle_streaming_response(response_iter=response, callback=callback)

        # non-stream path
        return {"replies": [_convert_ollama_response_to_chatmessage(ollama_response=response)]}

    @component.output_types(replies=list[ChatMessage])
    async def run_async(
        self,
        messages: list[ChatMessage] | str,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        *,
        streaming_callback: StreamingCallbackT | None = None,
    ) -> dict[str, list[ChatMessage]]:
        """
        Async version of run. Runs an Ollama Model on a given chat history.

        :param messages:
            A list of ChatMessage instances representing the input messages. If a string is provided, it is converted
            to a list containing a ChatMessage with user role.
        :param generation_kwargs:
            Per-call overrides for Ollama inference options.
            These are merged on top of the instance-level `generation_kwargs`.
        :param tools:
            A list of Tool and/or Toolset objects, or a single Toolset for which the model can prepare calls.
            If set, it will override the `tools` parameter set during component initialization.
        :param streaming_callback:
            A callable to receive `StreamingChunk` objects as they arrive.
            Supplying a callback switches the component into streaming mode.
        :returns: A dictionary with the following keys:
            - `replies`: A list of ChatMessages containing the model's response
        """
        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101

        messages = _normalize_messages(messages)

        # Validate and select the streaming callback
        callback = select_streaming_callback(self.streaming_callback, streaming_callback, requires_async=True)

        generation_kwargs = {**self.generation_kwargs, **(generation_kwargs or {})}
        tools_to_use = tools if tools is not None else self.tools
        flattened_tools = flatten_tools_or_toolsets(tools_to_use)
        _check_duplicate_tool_names(flattened_tools)

        ollama_tools = (
            [{"type": "function", "function": {**tool.tool_spec}} for tool in flattened_tools]
            if flattened_tools
            else None
        )

        is_stream = callback is not None

        ollama_messages = _convert_chatmessages_to_ollama_format(messages=messages)

        response = await self._chat_async(
            messages=ollama_messages, tools=ollama_tools, is_stream=is_stream, generation_kwargs=generation_kwargs
        )

        if isinstance(response, AsyncIterator):
            # response is an async iterator for streaming
            return await self._handle_streaming_response_async(response_iter=response, callback=callback)

        # non-stream path
        return {"replies": [_convert_ollama_response_to_chatmessage(ollama_response=response)]}
