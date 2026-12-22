import base64
import json
from copy import deepcopy
from typing import Any, Literal, TypeAlias, cast, get_args

from haystack import logging
from haystack.dataclasses.chat_message import (
    ChatMessage,
    ChatRole,
    FileContent,
    ReasoningContent,
    TextContent,
    ToolCall,
    ToolCallResult,
)
from haystack.dataclasses.image_content import ImageContent
from haystack.dataclasses.streaming_chunk import (
    ComponentInfo,
    FinishReason,
    StreamingChunk,
    ToolCallDelta,
)

from anthropic.resources.messages.messages import RawMessageStreamEvent
from anthropic.types import (
    Base64PDFSourceParam,
    DocumentBlockParam,
    ImageBlockParam,
    MessageParam,
    PlainTextSourceParam,
    RedactedThinkingBlockParam,
    TextBlockParam,
    ThinkingBlockParam,
    ToolResultBlockParam,
    ToolUseBlockParam,
)

logger = logging.getLogger(__name__)

# See https://docs.anthropic.com/en/api/messages for supported formats
ImageFormat = Literal["image/jpeg", "image/png", "image/gif", "image/webp"]
IMAGE_SUPPORTED_FORMATS: list[ImageFormat] = list(get_args(ImageFormat))

# Mapping from Anthropic stop reasons to Haystack FinishReason values
FINISH_REASON_MAPPING: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
    "pause_turn": "stop",
    "tool_use": "tool_calls",
}


_NON_CACHEABLE_BLOCK_TYPES = ("thinking", "redacted_thinking")


def _has_server_tool_blocks(content_blocks: list[dict[str, Any]]) -> bool:
    """Whether Anthropic ran a server-side tool while producing these content blocks."""
    return any(
        str(block.get("type", "")) == "server_tool_use" or str(block.get("type", "")).endswith("_tool_result")
        for block in content_blocks
    )


def _extract_citations(content_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect the citations Anthropic attached to text blocks."""
    return [
        dict(citation)
        for block in content_blocks
        if block.get("type") == "text"
        for citation in (block.get("citations") or [])
    ]


def _accumulate_raw_content_blocks(chunks: list[StreamingChunk]) -> list[dict[str, Any]]:
    """Rebuild Anthropic's content blocks from the raw stream events stored in each chunk's `meta`."""
    blocks: dict[int, dict[str, Any]] = {}
    partial_json: dict[int, str] = {}

    for chunk in chunks:
        meta = chunk.meta or {}
        index = meta.get("index")
        if index is None:
            continue

        if meta.get("type") == "content_block_start":
            blocks[index] = deepcopy(meta.get("content_block") or {})
            partial_json[index] = ""

        elif meta.get("type") == "content_block_delta" and index in blocks:
            block = blocks[index]
            delta = meta.get("delta") or {}
            delta_type = delta.get("type")
            if delta_type == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
            elif delta_type == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
            elif delta_type == "signature_delta":
                block["signature"] = delta.get("signature", "")
            elif delta_type == "citations_delta":
                block["citations"] = (block.get("citations") or []) + [delta.get("citation")]
            elif delta_type == "input_json_delta":
                partial_json[index] += delta.get("partial_json", "")

    for index, buffer in partial_json.items():
        if not buffer:
            continue
        try:
            blocks[index]["input"] = json.loads(buffer)
        except json.JSONDecodeError:
            # a truncated stream must not fail the whole response
            pass

    return [blocks[index] for index in sorted(blocks)]


def _drop_truncated_streaming_tool_call(chunks: list[StreamingChunk], tool_calls: list[ToolCall]) -> list[ToolCall]:
    """
    Drop the streamed tool call that a `max_tokens` stop cut off, mirroring the non-streaming path.

    Truncated arguments usually fail to parse and are skipped already, but a cut before any argument text
    leaves empty arguments, which would otherwise become a tool call with `{}`.
    """
    metas = [chunk.meta or {} for chunk in chunks]
    stop_reasons = [
        (meta.get("delta") or {}).get("stop_reason") for meta in metas if meta.get("type") == "message_delta"
    ]
    block_starts = [meta.get("content_block") or {} for meta in metas if meta.get("type") == "content_block_start"]
    if not stop_reasons or stop_reasons[-1] != "max_tokens" or not block_starts:
        return tool_calls
    last_block = block_starts[-1]
    if last_block.get("type") != "tool_use":
        return tool_calls

    kept = [tool_call for tool_call in tool_calls if tool_call.id != last_block.get("id")]
    if len(kept) != len(tool_calls):
        logger.warning(
            "The model hit the `max_tokens` limit while writing the arguments of tool call `{tool_name}`, so they "
            "are incomplete and the tool call will be skipped. Raise `max_tokens` in `generation_kwargs` to give "
            "the model room to finish. Tool call ID: {tool_call_id}",
            tool_name=last_block.get("name"),
            tool_call_id=last_block.get("id"),
        )
    return kept


AnthropicContentBlocks: TypeAlias = list[
    ImageBlockParam
    | DocumentBlockParam
    | ThinkingBlockParam
    | RedactedThinkingBlockParam
    | ToolUseBlockParam
    | ToolResultBlockParam
    | TextBlockParam
]


def _convert_image_content_to_anthropic_format(image_content: ImageContent) -> ImageBlockParam:
    """
    Convert an ImageContent to the format expected by Anthropic Chat API.
    """
    if image_content.mime_type not in IMAGE_SUPPORTED_FORMATS:
        supported_formats = ", ".join(IMAGE_SUPPORTED_FORMATS)
        msg = (
            f"Unsupported image format: {image_content.mime_type}. "
            f"Anthropic supports the following formats: {supported_formats}"
        )
        raise ValueError(msg)

    return ImageBlockParam(
        type="image",
        source={
            "type": "base64",
            "media_type": cast(ImageFormat, image_content.mime_type),
            "data": image_content.base64_image,
        },
    )


def _convert_file_content_to_anthropic_format(file_content: FileContent) -> DocumentBlockParam:
    """
    Convert a FileContent to the format expected by Anthropic Chat API.
    """
    mime_type = file_content.mime_type or ""
    source: Base64PDFSourceParam | PlainTextSourceParam

    # PDFs are sent as base64
    if mime_type == "application/pdf":
        source = Base64PDFSourceParam(
            type="base64",
            media_type="application/pdf",
            data=file_content.base64_data,
        )
    # Text files (plain text, Markdown, CSV, ...) are decoded and sent as a plain text document
    elif mime_type.startswith("text/"):
        try:
            text = base64.b64decode(file_content.base64_data).decode("utf-8")
        except UnicodeDecodeError as e:
            msg = f"Could not decode file with MIME type {mime_type} as UTF-8 text."
            raise ValueError(msg) from e
        source = PlainTextSourceParam(type="text", media_type="text/plain", data=text)
    else:
        msg = (
            f"Unsupported file format: {file_content.mime_type}. "
            "Anthropic supports only PDF and text files (MIME types starting with 'text/')."
        )
        raise ValueError(msg)

    return DocumentBlockParam(
        type="document",
        source=source,
        context=file_content.extra.get("context", None),
        title=file_content.extra.get("title", None),
    )


def _update_anthropic_message_with_tool_call_results(
    tool_call_results: list[ToolCallResult],
    content: AnthropicContentBlocks,
) -> None:
    """
    Update an Anthropic message content list with tool call results.

    :param tool_call_results: The list of ToolCallResults to update the message with.
    :param content: The Anthropic message content list to update.
    """
    for tool_call_result in tool_call_results:
        if tool_call_result.origin.id is None:
            msg = "`ToolCall` must have a non-null `id` attribute to be used with Anthropic."
            raise ValueError(msg)

        tool_result_block_content: list[TextBlockParam | ImageBlockParam | DocumentBlockParam] = []
        if isinstance(tool_call_result.result, str):
            tool_result_block_content.append(TextBlockParam(type="text", text=tool_call_result.result))
        elif isinstance(tool_call_result.result, list):
            for item in tool_call_result.result:
                if isinstance(item, TextContent):
                    tool_result_block_content.append(TextBlockParam(type="text", text=item.text))
                elif isinstance(item, ImageContent):
                    tool_result_block_content.append(_convert_image_content_to_anthropic_format(image_content=item))
                elif isinstance(item, FileContent):
                    tool_result_block_content.append(_convert_file_content_to_anthropic_format(file_content=item))
                else:
                    msg = "Unsupported content type in tool call result"
                    raise ValueError(msg)
        tool_result_block = ToolResultBlockParam(
            type="tool_result",
            tool_use_id=tool_call_result.origin.id,
            content=tool_result_block_content,
            is_error=tool_call_result.error,
        )
        content.append(tool_result_block)


def _convert_tool_calls_to_anthropic_format(tool_calls: list[ToolCall]) -> list[ToolUseBlockParam]:
    """
    Convert a list of tool calls to the format expected by Anthropic Chat API.

    :param tool_calls: The list of ToolCalls to convert.
    :return: A list of ToolUseBlockParam objects in the format expected by Anthropic API.
    """
    anthropic_tool_calls = []
    for tc in tool_calls:
        if tc.id is None:
            msg = "`ToolCall` must have a non-null `id` attribute to be used with Anthropic."
            raise ValueError(msg)

        tool_use_block = ToolUseBlockParam(
            type="tool_use",
            id=tc.id,
            name=tc.tool_name,
            input=tc.arguments,
        )
        anthropic_tool_calls.append(tool_use_block)
    return anthropic_tool_calls


def _convert_messages_to_anthropic_format(
    messages: list[ChatMessage],
) -> tuple[list[TextBlockParam], list[MessageParam]]:
    """
    Convert a list of messages to the format expected by Anthropic Chat API.

    :param messages: The list of ChatMessages to convert.
    :return: A tuple of two lists:
        - A list of system message TextBlockParam objects in the format expected by Anthropic API.
        - A list of non-system MessageParam objects in the format expected by Anthropic API.
    """

    anthropic_system_messages: list[TextBlockParam] = []
    anthropic_non_system_messages: list[MessageParam] = []

    i = 0
    while i < len(messages):
        message = messages[i]
        cache_control = message.meta.get("cache_control")
        # system messages have special format requirements for Anthropic API
        # they can have only type and text fields, and they need to be passed separately
        # to the Anthropic API endpoint
        if message.is_from(ChatRole.SYSTEM) and message.text:
            sys_message = TextBlockParam(type="text", text=message.text)
            if cache_control:
                sys_message["cache_control"] = cache_control
            anthropic_system_messages.append(sys_message)
            i += 1
            continue

        content: AnthropicContentBlocks = []

        # server-tool blocks carry encrypted_content/encrypted_index that Anthropic requires back unchanged
        raw_content = message.meta.get("raw_content_for_server_tools") if message.is_from(ChatRole.ASSISTANT) else None
        if raw_content:
            content = deepcopy(raw_content)
            if cache_control:
                # only the last cacheable block: a request allows at most 4 breakpoints
                for blk in reversed(content):
                    if blk.get("type") not in _NON_CACHEABLE_BLOCK_TYPES:
                        # ignore: blk is an untyped block dict, not a TypedDict declaring cache_control
                        blk["cache_control"] = cache_control  # type: ignore[typeddict-unknown-key]
                        break
            anthropic_non_system_messages.append({"role": "assistant", "content": content})
            i += 1
            continue

        # Handle multimodal content (text and images) preserving order
        for part in message._content:
            if isinstance(part, TextContent) and part.text:
                text_block = TextBlockParam(type="text", text=part.text)
                if cache_control:
                    text_block["cache_control"] = cache_control
                content.append(text_block)
            elif isinstance(part, ReasoningContent):
                if part.extra:
                    reasoning_contents = part.extra.get("reasoning_contents", [])
                    for item in reasoning_contents:
                        if item.get("reasoning_content").get("redacted_thinking"):
                            redacted_thinking_block = RedactedThinkingBlockParam(
                                type="redacted_thinking",
                                data=str(item.get("reasoning_content").get("redacted_thinking")),
                            )
                            content.append(redacted_thinking_block)
                        elif item.get("reasoning_content").get("reasoning_text"):
                            reasoning_block = ThinkingBlockParam(
                                type="thinking",
                                thinking=item.get("reasoning_content").get("reasoning_text").get("text"),
                                signature=item.get("reasoning_content").get("reasoning_text").get("signature"),
                            )
                            content.append(reasoning_block)

            elif isinstance(part, ImageContent):
                if not message.is_from(ChatRole.USER) and not message.is_from(ChatRole.TOOL):
                    msg = "Image content is only supported for user and tool messages"
                    raise ValueError(msg)

                image_block = _convert_image_content_to_anthropic_format(part)
                if cache_control:
                    image_block["cache_control"] = cache_control
                content.append(image_block)
            elif isinstance(part, FileContent):
                if not message.is_from(ChatRole.USER):
                    msg = "File content is only supported for user messages"
                    raise ValueError(msg)
                document_block = _convert_file_content_to_anthropic_format(part)
                if cache_control:
                    document_block["cache_control"] = cache_control
                content.append(document_block)

        if message.tool_calls:
            tool_use_blocks = _convert_tool_calls_to_anthropic_format(message.tool_calls)
            if cache_control:
                for tool_use_block in tool_use_blocks:
                    tool_use_block["cache_control"] = cache_control
            content.extend(tool_use_blocks)

        if message.tool_call_results:
            results = message.tool_call_results.copy()
            # Handle consecutive tool call results
            while (i + 1) < len(messages) and messages[i + 1].tool_call_results:
                i += 1
                results.extend(messages[i].tool_call_results)

            _update_anthropic_message_with_tool_call_results(results, content)
            if cache_control:
                for blk in content:
                    if blk.get("type") == "tool_result":
                        # thinking block does not support cache_control
                        # we have a check to ensure that block is not a thinking block
                        # but mypy doesnt know that
                        blk["cache_control"] = cache_control  # type: ignore [typeddict-unknown-key]

        if not content and not message.is_from(ChatRole.ASSISTANT):
            msg = (
                f"A `ChatMessage` from `{message._role.value}` must contain at least one `TextContent`, "
                "`ImageContent`, `ToolCall`, or `ToolCallResult`. Only assistant messages can be empty."
            )
            raise ValueError(msg)

        # Anthropic only supports assistant and user roles in messages. User role is also used for tool messages.
        # System messages are passed separately.
        anthropic_message: MessageParam
        if message._role == ChatRole.ASSISTANT:
            anthropic_message = {"role": "assistant", "content": content}
        else:
            anthropic_message = {"role": "user", "content": content}

        anthropic_non_system_messages.append(anthropic_message)
        i += 1

    return anthropic_system_messages, anthropic_non_system_messages


def _get_openai_compatible_usage(response_dict: dict) -> dict:
    """
    Converts Anthropic usage metadata to OpenAI compatible format.

    OpenAI's `prompt_tokens` INCLUDES tokens served from the prompt cache, with the cached
    portion reported separately in `prompt_tokens_details.cached_tokens`. Anthropic's
    `input_tokens` is the opposite: it is net of the cache, and the cached tokens live in
    `cache_read_input_tokens` and `cache_creation_input_tokens`. All three are billed, so
    they are summed here to give `prompt_tokens` the meaning OpenAI gives it.

    The Anthropic-native keys are left in place so nothing that already reads them breaks.
    """
    usage = response_dict.get("usage", {})
    if usage:
        if "input_tokens" in usage:
            input_tokens = usage.pop("input_tokens") or 0
            # Fold the cached tokens in so `prompt_tokens` means what OpenAI means by it.
            cached = sum(usage.get(key) or 0 for key in ("cache_read_input_tokens", "cache_creation_input_tokens"))
            usage["prompt_tokens"] = input_tokens + cached
        if "output_tokens" in usage:
            usage["completion_tokens"] = usage.pop("output_tokens")

    return usage


def _merge_streaming_usage(start_usage: dict[str, Any], delta_usage: dict[str, Any] | None) -> dict[str, Any]:
    """
    Combines the usage of a streamed response into the format a non-streamed response reports.

    The `message_start` event carries the full `Usage`, including the `cache_creation` split by TTL and the
    `service_tier`. The `message_delta` event carries the final cumulative counts, but only a subset of the fields.

    :param start_usage: The usage of the `message_start` event.
    :param delta_usage: The usage of the last `message_delta` event, or `None` if the stream had none.
    :returns: The `message_start` usage with every non-null `message_delta` count written over it, converted with
        `_get_openai_compatible_usage`.
    """
    usage = {**start_usage, **{key: value for key, value in (delta_usage or {}).items() if value is not None}}
    return _get_openai_compatible_usage({"usage": usage})


def _convert_chat_completion_to_chat_message(
    anthropic_response: Any, ignore_tools_thinking_messages: bool
) -> ChatMessage:
    """
    Converts the response from the Anthropic API to a ChatMessage.
    """
    tool_calls = []
    reasoning_contents = []

    # A `max_tokens` stop reason cuts the response off mid-block. If that block was a tool call, its arguments are
    # incomplete: Anthropic still returns a `tool_use` block, but only the keys it managed to finish. Running the
    # tool with those arguments would act on the wrong input, so the call is dropped here. Instead, the reply carries
    # the `length` finish reason which mirrors the streaming path, where the truncated JSON fails to parse and the tool
    # call is dropped.
    blocks = anthropic_response.content
    truncated_tool_call = (
        anthropic_response.stop_reason == "max_tokens" and bool(blocks) and blocks[-1].type == "tool_use"
    )
    if truncated_tool_call:
        truncated_block = blocks[-1]
        logger.warning(
            "The model hit the `max_tokens` limit while writing the arguments of tool call `{tool_name}`, so they "
            "are incomplete and the tool call will be skipped. Raise `max_tokens` in `generation_kwargs` to give "
            "the model room to finish. Tool call ID: {tool_call_id}, partial arguments: {arguments}",
            tool_name=truncated_block.name,
            tool_call_id=truncated_block.id,
            arguments=truncated_block.input,
        )
        blocks = blocks[:-1]

    for block in blocks:
        reasoning_content: dict[str, Any] = {}
        if block.type == "tool_use":
            tool_calls.append(ToolCall(tool_name=block.name, arguments=block.input, id=block.id))
        elif block.type == "thinking":
            reasoning_content["reasoning_text"] = {}
            reasoning_content["reasoning_text"]["text"] = block.thinking
            reasoning_content["reasoning_text"]["signature"] = block.signature
            reasoning_contents.append({"reasoning_content": reasoning_content})
        elif block.type == "redacted_thinking":
            reasoning_content["redacted_thinking"] = block.data
            reasoning_contents.append({"reasoning_content": reasoning_content})

    reasoning_text = ""
    for content in reasoning_contents:
        if "reasoning_text" in content["reasoning_content"]:
            reasoning_text += content["reasoning_content"]["reasoning_text"]["text"]
        elif "redacted_thinking" in content["reasoning_content"]:
            reasoning_text += "[REDACTED]"

    reasoning = ReasoningContent(reasoning_text=reasoning_text, extra={"reasoning_contents": reasoning_contents})

    # Extract and join text blocks, respecting ignore_tools_thinking_messages
    text = ""

    if not (ignore_tools_thinking_messages and tool_calls):
        text = " ".join(block.text for block in blocks if block.type == "text")

    # Dump the chat completion to a dict
    response_dict = anthropic_response.model_dump()
    meta: dict[str, Any] = {
        "model": response_dict.get("model", None),
        "index": 0,
        "finish_reason": FINISH_REASON_MAPPING.get(response_dict.get("stop_reason")),
        "usage": _get_openai_compatible_usage(response_dict),
    }

    # keep raw content so server-tool blocks can be replayed on later turns
    raw_content_blocks = response_dict.get("content") or []
    if _has_server_tool_blocks(raw_content_blocks):
        meta["raw_content_for_server_tools"] = raw_content_blocks
    if citations := _extract_citations(raw_content_blocks):
        meta["citations"] = citations

    return ChatMessage.from_assistant(text=text, tool_calls=tool_calls, reasoning=reasoning, meta=meta)


def _convert_anthropic_chunk_to_streaming_chunk(
    chunk: RawMessageStreamEvent,
    component_info: ComponentInfo,
    tool_call_index: int,
    in_server_tool_block: bool = False,
) -> StreamingChunk:
    """
    Converts an Anthropic StreamEvent to a StreamingChunk.

    :param chunk: The Anthropic StreamEvent to convert.
    :param component_info: The component info.
    :param tool_call_index: The index of the tool call among the tool calls in the message.
    :param in_server_tool_block: Whether the chunk belongs to a server-side tool block.
    :returns: The StreamingChunk.
    """
    content = ""
    tool_calls = []
    reasoning = None
    start = False
    finish_reason = None
    index = getattr(chunk, "index", None)

    # starting streaming message
    if chunk.type == "message_start":
        start = True

    # start of a content block
    if chunk.type == "content_block_start":
        start = True
        if chunk.content_block.type == "tool_use":
            tool_calls.append(
                ToolCallDelta(
                    index=tool_call_index,
                    id=chunk.content_block.id,
                    tool_name=chunk.content_block.name,
                )
            )
        elif chunk.content_block.type == "thinking":
            reasoning = ReasoningContent(reasoning_text="")
        elif chunk.content_block.type == "redacted_thinking":
            reasoning = ReasoningContent(
                reasoning_text="", extra={"redacted_thinking": getattr(chunk.content_block, "data", "")}
            )

    # delta of a content block
    elif chunk.type == "content_block_delta":
        if chunk.delta.type == "text_delta":
            content = chunk.delta.text
        # server tools are executed by Anthropic, so their arguments must not be surfaced as tool calls to invoke
        elif chunk.delta.type == "input_json_delta" and not in_server_tool_block:
            tool_calls.append(ToolCallDelta(index=tool_call_index, arguments=chunk.delta.partial_json))
        elif chunk.delta.type == "thinking_delta":
            reasoning = ReasoningContent(reasoning_text=chunk.delta.thinking)
        elif chunk.delta.type == "signature_delta":
            reasoning = ReasoningContent(reasoning_text="", extra={"signature": chunk.delta.signature})

    # end of streaming message
    elif chunk.type == "message_delta":
        finish_reason = FINISH_REASON_MAPPING.get(getattr(chunk.delta, "stop_reason" or ""))

    meta = chunk.model_dump()

    return StreamingChunk(
        content=content,
        index=index,
        component_info=component_info,
        start=start,
        finish_reason=finish_reason,
        tool_calls=tool_calls if tool_calls else None,
        reasoning=reasoning,
        meta=meta,
    )


def _process_reasoning_contents(chunks: list[StreamingChunk]) -> ReasoningContent | None:
    """
    Process reasoning contents from a list of StreamingChunk objects into the Anthropic expected format.

    Reads reasoning data from the dedicated StreamingChunk.reasoning field.

    :param chunks: List of StreamingChunk objects potentially containing reasoning contents.
    :returns: A ReasoningContent object combining all reasoning chunks, or None if no reasoning was found.
    """
    formatted_reasoning_contents: list[dict[str, Any]] = []
    current_index = None
    content_block_text = ""
    content_block_signature = None
    content_block_redacted_thinking = None

    for chunk in chunks:
        if chunk.reasoning is None:
            continue

        # Only thinking text or redacted thinking trigger grouping. Signatures are metadata only
        has_thinking_text = bool(chunk.reasoning.reasoning_text)
        has_redacted_thinking = chunk.reasoning.extra.get("redacted_thinking") is not None

        if not (has_thinking_text or has_redacted_thinking):
            # This is a signature-only chunk. Accumulate it but don't start a new group.
            if chunk.reasoning.extra.get("signature") is not None:
                content_block_signature = chunk.reasoning.extra["signature"]
            continue

        # Start new group when index changes
        if current_index is not None and chunk.index != current_index:
            _finalize_reasoning_group(
                formatted_reasoning_contents,
                content_block_text,
                content_block_signature,
                content_block_redacted_thinking,
            )
            content_block_text = ""
            content_block_signature = None
            content_block_redacted_thinking = None

        current_index = chunk.index

        # Accumulate reasoning content
        if chunk.reasoning.reasoning_text:
            content_block_text += chunk.reasoning.reasoning_text
        if chunk.reasoning.extra.get("signature") is not None:
            content_block_signature = chunk.reasoning.extra["signature"]
        if chunk.reasoning.extra.get("redacted_thinking") is not None:
            content_block_redacted_thinking = chunk.reasoning.extra["redacted_thinking"]

    # Finalize the last group
    if current_index is not None:
        _finalize_reasoning_group(
            formatted_reasoning_contents,
            content_block_text,
            content_block_signature,
            content_block_redacted_thinking,
        )

    # Combine all reasoning texts
    final_reasoning_text = ""
    for content in formatted_reasoning_contents:
        if "reasoning_text" in content["reasoning_content"]:
            # mypy somehow thinks that content["reasoning_content"]["reasoning_text"]["text"] can be of type None
            final_reasoning_text += content["reasoning_content"]["reasoning_text"]["text"]  # type: ignore[operator]
        elif "redacted_thinking" in content["reasoning_content"]:
            final_reasoning_text += "[REDACTED]"

    return (
        ReasoningContent(
            reasoning_text=final_reasoning_text, extra={"reasoning_contents": formatted_reasoning_contents}
        )
        if formatted_reasoning_contents
        else None
    )


def _finalize_reasoning_group(
    formatted_reasoning_contents: list[dict[str, Any]],
    content_block_text: str,
    content_block_signature: str | None,
    content_block_redacted_thinking: str | None,
) -> None:
    """
    Finalize a reasoning content group and append it to the formatted list.

    :param formatted_reasoning_contents: The list to append the finalized reasoning content to.
    :param content_block_text: The accumulated reasoning text for the current group.
    :param content_block_signature: The signature for the current reasoning group, if any.
    :param content_block_redacted_thinking: The redacted thinking data for the current group, if any.
    """
    if content_block_text:
        formatted_reasoning_contents.append(
            {
                "reasoning_content": {
                    "reasoning_text": {"text": content_block_text, "signature": content_block_signature},
                }
            }
        )
    if content_block_redacted_thinking:
        formatted_reasoning_contents.append(
            {"reasoning_content": {"redacted_thinking": content_block_redacted_thinking}}
        )
