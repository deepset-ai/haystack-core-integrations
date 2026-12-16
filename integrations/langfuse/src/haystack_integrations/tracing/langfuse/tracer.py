# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, cast

from haystack import default_from_dict, default_to_dict, logging
from haystack.dataclasses import ChatMessage, FileContent, ImageContent, TextContent
from haystack.tools import flatten_tools_or_toolsets
from haystack.tracing import Span, Tracer
from haystack.tracing import tracer as proxy_tracer
from haystack.tracing import utils as tracing_utils

import langfuse
from langfuse import LangfuseAgent, LangfuseGeneration, LangfuseTool, propagate_attributes
from langfuse import LangfuseSpan as LangfuseClientSpan
from langfuse.types import TraceContext

logger = logging.getLogger(__name__)

HAYSTACK_LANGFUSE_ENFORCE_FLUSH_ENV_VAR = "HAYSTACK_LANGFUSE_ENFORCE_FLUSH"

# These are the keys used by Haystack for traces and span.
# We keep them here to avoid making typos when using them.
_PIPELINE_INPUT_KEY = "haystack.pipeline.input_data"
_PIPELINE_OUTPUT_KEY = "haystack.pipeline.output_data"
_ASYNC_PIPELINE_RUN_KEY = "haystack.async_pipeline.run"
_PIPELINE_RUN_KEY = "haystack.pipeline.run"
_COMPONENT_NAME_KEY = "haystack.component.name"
_COMPONENT_TYPE_KEY = "haystack.component.type"
_COMPONENT_OUTPUT_KEY = "haystack.component.output"
_COMPONENT_INPUT_KEY = "haystack.component.input"
_AGENT_STEP_OPERATION = "haystack.agent.step"
_AGENT_STEP_LLM_OPERATION = "haystack.agent.step.llm"
_AGENT_STEP_TOOL_OPERATION = "haystack.agent.step.tool"
_AGENT_STEP_KEY = "haystack.agent.step"
_AGENT_STEP_LLM_INPUT_KEY = "haystack.agent.step.llm.input"
_AGENT_STEP_LLM_OUTPUT_KEY = "haystack.agent.step.llm.output"
_TOOL_NAME_KEY = "haystack.tool.name"

# Key in a ChatMessage's meta that links the generation to a prompt in Langfuse Prompt Management
LANGFUSE_PROMPT_META_KEY = "langfuse_prompt"

# Type alias for observation span types
ObservationSpanType = Literal["tool", "agent", "chain", "retriever", "embedding", "generation"]

# External session metadata for trace correlation (Haystack system)
# Stores trace_id, user_id, session_id, tags, version for root trace creation
tracing_context_var: ContextVar[dict[Any, Any]] = ContextVar("tracing_context")

# Internal span execution hierarchy for our tracer
# Manages parent-child relationships and prevents cross-request span interleaving
span_stack_var: ContextVar[list["LangfuseSpan"] | None] = ContextVar("span_stack", default=None)


class LangfuseSpan(Span):
    """
    Internal class representing a bridge between the Haystack span tracing API and Langfuse.
    """

    def __init__(self, context_manager: AbstractContextManager) -> None:
        """
        Initialize a LangfuseSpan instance.

        :param context_manager: The context manager from Langfuse created with
        `langfuse.get_client().start_as_current_observation`.
        """
        self._span = context_manager.__enter__()
        self._data: dict[str, Any] = {}
        self._context_manager = context_manager

    def set_tag(self, key: str, value: Any) -> None:
        """
        Set a generic tag for this span.

        :param key: The tag key.
        :param value: The tag value.
        """
        coerced_value = tracing_utils.coerce_tag_value(value)
        self._span.update(metadata={key: coerced_value})
        self._data[key] = value

    def set_content_tag(self, key: str, value: Any) -> None:
        """
        Set a content-specific tag for this span.

        :param key: The content tag key.
        :param value: The content tag value.
        """
        if not proxy_tracer.is_content_tracing_enabled:
            return
        # Only generation and agent observations carry chat messages, other spans like tool calls get a coerced value
        is_chat = isinstance(self._span, (LangfuseGeneration, LangfuseAgent))
        if key.endswith(".input"):
            self._span.update(
                input=_format_chat_input(value=value) if is_chat else tracing_utils.coerce_tag_value(value)
            )
        elif key.endswith(".output"):
            if is_chat:
                self._span.update(output=_format_chat_output(value=value))
            elif isinstance(self._span, LangfuseTool):
                self._span.update(output=_format_tool_output(value=value))
            else:
                self._span.update(output=tracing_utils.coerce_tag_value(value))

        self._data[key] = value

    def raw_span(self) -> LangfuseClientSpan:
        """
        Return the underlying span instance.

        :return: The Langfuse span instance.
        """
        return self._span

    def get_data(self) -> dict[str, Any]:
        """
        Return the data associated with the span.

        :return: The data associated with the span.
        """
        return self._data

    def get_correlation_data_for_logs(self) -> dict[str, Any]:
        """Return correlation data for log enrichment."""
        return {}


@dataclass(frozen=True)
class SpanContext:
    """
    Context for creating spans in Langfuse.

    Encapsulates the information needed to create and configure a span in Langfuse tracing.
    Used by SpanHandler to determine the span type (trace, generation, or default) and its configuration.

    :param name: The name of the span to create. For components, this is typically the component name.
    :param operation_name: The operation being traced (e.g. "haystack.pipeline.run"). Used to determine
        if a new trace should be created without warning.
    :param component_type: The type of component creating the span (e.g. "OpenAIChatGenerator").
        Can be used to determine the type of span to create.
    :param tags: Additional metadata to attach to the span. Contains component input/output data
        and other trace information.
    :param parent_span: The parent span if this is a child span. If None, a new trace will be created.
    :param trace_name: The name to use for the trace when creating a parent span. Defaults to "Haystack".
    :param public: Whether traces should be publicly accessible. Defaults to False.
    """

    name: str
    operation_name: str
    component_type: str | None
    tags: dict[str, Any]
    parent_span: Span | None
    trace_name: str = "Haystack"
    public: bool = False

    def __post_init__(self) -> None:
        """
        Validate the span context attributes.

        :raises ValueError: If name, operation_name or trace_name are empty
        :raises TypeError: If tags is not a dictionary
        """
        if not self.name:
            msg = "Span name cannot be empty"
            raise ValueError(msg)
        if not self.operation_name:
            msg = "Operation name cannot be empty"
            raise ValueError(msg)
        if not self.trace_name:
            msg = "Trace name cannot be empty"
            raise ValueError(msg)


class SpanHandler(ABC):
    """
    Abstract base class for customizing how Langfuse spans are created and processed.

    This class defines two key extension points:
    1. create_span: Controls what type of span to create (default or generation)
    2. handle: Processes the span after component execution (adding metadata, metrics, etc.)

    To implement a custom handler:
    - Extend this class or DefaultSpanHandler
    - Override create_span and handle methods. It is more common to override handle.
    - Pass your handler to LangfuseConnector init method
    """

    def __init__(self) -> None:
        self.tracer: langfuse.Langfuse | None = None

    def init_tracer(self, tracer: langfuse.Langfuse) -> None:
        """
        Initialize with Langfuse tracer. Called internally by LangfuseTracer.

        :param tracer: The Langfuse client instance to use for creating spans
        """
        self.tracer = tracer

    @abstractmethod
    def create_span(self, context: SpanContext) -> LangfuseSpan:
        """
        Create a span of appropriate type based on the context.

        This method determines what kind of span to create:
        - A new trace if there's no parent span
        - A generation span for LLM components
        - A default span for other components

        :param context: The context containing all information needed to create the span
        :returns: A new LangfuseSpan instance configured according to the context
        """
        pass

    @abstractmethod
    def handle(self, span: LangfuseSpan, component_type: str | None) -> None:
        """
        Process a span after component execution by attaching metadata and metrics.

        This method is called after the component or pipeline yields its span, allowing you to:
        - Extract and attach token usage statistics
        - Add model information
        - Record timing data (e.g., time-to-first-token)
        - Set log levels for quality monitoring
        - Add custom metrics and observations

        :param span: The span that was yielded by the component
        :param component_type: The type of component that created the span, used to determine
            what metadata to extract and how to process it
        """
        pass

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpanHandler":
        """Deserialize a SpanHandler from a dictionary."""
        return default_from_dict(cls, data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this SpanHandler to a dictionary."""
        return default_to_dict(self)


def _sanitize_usage_data(usage: dict[str, Any]) -> dict[str, Any]:
    """
    Sanitize usage data for Langfuse by converting provider-specific keys to Langfuse standard keys.

    Langfuse expects usage_details with standard keys: input_tokens, output_tokens, and total_tokens.
    This function converts provider-specific keys to Langfuse's expected format:
    - prompt_tokens -> input_tokens
    - completion_tokens -> output_tokens
    - total_tokens -> total_tokens (preserved as-is)

    :param usage: Raw usage dictionary from the provider.
    :returns: Dictionary with Langfuse standard keys (input_tokens, output_tokens, total_tokens).
    """
    if not isinstance(usage, dict):
        return {}

    # Start with Langfuse standard keys from usage if present
    sanitized: dict[str, Any] = {
        k: v for k, v in usage.items() if k in ("input_tokens", "output_tokens", "total_tokens")
    }
    # Convert provider format to Langfuse standard keys if not already present
    if "input_tokens" not in sanitized and "prompt_tokens" in usage:
        sanitized["input_tokens"] = usage["prompt_tokens"]
    if "output_tokens" not in sanitized and "completion_tokens" in usage:
        sanitized["output_tokens"] = usage["completion_tokens"]

    return sanitized


def _to_openai_content_parts(parts: Sequence[TextContent | ImageContent | FileContent]) -> list[dict[str, Any]]:
    """
    Convert content parts to the `text`, `image_url` and `file` parts of OpenAI user messages.

    :param parts: The content parts, e.g. the result of a tool.
    :returns: The content parts in OpenAI format.
    """
    content: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, TextContent):
            content.append({"type": "text", "text": part.text})
        elif isinstance(part, ImageContent):
            image_url = f"data:{part.mime_type or 'image/jpeg'};base64,{part.base64_image}"
            content.append({"type": "image_url", "image_url": {"url": image_url}})
        elif isinstance(part, FileContent):
            file_data = f"data:{part.mime_type or 'application/pdf'};base64,{part.base64_data}"
            content.append({"type": "file", "file": {"file_data": file_data, "filename": part.filename}})
    return content


def _to_openai_message(message: ChatMessage) -> dict[str, Any]:
    """
    Convert a ChatMessage to OpenAI Chat Completions format for Langfuse.

    Tool results made of content parts get `text`, `image_url` and `file` parts, as used in OpenAI user messages.

    :param message: The ChatMessage to convert.
    :returns: The message in OpenAI format.
    :raises ValueError: If the message has no OpenAI format, e.g. because it has no content.
    """
    result = message.tool_call_result
    if result is None or isinstance(result.result, str):
        return message.to_openai_dict_format(require_tool_call_ids=False)

    openai_message: dict[str, Any] = {"role": "tool", "content": _to_openai_content_parts(parts=result.result)}
    if result.origin.id is not None:
        openai_message["tool_call_id"] = result.origin.id
    return openai_message


def _format_tool_output(value: Any) -> Any:
    """
    Format the result of a tool call for Langfuse.

    :param value: The tool result.
    :returns: The content parts in OpenAI format if the result is a list of content parts, e.g. text and images.
        Any other result is returned as a coerced tag value.
    """
    if (
        isinstance(value, list)
        and value
        and all(isinstance(part, (TextContent, ImageContent, FileContent)) for part in value)
    ):
        return _to_openai_content_parts(parts=value)
    return tracing_utils.coerce_tag_value(value)


def _format_chat_input(value: Any) -> Any:
    """
    Format the input of a generation or agent span for Langfuse.

    :param value: The traced input, e.g. the inputs of a ChatGenerator.
    :returns: The messages in OpenAI format. If `generation_kwargs` or `tools` are set, a dictionary with the
        `messages` and the `generation_kwargs` and OpenAI tool definitions is returned instead.
        Messages that have no OpenAI format are returned as a coerced tag value.
        Inputs without `messages` are returned as a coerced tag value.
    """
    if "messages" not in value:
        return tracing_utils.coerce_tag_value(value)
    messages: Any
    try:
        messages = [_to_openai_message(message=m) for m in (value.get("messages") or [])]
    except ValueError:
        messages = tracing_utils.coerce_tag_value(value.get("messages"))

    formatted: dict[str, Any] = {"messages": messages}
    if isinstance(gen_kwargs := value.get("generation_kwargs"), dict):
        formatted["generation_kwargs"] = gen_kwargs
    # Langfuse shows the tools of `{"messages": ..., "tools": ...}` inputs next to the messages
    if tools := value.get("tools"):
        formatted["tools"] = [{"type": "function", "function": t.tool_spec} for t in flatten_tools_or_toolsets(tools)]
    return formatted if len(formatted) > 1 else messages


def _format_chat_output(value: Any) -> Any:
    """
    Format the output of a generation or agent span for Langfuse.

    :param value: The traced output, e.g. the outputs of a ChatGenerator.
    :returns: The replies in OpenAI format. String replies are returned as they are.
        Replies that have no OpenAI format are returned as a coerced tag value.
        Outputs without `replies` are returned as a coerced tag value.
    """
    if "replies" not in value:
        return tracing_utils.coerce_tag_value(value)
    replies = value.get("replies") or []
    # Generators that aren't ChatGenerators return string replies
    if not all(isinstance(r, ChatMessage) for r in replies):
        return replies
    try:
        return [_to_openai_message(message=m) for m in replies]
    except ValueError:
        return tracing_utils.coerce_tag_value(replies)


def _find_langfuse_prompt_reference(messages: Any) -> dict[str, Any] | None:
    """
    Find the Langfuse prompt reference in the meta of the input messages of a ChatGenerator.

    The first message whose meta has the `langfuse_prompt` key wins. The reference must have a `name` and can have a
    `version` or a `label`.

    :param messages: The input messages of the ChatGenerator.
    :returns: The prompt reference, or None if no message has one.
    """
    if not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, ChatMessage):
            continue
        reference = message.meta.get(LANGFUSE_PROMPT_META_KEY)
        if reference is None:
            continue
        if isinstance(reference, dict) and isinstance(reference.get("name"), str) and reference["name"]:
            return reference
        logger.warning(
            "Ignoring '{key}' in ChatMessage meta: expected a dict with a 'name' and an optional 'version' or "
            "'label', got {reference}",
            key=LANGFUSE_PROMPT_META_KEY,
            reference=reference,
        )
        return None
    return None


def _resolve_langfuse_prompt(langfuse_client: langfuse.Langfuse | None, reference: dict[str, Any]) -> Any | None:
    """
    Fetch the Langfuse prompt named in a prompt reference.

    The Langfuse client caches prompts, so this does not call the Langfuse API for every generation.

    :param langfuse_client: The Langfuse client used by the tracer.
    :param reference: The prompt reference with a `name` and an optional `version` or `label`.
    :returns: The Langfuse prompt client, or None if the prompt could not be fetched.
    """
    if langfuse_client is None:
        return None
    try:
        return langfuse_client.get_prompt(
            reference["name"], version=reference.get("version"), label=reference.get("label")
        )
    except Exception as error:
        logger.warning(
            "Failed to fetch Langfuse prompt '{prompt_name}', the generation is traced without a prompt link: {error}",
            prompt_name=reference["name"],
            error=error,
        )
        return None


def _update_generation_details(
    span: LangfuseSpan,
    chat_generator_inputs: dict[str, Any],
    chat_generator_output: dict[str, Any],
    langfuse_client: langfuse.Langfuse | None = None,
) -> None:
    """
    Add the model details of a ChatGenerator call to the span.

    The model, token usage and completion start time come from the first reply, the model parameters from the
    `generation_kwargs` passed to the ChatGenerator.

    If an input message has a `langfuse_prompt` reference in its meta, for example
    `{"langfuse_prompt": {"name": "my-prompt", "version": 3}}`, the generation is linked to that prompt in Langfuse.

    :param span: The generation span.
    :param chat_generator_inputs: The inputs of the ChatGenerator.
    :param chat_generator_output: The outputs of the ChatGenerator.
    :param langfuse_client: The Langfuse client used to fetch linked prompts.
    """
    update_kwargs: dict[str, Any] = {}
    if replies := chat_generator_output.get("replies"):
        meta = replies[0].meta
        completion_start_time = meta.get("completion_start_time")
        if completion_start_time:
            try:
                completion_start_time = datetime.fromisoformat(completion_start_time)
            except ValueError:
                logger.error(f"Failed to parse completion_start_time: {completion_start_time}")
                completion_start_time = None
        usage = meta.get("usage")
        update_kwargs["usage_details"] = _sanitize_usage_data(usage=usage) if usage else None
        update_kwargs["model"] = meta.get("model")
        update_kwargs["completion_start_time"] = completion_start_time
    if generation_kwargs := chat_generator_inputs.get("generation_kwargs"):
        # Langfuse model parameters only take primitive values, so nested values like `response_format` are coerced
        update_kwargs["model_parameters"] = {
            key: value
            if value is None or isinstance(value, tracing_utils.PRIMITIVE_TYPES)
            else tracing_utils.coerce_tag_value(value)
            for key, value in generation_kwargs.items()
        }
    if reference := _find_langfuse_prompt_reference(chat_generator_inputs.get("messages")):
        if prompt := _resolve_langfuse_prompt(langfuse_client, reference):
            update_kwargs["prompt"] = prompt
    if update_kwargs:
        span.raw_span().update(**update_kwargs)


class DefaultSpanHandler(SpanHandler):
    """DefaultSpanHandler provides the default Langfuse tracing behavior for Haystack."""

    def create_span(self, context: SpanContext) -> LangfuseSpan:
        """Create a Langfuse span based on the given context."""
        if self.tracer is None:
            message = (
                "Tracer is not initialized. "
                "Make sure the environment variable HAYSTACK_CONTENT_TRACING_ENABLED is set to true before "
                "importing Haystack."
            )
            raise RuntimeError(message)

        # Get external tracing context for root trace creation (correlation metadata)
        tracing_ctx = tracing_context_var.get({})
        if not context.parent_span:
            root_span_type: Literal["agent", "span"] = (
                "agent" if context.operation_name == "haystack.agent.run" else "span"
            )
            trace_context: TraceContext | None = cast(
                TraceContext, {"trace_id": tracing_ctx.get("trace_id")} if tracing_ctx.get("trace_id") else None
            )

            span_context_manager = self.tracer.start_as_current_observation(
                trace_context=trace_context,
                name=context.trace_name,
                version=tracing_ctx.get("version"),
                as_type=root_span_type,
            )
            span = LangfuseSpan(span_context_manager)

            if context.public:
                span.raw_span().set_trace_as_public()

            return span

        span_type = None
        name = context.name

        # Agent spans carry no component tags, so they're matched by operation name
        if context.operation_name == _AGENT_STEP_OPERATION:
            span_type = "chain"
            name = f"agent step {context.tags.get(_AGENT_STEP_KEY)}"
        elif context.operation_name == _AGENT_STEP_LLM_OPERATION:
            span_type = "generation"
            name = "llm"
        elif context.operation_name == _AGENT_STEP_TOOL_OPERATION:
            span_type = "tool"
            tool_name = context.tags.get(_TOOL_NAME_KEY)
            name = f"tool - {tool_name}" if tool_name else "tool"
        elif context.operation_name == "haystack.agent.run":
            span_type = "agent"
        elif context.component_type and context.component_type.endswith("Retriever"):
            span_type = "retriever"
        elif context.component_type and context.component_type.endswith("Embedder"):
            span_type = "embedding"
        elif context.component_type and context.component_type.endswith("Generator"):
            span_type = "generation"

        if span_type:
            return LangfuseSpan(
                self.tracer.start_as_current_observation(name=name, as_type=cast(ObservationSpanType, span_type))
            )
        else:
            return LangfuseSpan(self.tracer.start_as_current_observation(name=name))

    def handle(self, span: LangfuseSpan, component_type: str | None) -> None:
        """Process and enrich a span after component execution."""
        # If the span is at the pipeline level, we add input and output keys to the span
        at_pipeline_level = span.get_data().get(_PIPELINE_INPUT_KEY) is not None
        if at_pipeline_level:
            coerced_input = tracing_utils.coerce_tag_value(span.get_data().get(_PIPELINE_INPUT_KEY))
            coerced_output = tracing_utils.coerce_tag_value(span.get_data().get(_PIPELINE_OUTPUT_KEY))
            span.raw_span().update(input=coerced_input, output=coerced_output)
        if _AGENT_STEP_LLM_OUTPUT_KEY in span.get_data():
            _update_generation_details(
                span=span,
                chat_generator_inputs=span.get_data().get(_AGENT_STEP_LLM_INPUT_KEY, {}),
                chat_generator_output=span.get_data()[_AGENT_STEP_LLM_OUTPUT_KEY],
                langfuse_client=self.tracer,
            )
        elif component_type and component_type.endswith("ChatGenerator"):
            _update_generation_details(
                span=span,
                chat_generator_inputs=span.get_data().get(_COMPONENT_INPUT_KEY, {}),
                chat_generator_output=span.get_data().get(_COMPONENT_OUTPUT_KEY, {}),
                langfuse_client=self.tracer,
            )
        elif component_type and component_type.endswith("Generator"):
            meta = span.get_data().get(_COMPONENT_OUTPUT_KEY, {}).get("meta")
            if meta:
                usage = meta[0].get("usage")
                sanitized_usage = _sanitize_usage_data(usage) if usage else None
                span.raw_span().update(usage_details=sanitized_usage, model=meta[0].get("model"))
        elif component_type and component_type.endswith("Embedder"):
            # Extract usage data from embedder output
            output = span.get_data().get(_COMPONENT_OUTPUT_KEY, {})
            meta = output.get("meta")

            if meta and isinstance(meta, dict):
                # Build update parameters with available data
                update_params: dict[str, Any] = {}

                # Try both common formats: 'usage' (OpenAI) or 'billed_units' (Cohere)
                usage = meta.get("usage") or meta.get("billed_units")
                if usage:
                    sanitized_usage = _sanitize_usage_data(usage)
                    if sanitized_usage:
                        update_params["usage_details"] = sanitized_usage

                # Some embedders may provide model information
                model = meta.get("model")
                if model and isinstance(model, str):
                    update_params["model"] = model

                # Single update call if we have data to update
                if update_params:
                    span.raw_span().update(**update_params)


class LangfuseTracer(Tracer):
    """
    Internal class representing a bridge between the Haystack tracer and Langfuse.
    """

    def __init__(
        self,
        tracer: langfuse.Langfuse,
        name: str = "Haystack",
        public: bool = False,
        span_handler: SpanHandler | None = None,
    ) -> None:
        """
        Initialize a LangfuseTracer instance.

        :param tracer: The Langfuse tracer instance.
        :param name: The name of the pipeline or component. This name will be used to identify the tracing run on the
            Langfuse dashboard.
        :param public: Whether the tracing data should be public or private. If set to `True`, the tracing data will
            be publicly accessible to anyone with the tracing URL. If set to `False`, the tracing data will be private
            and only accessible to the Langfuse account owner.
        :param span_handler: Custom handler for processing spans. If None, uses DefaultSpanHandler.
        """
        if not proxy_tracer.is_content_tracing_enabled:
            logger.warning(
                "Traces will not be logged to Langfuse because Haystack tracing is disabled. "
                "To enable, set the HAYSTACK_CONTENT_TRACING_ENABLED environment variable to true "
                "before importing Haystack."
            )
        self._tracer = tracer
        # Keep _context as deprecated shim to avoid AttributeError if anyone uses it
        self._context: list[LangfuseSpan] = []
        self._name = name
        self._public = public
        self.enforce_flush = os.getenv(HAYSTACK_LANGFUSE_ENFORCE_FLUSH_ENV_VAR, "true").lower() == "true"
        self._span_handler = span_handler or DefaultSpanHandler()
        self._span_handler.init_tracer(tracer)

    @contextlib.contextmanager
    def trace(
        self, operation_name: str, tags: dict[str, Any] | None = None, parent_span: Span | None = None
    ) -> Iterator[Span]:
        """Create and manage a tracing span as a context manager."""
        tags = tags or {}
        span_name = tags.get(_COMPONENT_NAME_KEY, operation_name)
        component_type = tags.get(_COMPONENT_TYPE_KEY)
        is_root_span = not (parent_span or self.current_span())

        # Create a new span context
        span_context = SpanContext(
            name=span_name,
            operation_name=operation_name,
            component_type=component_type,
            tags=tags,
            # We use the current active span as the parent span if not provided to handle nested pipelines
            # The nested pipeline (or sub-pipeline) will be a child of the current active span
            parent_span=parent_span or self.current_span(),
            trace_name=self._name,
            public=self._public,
        )

        tracing_ctx = tracing_context_var.get({})

        # we need to properly exit context managers
        with contextlib.ExitStack() as stack:
            if is_root_span:
                # propagate_attributes sets trace_name and other trace-level metadata on the root
                # span and ALL child spans created within this context (full trace lifetime)
                stack.enter_context(
                    propagate_attributes(
                        trace_name=self._name,
                        user_id=tracing_ctx.get("user_id") if tracing_ctx.get("user_id") is not None else None,
                        session_id=tracing_ctx.get("session_id") if tracing_ctx.get("session_id") is not None else None,
                        version=tracing_ctx.get("version") if tracing_ctx.get("version") is not None else None,
                        tags=tracing_ctx.get("tags") if tracing_ctx.get("tags") is not None else None,
                    )
                )

            # Create span using the handler
            span = self._span_handler.create_span(span_context)

            # Build new span hierarchy: copy existing stack, add new span, save for restoration
            prev_stack = span_stack_var.get()
            new_stack = (prev_stack or []).copy()
            new_stack.append(span)
            token = span_stack_var.set(new_stack)

            span.set_tags(tags)

            try:
                yield span
            except Exception:
                # Exception occurred - capture exception info and pass to __exit__
                # This allows Langfuse/OpenTelemetry to properly mark the span with ERROR level
                exc_info = sys.exc_info()
                try:
                    # Process span data (may fail with nested pipeline exceptions)
                    self._span_handler.handle(span, component_type)

                    # End span with exception info (may fail if span data is corrupted)
                    raw_span = span.raw_span()
                    if span._context_manager is not None:
                        # Pass actual exception info to mark span as failed with ERROR level
                        span._context_manager.__exit__(*exc_info)
                    elif hasattr(raw_span, "end"):
                        # Only call end() if it's not a context manager
                        raw_span.end()
                except Exception as cleanup_error:
                    # Log cleanup errors but don't let them corrupt context
                    logger.warning(
                        "Error during span cleanup for {operation_name}: {cleanup_error}",
                        operation_name=operation_name,
                        cleanup_error=cleanup_error,
                    )

                # Re-raise the original exception
                raise
            else:
                # No exception - clean exit with success status
                # This preserves any manually-set log levels (WARNING, DEBUG)
                try:
                    # Process span data
                    self._span_handler.handle(span, component_type)

                    # End span successfully
                    raw_span = span.raw_span()
                    # In v3, we need to properly exit context managers
                    if span._context_manager is not None:
                        # No exception - pass None to indicate success
                        span._context_manager.__exit__(None, None, None)
                    elif hasattr(raw_span, "end"):
                        # Only call end() if it's not a context manager
                        raw_span.end()
                except Exception as cleanup_error:
                    # Log cleanup errors but don't let them corrupt context
                    logger.warning(
                        "Error during span cleanup for {operation_name}: {cleanup_error}",
                        operation_name=operation_name,
                        cleanup_error=cleanup_error,
                    )
            finally:
                # Restore previous span stack using saved token
                span_stack_var.reset(token)

                if self.enforce_flush:
                    self.flush()

    def flush(self) -> None:
        """Flush all pending spans to Langfuse."""
        self._tracer.flush()

    def current_span(self) -> Span | None:
        """
        Return the current active span.

        :return: The current span if available, else None.
        """
        # Get top of span stack (most recent span) from context-local storage
        stack = span_stack_var.get()
        return stack[-1] if stack else None

    def get_trace_url(self) -> str:
        """
        Return the URL to the tracing data.

        :return: The URL to the tracing data.
        """
        return self._tracer.get_trace_url() or ""

    def get_trace_id(self) -> str:
        """
        Return the trace ID.

        :return: The trace ID.
        """
        return self._tracer.get_current_trace_id() or ""
