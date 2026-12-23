# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Callable
from typing import Any, cast
from urllib.parse import urlparse

from haystack import logging
from haystack.core.serialization import generate_qualified_class_name, import_class_by_name
from haystack.tools import Tool, Toolset
from haystack.tools.tool import (
    _deserialize_outputs_to_state as _hs_deserialize_outputs_to_state,
)
from haystack.tools.tool import (
    _deserialize_outputs_to_string as _hs_deserialize_outputs_to_string,
)
from haystack.tools.tool import (
    _serialize_outputs_to_state as _hs_serialize_outputs_to_state,
)
from haystack.tools.tool import (
    _serialize_outputs_to_string as _hs_serialize_outputs_to_string,
)

from .compatibility_layer import http_lib, mcp_field_value
from .mcp_tool import (
    AsyncExecutor,
    MCPClient,
    MCPConnectionError,
    MCPServerInfo,
    MCPToolNotFoundError,
    SSEServerInfo,
    StdioServerInfo,
    StreamableHttpServerInfo,
    _MCPClientSessionManager,
    _remove_state_parameters,
)

logger = logging.getLogger(__name__)


def _serialize_outputs_to_state(config: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]] | None:
    """
    Serialize a per-tool `outputs_to_state` mapping (tool_name -> {state_key -> {source, handler}}).

    Callable handlers are converted to their string representation via Haystack's serialization helper.

    :param config: The per-tool `outputs_to_state` mapping to serialize
    :returns: The serialized mapping, or None if empty
    """
    if not config:
        return None
    serialized = {
        name: _hs_serialize_outputs_to_state(tool_config) for name, tool_config in config.items() if tool_config
    }
    return serialized or None


def _serialize_outputs_to_string(config: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]] | None:
    """
    Serialize a per-tool `outputs_to_string` mapping (tool_name -> {source?, handler?}).

    Callable handlers are converted to their string representation via Haystack's serialization helper.

    :param config: The per-tool `outputs_to_string` mapping to serialize
    :returns: The serialized mapping, or None if empty
    """
    if not config:
        return None
    serialized = {
        name: _hs_serialize_outputs_to_string(tool_config) for name, tool_config in config.items() if tool_config
    }
    return serialized or None


def _deserialize_outputs_to_state(config: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """
    Deserialize a per-tool `outputs_to_state` mapping, restoring string handlers back to callables.

    :param config: The per-tool `outputs_to_state` mapping to deserialize
    :returns: The deserialized mapping
    """
    if not config:
        return {}
    return {name: _hs_deserialize_outputs_to_state(tool_config) for name, tool_config in config.items() if tool_config}


def _deserialize_outputs_to_string(config: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """
    Deserialize a per-tool `outputs_to_string` mapping, restoring string handlers back to callables.

    :param config: The per-tool `outputs_to_string` mapping to deserialize
    :returns: The deserialized mapping
    """
    if not config:
        return {}
    return {name: _hs_deserialize_outputs_to_string(tool_config) for name, tool_config in config.items() if tool_config}


class MCPToolset(Toolset):
    """
    A Toolset that connects to an MCP (Model Context Protocol) server and provides access to its tools.

    MCPToolset dynamically discovers and loads all tools from any MCP-compliant server,
    supporting both network-based streaming connections (Streamable HTTP, SSE) and local
    process-based stdio connections.
    This dual connectivity allows for integrating with both remote and local MCP servers.

    Example using MCPToolset in a Haystack Pipeline:
    ```python
    # Prerequisites:
    # 1. pip install uvx mcp-server-time  # Install required MCP server and tools
    # 2. export OPENAI_API_KEY="your-api-key"  # Set up your OpenAI API key

    from haystack import Pipeline
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.tools.mcp import MCPToolset, StdioServerInfo

    # Create server info for the time service (can also use SSEServerInfo for remote servers)
    server_info = StdioServerInfo(command="uvx", args=["mcp-server-time", "--local-timezone=Europe/Berlin"])

    # Create the toolset - this will automatically discover all available tools
    # You can optionally specify which tools to include
    mcp_toolset = MCPToolset(
        server_info=server_info,
        tool_names=["get_current_time"]  # Only include the get_current_time tool
    )

    # Create a pipeline with an Agent that owns the tool-calling loop.
    # The Agent passes the toolset to the chat generator, executes any requested
    # tool calls, and continues until a final answer is produced.
    pipeline = Pipeline()
    pipeline.add_component("agent", Agent(chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"), tools=mcp_toolset))

    # Run the pipeline with a user question
    user_input = "What is the time in New York? Be brief."
    user_input_msg = ChatMessage.from_user(text=user_input)

    result = pipeline.run({"agent": {"messages": [user_input_msg]}})
    print(result["agent"]["messages"][-1].text)
    ```

    You can also use the toolset via Streamable HTTP to talk to remote servers:
    ```python
    from haystack_integrations.tools.mcp import MCPToolset, StreamableHttpServerInfo

    # Create the toolset with streamable HTTP connection
    toolset = MCPToolset(
        server_info=StreamableHttpServerInfo(url="http://localhost:8000/mcp"),
        tool_names=["multiply"]  # Optional: only include specific tools
    )
    # Use the toolset as shown in the pipeline example above
    ```

    Example with state configuration for Agent integration:
    ```python
    from haystack_integrations.tools.mcp import MCPToolset, StdioServerInfo

    # Create the toolset with per-tool state configuration
    # This enables tools to read from and write to the Agent's State
    toolset = MCPToolset(
        server_info=StdioServerInfo(command="uvx", args=["mcp-server-git"]),
        tool_names=["git_status", "git_diff", "git_log"],

        # Maps the state key "repository" to the tool parameter "repo_path" for each tool
        inputs_from_state={
            "git_status": {"repository": "repo_path"},
            "git_diff": {"repository": "repo_path"},
            "git_log": {"repository": "repo_path"},
        },
        # Map tool outputs to state keys for each tool
        outputs_to_state={
            "git_status": {"status_result": {"source": "status"}},  # Extract "status" from output
            "git_diff": {"diff_result": {}},  # use full output with default handling
        },
    )
    ```

    Example overriding the descriptions the server gives its tools:
    ```python
    from haystack_integrations.tools.mcp import MCPToolset, StdioServerInfo

    # Tools listed in tool_descriptions get the given description; the others keep the server's
    toolset = MCPToolset(
        server_info=StdioServerInfo(command="uvx", args=["mcp-server-git"]),
        tool_names=["git_status", "git_diff", "git_log"],
        tool_descriptions={
            "git_diff": "Show unstaged changes. Call this before git_log when reviewing local work.",
        },
    )
    ```

    Example using SSE (deprecated):
    ```python
    from haystack_integrations.tools.mcp import MCPToolset, SSEServerInfo

    # Create the toolset with an SSE connection
    sse_toolset = MCPToolset(
        server_info=SSEServerInfo(url="http://some-remote-server.com:8000/sse"),
        tool_names=["add", "subtract"]  # Only include specific tools
    )

    # Use the toolset as shown in the pipeline example above
    ```
    """

    def __init__(
        self,
        server_info: MCPServerInfo,
        tool_names: list[str] | None = None,
        connection_timeout: float = 30.0,
        invocation_timeout: float = 30.0,
        eager_connect: bool = False,
        inputs_from_state: dict[str, dict[str, str]] | None = None,
        outputs_to_state: dict[str, dict[str, dict[str, Any]]] | None = None,
        outputs_to_string: dict[str, dict[str, Any]] | None = None,
        tool_descriptions: dict[str, str] | None = None,
    ) -> None:
        """
        Initialize the MCP toolset.

        :param server_info: Connection information for the MCP server
        :param tool_names: Optional list of tool names to include. If provided, only tools with
                          matching names will be added to the toolset.
        :param connection_timeout: Timeout in seconds for server connection
        :param invocation_timeout: Default timeout in seconds for tool invocations
        :param eager_connect: If True, connect to server and load tools during initialization.
                             If False (default), defer connection to warm_up.
        :param inputs_from_state: Optional dictionary mapping tool names to their inputs_from_state config.
                                 Each config maps state keys to tool parameter names.
                                 The LLM does not see the mapped parameters.
                                 Tool names should match available tools from the server; a warning is logged for
                                 unknown tools. Note: With Haystack >= 2.22.0, parameter names are validated;
                                 ValueError is raised for invalid parameters. With earlier versions, invalid
                                 parameters fail at runtime.
                                 Example: `{"git_status": {"repository": "repo_path"}}`
        :param outputs_to_state: Optional dictionary mapping tool names to their outputs_to_state config.
                                Each config defines how tool outputs map to state keys with optional handlers.
                                Tool names should match available tools from the server; a warning is logged for
                                unknown tools.
                                Example: `{"git_status": {"status_result": {"source": "status"}}}`
        :param outputs_to_string: Optional dictionary mapping tool names to their outputs_to_string config.
                                 Each config defines how tool outputs are converted to strings.
                                 Tool names should match available tools from the server; a warning is logged for
                                 unknown tools.
                                 Example: `{"git_diff": {"source": "diff", "handler": format_diff}}`
        :param tool_descriptions: Optional dictionary mapping tool names to the description to use instead of
                                 the one the server provides. Tools not in the mapping keep the server's description.
                                 Tool names should match available tools from the server; a warning is logged for
                                 unknown tools.
                                 Example: `{"git_diff": "Show unstaged changes in the repository."}`
        :raises MCPToolNotFoundError: If any of the specified tool names are not found on the server
        :raises ValueError: If parameter names in inputs_from_state are invalid (Haystack >= 2.22.0 only)
        """
        # Store configuration
        self.server_info = server_info
        self.tool_names = tool_names
        self.connection_timeout = connection_timeout
        self.invocation_timeout = invocation_timeout
        self.eager_connect = eager_connect
        self.inputs_from_state = inputs_from_state or {}
        self.outputs_to_state = outputs_to_state or {}
        self.outputs_to_string = outputs_to_string or {}
        self.tool_descriptions = tool_descriptions or {}
        self._warmup_called = False
        self._worker: _MCPClientSessionManager | None = None

        if not eager_connect:
            # Do not connect during validation; expose a toolset with one fake tool to pass validation
            placeholder_tool = Tool(
                name=f"mcp_not_connected_placeholder_{id(self)}",
                description="Placeholder tool initialised when eager_connect is turned off",
                parameters={"type": "object", "properties": {}, "additionalProperties": True},
                function=lambda: None,
            )
            super().__init__(tools=[placeholder_tool])
        else:
            tools = self._connect_and_load_tools()
            super().__init__(tools=tools)
            self._warmup_called = True

    def warm_up(self) -> None:
        """
        Connect and load tools unless already connected.

        This method is automatically called by `Agent.warm_up()` and `Pipeline.warm_up()`.
        You can also call it directly before using the toolset to ensure all tool schemas
        are available without performing a real invocation.
        """
        if self._warmup_called:
            return

        # connect and load tools never adds duplicate tools, set the tools attribute directly
        self.tools = self._connect_and_load_tools()
        self._warmup_called = True

    def _connect_and_load_tools(self) -> list[Tool]:
        """Connect and load tools."""
        try:
            # Create the client and spin up a worker so open/close happen in the
            # same coroutine, avoiding AnyIO cancel-scope issues.
            client = self.server_info.create_client()
            self._worker = _MCPClientSessionManager(client, timeout=self.connection_timeout)

            tools = self._worker.tools()

            # If tool_names is provided, validate that all requested tools exist
            if self.tool_names:
                available_tools = {tool.name for tool in tools}
                missing_tools = set(self.tool_names) - available_tools
                if missing_tools:
                    message = (
                        f"The following tools were not found: {', '.join(missing_tools)}. "
                        f"Available tools: {', '.join(available_tools)}"
                    )
                    raise MCPToolNotFoundError(
                        message=message, tool_name=next(iter(missing_tools)), available_tools=list(available_tools)
                    )

            # This is a factory that creates the invocation function for the Tool
            def create_invoke_tool(
                owner_toolset: "MCPToolset",
                mcp_client: MCPClient,
                tool_name: str,
                tool_timeout: float,
                outputs_to_state: dict[str, Any] | None = None,
            ) -> Callable[..., Any]:
                """Return a closure that keeps a strong reference to *owner_toolset* alive."""

                def invoke_tool(**kwargs: Any) -> Any:
                    _ = owner_toolset  # strong reference so GC can't collect the toolset too early
                    result = AsyncExecutor.get_instance().run(
                        mcp_client.call_tool(tool_name, kwargs), timeout=tool_timeout
                    )
                    # Parse JSON to dict only when outputs_to_state is configured.
                    # State output handlers require a dict; ToolCallResult.result expects str otherwise.
                    if outputs_to_state:
                        parsed = json.loads(result)

                        # Per MCP spec, content[] may contain TextContent, ImageContent, AudioContent, etc.
                        # Parse only first TextContent block (state output handlers require a dict, not a list).
                        content = parsed.get("content", [])
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "text":
                                text = block.get("text", "")
                                try:
                                    return json.loads(text)
                                except (json.JSONDecodeError, TypeError):
                                    return text

                        # No TextContent found, return full parsed response as fallback
                        return parsed
                    return result

                return invoke_tool

            # Create Tool instances not MCPTool for each available tool
            haystack_tools = []
            for tool_info in tools:
                # Skip tools not in the tool_names list if tool_names is provided
                if self.tool_names is not None and tool_info.name not in self.tool_names:
                    logger.debug(
                        "Skipping tool '{tool_name}' as it's not in the requested tool_names list",
                        tool_name=tool_info.name,
                    )
                    continue

                # Use the helper function to create the invoke_tool function
                tool_outputs_to_state = self.outputs_to_state.get(tool_info.name)
                tool = Tool(
                    name=tool_info.name,
                    description=self.tool_descriptions.get(tool_info.name) or tool_info.description or "",
                    parameters=mcp_field_value(model=tool_info, name="input_schema"),
                    function=create_invoke_tool(
                        self, client, tool_info.name, self.invocation_timeout, tool_outputs_to_state
                    ),
                    inputs_from_state=self.inputs_from_state.get(tool_info.name),
                    outputs_to_state=tool_outputs_to_state,
                    outputs_to_string=self.outputs_to_string.get(tool_info.name),
                )
                # Done after creating the Tool, which validates inputs_from_state against the full schema
                _remove_state_parameters(parameters=tool.parameters, inputs_from_state=tool.inputs_from_state)
                haystack_tools.append(tool)

            # Validate per-tool configs reference known tools
            self._validate_state_configs({tool.name for tool in haystack_tools})

            return haystack_tools
        except Exception as e:
            # We need to close because we could connect properly, retrieve tools yet
            # fail because of validation errors
            self.close()

            if isinstance(e, (MCPToolNotFoundError, ValueError)):
                raise  # re-raise validation errors as is to show original message

            # Create informative error message for SSE connection errors
            # Common error handling for HTTP-based transports
            if isinstance(self.server_info, (SSEServerInfo | StreamableHttpServerInfo)):
                # Determine transport type for messages
                transport_name = "SSE" if isinstance(self.server_info, SSEServerInfo) else "streamable HTTP"
                server_url = self.server_info.url

                base_message = f"Failed to connect to MCP server via {transport_name}"
                checks = [
                    f"1. The server URL is correct (attempted: {server_url})",
                    "2. The server is running and accessible",
                    "3. Authentication token is correct (if required)",
                ]

                # Add specific connection error details for network issues
                connect_error = http_lib.ConnectError
                has_connect_error = isinstance(e, connect_error) or (
                    isinstance(e, ExceptionGroup) and any(isinstance(exc, connect_error) for exc in e.exceptions)
                )

                if has_connect_error:
                    # Use urlparse to reliably get scheme, hostname, and port
                    parsed_url = urlparse(server_url)
                    port_str = ""
                    if parsed_url.port:
                        port_str = str(parsed_url.port)
                    elif parsed_url.scheme == "http":
                        port_str = "80 (default)"
                    elif parsed_url.scheme == "https":
                        port_str = "443 (default)"
                    else:
                        port_str = "unknown (scheme not http/https or missing)"

                    # Ensure hostname is handled correctly (it might be None)
                    hostname_str = str(parsed_url.hostname) if parsed_url.hostname else "<unknown>"

                    # Replace generic accessible message with specific network details
                    checks[1] = f"2. The address '{hostname_str}' and port '{port_str}' are correct"
                    checks.append("4. There are no firewall or network connectivity issues")

                message = f"{base_message}. Please check if:\n" + "\n".join(checks)

            # and for stdio connection errors
            elif isinstance(self.server_info, StdioServerInfo):  # stdio connection
                base_message = "Failed to start MCP server process"
                stdio_info = self.server_info
                args_str = " ".join(stdio_info.args) if stdio_info.args else ""
                cmd = f"{stdio_info.command}{' ' + args_str if args_str else ''}"
                checks = [f"1. The command and arguments are correct (attempted: {cmd})"]
                message = f"{base_message}. Please check if:\n" + "\n".join(checks)
            else:
                message = f"Unsupported server info type: {type(self.server_info)}"

            raise MCPConnectionError(message=message, server_info=self.server_info, operation="initialize") from e

    def _validate_state_configs(self, available_tool_names: set[str]) -> None:
        """
        Validate that tool names in the per-tool configs exist in the toolset.

        Logs a warning for any tool names in the per-tool configs that don't match
        available tools in the toolset.

        :param available_tool_names: Set of tool names that are available in the toolset
        """
        configs: list[tuple[str, dict[str, Any]]] = [
            ("inputs_from_state", self.inputs_from_state),
            ("outputs_to_state", self.outputs_to_state),
            ("outputs_to_string", self.outputs_to_string),
            ("tool_descriptions", self.tool_descriptions),
        ]
        for config_name, config in configs:
            if config:
                unknown_tools = set(config.keys()) - available_tool_names
                if unknown_tools:
                    logger.warning(
                        "{config_name} references unknown tools: {unknown_tools}. Available tools: {available_tools}",
                        config_name=config_name,
                        unknown_tools=unknown_tools,
                        available_tools=available_tool_names,
                    )

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the MCPToolset to a dictionary.

        :returns: A dictionary representation of the MCPToolset
        """
        return {
            "type": generate_qualified_class_name(type(self)),
            "data": {
                "server_info": self.server_info.to_dict(),
                "tool_names": self.tool_names,
                "connection_timeout": self.connection_timeout,
                "invocation_timeout": self.invocation_timeout,
                "eager_connect": self.eager_connect,
                "inputs_from_state": self.inputs_from_state if self.inputs_from_state else None,
                "outputs_to_state": _serialize_outputs_to_state(self.outputs_to_state),
                "outputs_to_string": _serialize_outputs_to_string(self.outputs_to_string),
                "tool_descriptions": self.tool_descriptions if self.tool_descriptions else None,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCPToolset":
        """
        Deserialize an MCPToolset from a dictionary.

        :param data: Dictionary representation of the MCPToolset
        :returns: A new MCPToolset instance
        """
        inner_data = data["data"]

        # Reconstruct the server_info object
        server_info_dict = inner_data.get("server_info", {})
        server_info_class = import_class_by_name(server_info_dict["type"])
        server_info = cast(MCPServerInfo, server_info_class).from_dict(server_info_dict)

        # Deserialize state configuration parameters
        inputs_from_state = inner_data.get("inputs_from_state")
        outputs_to_state = _deserialize_outputs_to_state(inner_data.get("outputs_to_state"))
        outputs_to_string = _deserialize_outputs_to_string(inner_data.get("outputs_to_string"))

        # Create a new MCPToolset instance
        return cls(
            server_info=server_info,
            tool_names=inner_data.get("tool_names"),
            connection_timeout=inner_data.get("connection_timeout", 30.0),
            invocation_timeout=inner_data.get("invocation_timeout", 30.0),
            eager_connect=inner_data.get("eager_connect", False),
            inputs_from_state=inputs_from_state if inputs_from_state else None,
            outputs_to_state=outputs_to_state if outputs_to_state else None,
            outputs_to_string=outputs_to_string if outputs_to_string else None,
            tool_descriptions=inner_data.get("tool_descriptions"),
        )

    def close(self) -> None:
        """Close the underlying MCP client safely."""
        if hasattr(self, "_worker") and self._worker:
            try:
                self._worker.stop()
            except Exception as e:
                logger.debug(f"TOOLSET: error during worker stop: {e!s}")
            finally:
                self._worker = None
                self._warmup_called = False

    def __del__(self) -> None:
        self.close()
