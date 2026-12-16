# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Any

from haystack.core.serialization import generate_qualified_class_name
from haystack.tools import Toolset
from haystack.utils import Secret, deserialize_callable, serialize_callable

from .a2a_tool import A2ATool, InputHandler, _deserialize_headers, _run_sync, _serialize_headers


class A2AToolset(Toolset):
    """
    A Toolset with one `A2ATool` for each remote A2A agent.

    ### Usage example
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.utils import Secret
    from haystack_integrations.tools.a2a import A2AToolset

    remote = A2AToolset(
        agents={"travel_planner": "https://travel.example.com", "weather": "https://weather.example.com"},
        headers={"travel_planner": {"X-API-Key": Secret.from_env_var("TRAVEL_API_KEY")}},
    )
    agent = Agent(chat_generator=OpenAIChatGenerator(), tools=remote, state_schema=remote.state_schema())
    ```
    """

    def __init__(
        self,
        agents: dict[str, str],
        *,
        headers: dict[str, dict[str, str | Secret]] | None = None,
        input_handler: InputHandler | None = None,
        connection_timeout: float = 30.0,
        invocation_timeout: float = 300.0,
        eager_connect: bool = False,
    ) -> None:
        """
        Create the toolset.

        :param agents: Tool names mapped to the URLs of the remote agents. See `A2ATool` for the URL format.
        :param headers: Tool names mapped to the HTTP headers sent to that agent only.
        :param input_handler: Function that answers questions from any of the remote agents. See `A2ATool`.
        :param connection_timeout: Seconds allowed for connecting to a remote agent and for loading its Agent Card.
        :param invocation_timeout: Seconds allowed for one exchange with a remote agent.
        :param eager_connect: If True, load all Agent Cards when the toolset is created.
        :raises ValueError: If `agents` is empty, `headers` names an unknown agent, two names map to the same State
            key, or `A2ATool` rejects a name, URL or timeout.
        :raises A2AConnectionError: If `eager_connect` is True and an Agent Card can't be loaded or names no usable
            interface.
        """
        if not agents:
            msg = "A2AToolset needs at least one agent."
            raise ValueError(msg)
        unknown = set(headers or {}) - set(agents)
        if unknown:
            msg = f"headers names agents that are not in agents: {sorted(unknown)}"
            raise ValueError(msg)

        self.agents = dict(agents)
        self.headers = {name: dict(h) for name, h in headers.items()} if headers is not None else None
        self.input_handler = input_handler
        self.connection_timeout = connection_timeout
        self.invocation_timeout = invocation_timeout
        self.eager_connect = eager_connect

        tools = [
            A2ATool(
                name=name,
                url=url,
                headers=(self.headers or {}).get(name),
                input_handler=input_handler,
                connection_timeout=connection_timeout,
                invocation_timeout=invocation_timeout,
            )
            for name, url in self.agents.items()
        ]
        state_keys = [tool.state_key for tool in tools]
        if len(set(state_keys)) != len(state_keys):
            msg = f"Agent names must map to distinct State keys, got {state_keys}."
            raise ValueError(msg)
        super().__init__(tools=list(tools))
        if eager_connect:
            self.warm_up()

    def state_schema(self) -> dict[str, Any]:
        """
        Return the State schema entries of all tools.

        :returns: A dictionary to merge into the Agent's `state_schema`.
        """
        schema: dict[str, Any] = {}
        for tool in self.tools:
            if isinstance(tool, A2ATool):
                schema.update(tool.state_schema())
        return schema

    def warm_up(self) -> None:
        """
        Load the Agent Cards that are not loaded yet, concurrently.

        :raises A2AConnectionError: If a card can't be loaded or names no usable interface.
        """
        _run_sync(self.warm_up_async())

    async def warm_up_async(self) -> None:
        """
        Load the Agent Cards that are not loaded yet, concurrently.

        :raises A2AConnectionError: If a card can't be loaded or names no usable interface.
        """
        await asyncio.gather(*(tool.warm_up_async() for tool in self.tools if isinstance(tool, A2ATool)))

    def _to_trace_dict(self) -> dict[str, Any]:
        """Describe the toolset for tracing, without headers or the input handler."""
        return {
            "type": generate_qualified_class_name(type(self)),
            "data": {"tools": [tool._to_trace_dict() for tool in self.tools if isinstance(tool, A2ATool)]},
        }

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the toolset to a dictionary.

        :returns: Dictionary with the toolset type and every init parameter.
        """
        return {
            "type": generate_qualified_class_name(type(self)),
            "data": {
                "agents": dict(self.agents),
                "headers": {name: _serialize_headers(h) for name, h in self.headers.items()} if self.headers else None,
                "input_handler": serialize_callable(self.input_handler) if self.input_handler else None,
                "connection_timeout": self.connection_timeout,
                "invocation_timeout": self.invocation_timeout,
                "eager_connect": self.eager_connect,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "A2AToolset":
        """
        Deserialize the toolset from a dictionary.

        The Agent Cards are loaded only if `eager_connect` is True.

        :param data: Dictionary created by `to_dict()`.
        :returns: The toolset.
        """
        params = dict(data["data"])
        if params.get("headers"):
            params["headers"] = {name: _deserialize_headers(h) for name, h in params["headers"].items()}
        if params.get("input_handler"):
            params["input_handler"] = deserialize_callable(params["input_handler"])
        return cls(**params)
