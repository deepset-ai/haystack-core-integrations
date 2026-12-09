# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for construction, lazy loading, headers, origin checks, serialization and tracing."""

import asyncio
import itertools
import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from a2a.types import AgentCard, AgentInterface
from haystack import Pipeline, tracing
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from haystack_integrations.tools.a2a import A2AConnectionError, A2AInputRequest, A2ATool, A2AToolset, client
from haystack_integrations.tools.a2a import a2a_tool as a2a_tool_module

from .a2a_server import make_card
from .conftest import ScriptedChatGenerator, calls, make_agent, tool_results


def answer_aisle(_request: A2AInputRequest, _context: dict[str, Any]) -> str:
    return "aisle"


class TestConstruction:
    @pytest.mark.parametrize("name", ["", "has space", "x" * 65, "dots.not.allowed"])
    def test_invalid_name(self, name):
        with pytest.raises(ValueError, match="Invalid tool name"):
            A2ATool(name=name, url="http://localhost:1")

    @pytest.mark.parametrize(
        "url",
        [
            "",
            "localhost:1",
            "ftp://example.com",
            "https://user:pass@example.com",
            "https://example.com:0",
            "https://example.com:65536",
            # The Agent Card path can't be appended to a base URL with a query string or a fragment
            "https://example.com?key=1",
            "https://example.com?",
            "https://example.com/#section",
            "https://example.com#",
            "https://example.com/card.json#section",
        ],
    )
    def test_invalid_url(self, url):
        with pytest.raises(ValueError, match="Invalid URL"):
            A2ATool(name="travel", url=url)

    @pytest.mark.parametrize("name", ["travel\n", "travel "])
    def test_name_with_trailing_whitespace(self, name):
        with pytest.raises(ValueError, match="Invalid tool name"):
            A2ATool(name=name, url="http://localhost:1")

    @pytest.mark.parametrize(
        "timeouts",
        [
            {"invocation_timeout": 0},
            {"connection_timeout": -1},
            {"invocation_timeout": float("nan")},
            {"connection_timeout": float("inf")},
        ],
    )
    def test_invalid_timeout(self, timeouts):
        with pytest.raises(ValueError, match="must be positive numbers"):
            A2ATool(name="travel", url="http://localhost:1", **timeouts)

    def test_nothing_is_fetched_at_construction(self, a2a_server):
        tool = A2ATool(name="travel-planner", url=a2a_server.url)

        assert a2a_server.script.received.headers == []
        assert tool.state_key == "a2a_travel_planner"
        assert tool.state_schema() == {"a2a_travel_planner": {"type": dict}}
        assert tool.description.startswith("Sends a message to the remote agent at")
        assert set(tool.parameters["properties"]) == {"message", "task_id"}
        assert tool.parameters["additionalProperties"] is False

    def test_eager_connect_loads_the_card_and_description(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url, eager_connect=True)

        assert len(a2a_server.script.received.headers) == 1
        assert (
            tool.description
            == "Travel Agent: Plans and books trips.\nSkills:\n- Book flights: Finds and books flights."
        )

    def test_warm_up_is_idempotent(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url)

        tool.warm_up()
        tool.warm_up()
        asyncio.run(tool.warm_up_async())

        assert len(a2a_server.script.received.headers) == 1

    @pytest.mark.parametrize("description", ["Books trips for employees.", ""])
    def test_user_description_is_kept(self, a2a_server, description):
        tool = A2ATool(name="travel", url=a2a_server.url, description=description)

        tool.warm_up()

        assert tool.description == description
        assert tool.to_dict()["data"]["description"] == description

    @pytest.mark.parametrize(
        ("name", "description", "skill_description", "expected"),
        [
            ("Travel Agent", "", "Finds flights.", "Travel Agent\nSkills:\n- Book flights: Finds flights."),
            ("Travel Agent", "Can do this:", "Books:", "Travel Agent: Can do this:\nSkills:\n- Book flights: Books:"),
            ("", "", "", "Skills:\n- Book flights"),
        ],
    )
    def test_description_from_a_card_with_missing_texts(self, name, description, skill_description, expected):
        card = make_card("http://unused")
        card.name, card.description, card.skills[0].description = name, description, skill_description

        assert A2ATool._describe(card) == expected

    def test_card_description_is_not_serialized(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url)

        tool.warm_up()

        assert tool.to_dict()["data"]["description"] is None

    def test_long_card_description_is_cut(self, make_server):
        server = make_server()
        server.card.description = "x" * 5000
        tool = A2ATool(name="travel", url=server.url)

        tool.warm_up()

        assert len(tool.description) == 2000

    def test_concurrent_first_calls_end_with_one_card(self, a2a_server, monkeypatch):
        tool = A2ATool(name="travel", url=a2a_server.url)
        all_fetched = threading.Barrier(5, timeout=10)
        original_fetch = client.fetch_card
        numbers = itertools.count(1)

        async def fetch_distinct(*args: Any, **kwargs: Any) -> AgentCard:
            # Every caller fetches its own card before any of them stores one
            card = await original_fetch(*args, **kwargs)
            card.description = f"Card number {next(numbers)}."
            await asyncio.to_thread(all_fetched.wait)
            return card

        monkeypatch.setattr(a2a_tool_module, "fetch_card", fetch_distinct)

        async def first_call() -> AgentCard:
            async with client.http_client(None, 5, 5) as http:
                return await tool._ensure_card(http)

        with ThreadPoolExecutor(5) as pool:
            cards = list(pool.map(lambda _: asyncio.run(first_call()), range(5)))

        assert next(numbers) == 6
        assert all(card is tool._card for card in cards)
        assert tool.description == A2ATool._describe(tool._card)

    @pytest.mark.parametrize("query", ["", "?version=1"])
    def test_card_url_ending_in_json(self, a2a_server, query):
        tool = A2ATool(name="travel", url=f"{a2a_server.url}/.well-known/agent-card.json{query}")

        assert tool.invoke(message="hi")["reply"] == "echo: hi"

    async def test_sync_invoke_inside_a_running_event_loop(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url)

        assert tool.invoke(message="hi")["reply"] == "echo: hi"

    def test_card_that_offers_only_unsupported_transports_is_refused(self, make_server):
        server = make_server(binding="GRPC")

        with pytest.raises(A2AConnectionError, match="no usable interface"):
            A2ATool(name="travel", url=server.url).warm_up()

    def test_card_with_an_unsupported_protocol_version_is_refused(self, make_server):
        server = make_server()
        server.card.supported_interfaces[0].protocol_version = "0.2"

        with pytest.raises(A2AConnectionError, match="no usable interface"):
            A2ATool(name="travel", url=server.url).warm_up()


class TestHeadersAndOrigin:
    def test_secret_headers_are_sent_on_card_and_rpc(self, a2a_server, monkeypatch):
        monkeypatch.setenv("TRAVEL_KEY", "s3cret")
        tool = A2ATool(
            name="travel",
            url=a2a_server.url,
            headers={"X-API-Key": Secret.from_env_var("TRAVEL_KEY"), "X-Client": "haystack"},
        )

        tool.invoke(message="hi")

        received = a2a_server.script.received.headers
        assert len(received) >= 2
        assert all(h["x-api-key"] == "s3cret" and h["x-client"] == "haystack" for h in received)

    def test_unresolved_secret_header_is_sent_empty(self, a2a_server, monkeypatch):
        monkeypatch.delenv("MISSING_KEY", raising=False)
        tool = A2ATool(
            name="travel", url=a2a_server.url, headers={"X-API-Key": Secret.from_env_var("MISSING_KEY", strict=False)}
        )

        tool.invoke(message="hi")

        assert [h["x-api-key"] for h in a2a_server.script.received.headers] == ["", ""]

    def test_headers_and_agents_are_copied(self):
        headers: dict[str, Any] = {"X-API-Key": "k"}
        agents = {"a": "http://127.0.0.1:1"}
        toolset_headers = {"a": headers}
        tool = A2ATool(name="travel", url="http://127.0.0.1:1", headers=headers)
        toolset = A2AToolset(agents=agents, headers=toolset_headers)

        headers["X-Added"] = "later"
        agents["b"] = "http://127.0.0.1:2"
        toolset_headers["b"] = {}
        toolset.to_dict()["data"]["agents"]["c"] = "http://127.0.0.1:3"

        assert tool.headers == {"X-API-Key": "k"}
        assert toolset.agents == {"a": "http://127.0.0.1:1"}
        assert toolset.headers == {"a": {"X-API-Key": "k"}}
        assert toolset.tools[0].headers == {"X-API-Key": "k"}

    def test_toolset_headers_go_to_their_agent_only(self, make_server):
        a, b = make_server(), make_server()
        toolset = A2AToolset(agents={"a": a.url, "b": b.url}, headers={"a": {"X-API-Key": "key-a"}})

        for tool in toolset:
            tool.invoke(message="hi")

        assert all(h.get("x-api-key") == "key-a" for h in a.script.received.headers)
        assert all("x-api-key" not in h for h in b.script.received.headers)

    def test_interface_on_another_origin_is_refused_with_headers(self, make_server):
        server = make_server(interface_url="http://127.0.0.2:9/")
        tool = A2ATool(name="travel", url=server.url, headers={"X-API-Key": "k"})

        with pytest.raises(A2AConnectionError, match="same origin"):
            tool.warm_up()

    def test_interface_on_another_origin_is_used_without_headers(self, make_server):
        target = make_server()
        server = make_server(interface_url=f"{target.url}/")

        result = A2ATool(name="travel", url=server.url).invoke(message="hi")

        assert result["reply"] == "echo: hi"
        assert target.script.received.texts() == ["hi"]

    @pytest.mark.parametrize(
        ("url", "interfaces", "same_origin_only", "usable"),
        [
            ("https://travel.example.com", ["http://travel.example.com/"], False, []),
            ("https://travel.example.com", ["https://travel.example.com:443/a2a"], True, [0]),
            ("https://travel.example.com", ["https://travel.example.com:8443/a2a"], True, []),
            ("https://travel.example.com", ["https://user:pass@travel.example.com/"], False, []),
            ("https://travel.example.com", ["https://TRAVEL.example.com/"], True, [0]),
            ("https://travel.example.com", ["https://travel.example.com.evil.com/"], True, []),
            ("https://travel.example.com", ["https://evil.com/", "https://travel.example.com/a2a"], True, [1]),
            ("https://travel.example.com", ["https://[::1/"], False, []),
            ("http://[::1]:8000", ["http://[0:0:0:0:0:0:0:1]:8000/"], True, [0]),
        ],
    )
    async def test_interface_filtering(self, url, interfaces, same_origin_only, usable):
        card = make_card("http://unused")
        del card.supported_interfaces[:]
        card.supported_interfaces.extend(
            AgentInterface(protocol_binding="JSONRPC", url=u, protocol_version="1.0") for u in interfaces
        )

        class Resolver:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            async def get_agent_card(self, **_kwargs: Any) -> AgentCard:
                return card

        async with httpx.AsyncClient() as http:
            with patch.object(client, "A2ACardResolver", Resolver):
                if not usable:
                    with pytest.raises(A2AConnectionError, match="no usable interface"):
                        await client.fetch_card(http, url, same_origin_only=same_origin_only, timeout=1)
                    return
                filtered = await client.fetch_card(http, url, same_origin_only=same_origin_only, timeout=1)

        assert [i.url for i in filtered.supported_interfaces] == [interfaces[i] for i in usable]


def test_handler_outside_the_allowlist_is_refused(monkeypatch):
    monkeypatch.delenv("HAYSTACK_DESERIALIZATION_ALLOWLIST", raising=False)
    data = A2ATool(name="travel", url="http://127.0.0.1:1", input_handler=answer_aisle).to_dict()

    with pytest.raises(Exception, match="allowlist"):
        A2ATool.from_dict(data)


@pytest.fixture
def _allow_test_handlers(monkeypatch):
    # User handlers must be on Haystack's deserialization allowlist, as the docs say
    monkeypatch.setenv("HAYSTACK_DESERIALIZATION_ALLOWLIST", "tests.*")


@pytest.mark.usefixtures("_allow_test_handlers")
class TestSerialization:
    def test_tool_round_trip(self, monkeypatch):
        monkeypatch.setenv("TRAVEL_KEY", "x")
        tool = A2ATool(
            name="travel",
            url="http://127.0.0.1:1",
            description="Books trips.",
            headers={"X-API-Key": Secret.from_env_var("TRAVEL_KEY"), "X-Client": "haystack"},
            input_handler=answer_aisle,
            connection_timeout=3,
            invocation_timeout=60,
        )

        data = tool.to_dict()
        restored = A2ATool.from_dict(json.loads(json.dumps(data)))

        assert data["data"] == {
            "name": "travel",
            "url": "http://127.0.0.1:1",
            "description": "Books trips.",
            "headers": {
                "X-API-Key": {"type": "env_var", "env_vars": ["TRAVEL_KEY"], "strict": True},
                "X-Client": "haystack",
            },
            "input_handler": "tests.test_a2a_tool_config.answer_aisle",
            "connection_timeout": 3,
            "invocation_timeout": 60,
            "eager_connect": False,
        }
        assert restored.to_dict() == data
        assert restored.headers["X-API-Key"].resolve_value() == "x"
        assert restored.input_handler is answer_aisle
        assert restored.state_key == "a2a_travel"

    def test_from_dict_does_not_connect(self):
        tool = A2ATool.from_dict(A2ATool(name="travel", url="http://127.0.0.1:1").to_dict())

        assert tool._card is None

    def test_from_dict_with_eager_connect_connects(self, a2a_server):
        data = A2ATool(name="travel", url=a2a_server.url).to_dict()
        data["data"]["eager_connect"] = True

        tool = A2ATool.from_dict(data)

        assert tool._card is not None

    def test_token_secret_is_not_serializable(self):
        tool = A2ATool(name="travel", url="http://127.0.0.1:1", headers={"X-API-Key": Secret.from_token("t")})

        with pytest.raises(ValueError, match="Cannot serialize token-based secret"):
            tool.to_dict()

    def test_lambda_handler_is_not_serializable(self):
        tool = A2ATool(name="travel", url="http://127.0.0.1:1", input_handler=lambda _request, _context: "x")

        with pytest.raises(Exception, match="lambda"):
            tool.to_dict()

    @pytest.mark.parametrize("handler", [answer_aisle, None])
    def test_toolset_round_trip(self, handler):
        toolset = A2AToolset(
            agents={"a": "http://127.0.0.1:1", "b": "http://127.0.0.1:2"},
            headers={"a": {"X-API-Key": Secret.from_env_var("A_KEY")}},
            input_handler=handler,
            connection_timeout=5,
            invocation_timeout=50,
        )

        restored = A2AToolset.from_dict(json.loads(json.dumps(toolset.to_dict())))

        assert restored.to_dict() == toolset.to_dict()
        assert restored.input_handler is handler
        assert [t.name for t in restored] == ["a", "b"]
        assert restored.state_schema() == {"a2a_a": {"type": dict}, "a2a_b": {"type": dict}}
        assert restored.tools[0].headers == {"X-API-Key": Secret.from_env_var("A_KEY")}
        assert restored.tools[1].headers is None

    @pytest.mark.parametrize("use_toolset", [False, True])
    def test_agent_round_trip_through_yaml_and_run(self, a2a_server, use_toolset):
        tools: Any = (
            A2AToolset(agents={"travel": a2a_server.url})
            if use_toolset
            else [A2ATool(name="travel", url=a2a_server.url, invocation_timeout=60)]
        )
        agent = make_agent(tools)
        pipeline = Pipeline()
        pipeline.add_component("agent", Agent(chat_generator=ScriptedChatGenerator([]), tools=tools))
        pipeline.get_component("agent").state_schema = agent.state_schema

        restored = Pipeline.loads(pipeline.dumps())

        assert a2a_server.script.received.headers == []
        restored_tools = restored.get_component("agent").tools
        restored_tool = next(iter(restored_tools))
        assert isinstance(restored_tool, A2ATool)
        assert restored_tool.to_dict() == next(iter(tools)).to_dict()
        rerun = make_agent(restored_tools, calls(("travel", {"message": "hi"})))
        assert tool_results(rerun.run(messages=[ChatMessage.from_user("hi")])["messages"]) == ["echo: hi"]


class TestToolset:
    def test_validation(self):
        with pytest.raises(ValueError, match="at least one agent"):
            A2AToolset(agents={})
        with pytest.raises(ValueError, match="not in agents"):
            A2AToolset(agents={"a": "http://127.0.0.1:1"}, headers={"b": {"X": "y"}})
        with pytest.raises(ValueError, match="distinct State keys"):
            A2AToolset(agents={"a-b": "http://127.0.0.1:1", "a_b": "http://127.0.0.1:2"})

    def test_warm_up_loads_all_cards(self, make_server):
        a, b = make_server(), make_server()
        toolset = A2AToolset(agents={"a": a.url, "b": b.url}, eager_connect=True)

        assert all(tool._card is not None for tool in toolset)
        toolset.warm_up()
        asyncio.run(toolset.warm_up_async())
        assert len(a.script.received.headers) == len(b.script.received.headers) == 1

    async def test_warm_up_fetches_cards_concurrently(self, make_server, monkeypatch):
        servers = [make_server(), make_server()]
        toolset = A2AToolset(agents={"a": servers[0].url, "b": servers[1].url})
        both_fetching = asyncio.Barrier(2)
        original_fetch = client.fetch_card

        async def fetch_together(*args: Any, **kwargs: Any) -> AgentCard:
            await asyncio.wait_for(both_fetching.wait(), 5)
            return await original_fetch(*args, **kwargs)

        monkeypatch.setattr(a2a_tool_module, "fetch_card", fetch_together)

        await toolset.warm_up_async()

        assert all(tool._card is not None for tool in toolset)

    def test_input_handler_reaches_every_tool(self):
        toolset = A2AToolset(agents={"a": "http://127.0.0.1:1", "b": "http://127.0.0.1:2"}, input_handler=answer_aisle)

        assert [tool.input_handler for tool in toolset] == [answer_aisle, answer_aisle]


class _RecordingSpan(tracing.Span):
    def __init__(self, tags: list[Any]) -> None:
        self._tags = tags

    def set_tag(self, key: str, value: Any) -> None:
        self._tags.append((key, tracing.utils.coerce_tag_value(value)))


class _RecordingTracer(tracing.Tracer):
    def __init__(self) -> None:
        self.tags: list[Any] = []

    @contextmanager
    def trace(self, operation_name: str, tags: dict[str, Any] | None = None, parent_span: Any = None) -> Iterator[Any]:  # noqa: ARG002
        span = _RecordingSpan(self.tags)
        for key, value in (tags or {}).items():
            span.set_tag(key, value)
        yield span

    def current_span(self) -> Any:
        return None


class TestTracing:
    @pytest.mark.parametrize("use_toolset", [False, True])
    def test_no_header_or_handler_in_spans(self, a2a_server, use_toolset):
        handler = lambda _request, _context: "x"  # noqa: E731
        headers = {"X-API-Key": Secret.from_token("token-value"), "X-Plain": "plain-secret"}
        if use_toolset:
            tools: Any = A2AToolset(
                agents={"travel": a2a_server.url}, headers={"travel": headers}, input_handler=handler
            )
            schema = tools.state_schema()
        else:
            tool = A2ATool(name="travel", url=a2a_server.url, headers=headers, input_handler=handler)
            tools, schema = [tool], tool.state_schema()
        agent = Agent(
            chat_generator=ScriptedChatGenerator(
                [calls(("travel", {"message": "hi"})), ChatMessage.from_assistant("done")]
            ),
            tools=tools,
            state_schema=schema,
        )
        tracer = _RecordingTracer()
        previous_tracer = tracing.tracer.actual_tracer
        previous_content = tracing.tracer.is_content_tracing_enabled
        tracing.enable_tracing(tracer)
        tracing.tracer.is_content_tracing_enabled = True
        try:
            agent.run(messages=[ChatMessage.from_user("hi")])
        finally:
            tracing.tracer.actual_tracer = previous_tracer
            tracing.tracer.is_content_tracing_enabled = previous_content

        tools_tag = next(value for key, value in tracer.tags if key == "haystack.agent.tools")
        assert '"name": "travel"' in tools_tag
        recorded = json.dumps(tracer.tags)
        for leaked in ("token-value", "plain-secret", "X-API-Key", "X-Plain", "headers", "input_handler", "lambda"):
            assert leaked not in recorded
