# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""Agent-level tests: several tool calls in one step, routing by task_id, and State across runs."""

import asyncio
import json
import re
import threading
from typing import Any

import pytest
from a2a.types import Message, Part, Role, StreamResponse, Task, TaskState, TaskStatus
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.tools import Tool

from haystack_integrations.tools.a2a import A2AInputRequest, A2ATool, A2AToolset
from haystack_integrations.tools.a2a import a2a_tool as a2a_tool_module

from .a2a_server import agent_message
from .conftest import calls, make_agent, run_agent, tool_results


async def ask_once(turn, updater):
    """Ask on a new task, complete with the answer."""
    if not turn.continued:
        await updater.requires_input(agent_message(updater, f"{turn.text}: window or aisle?"))
        return
    await updater.add_artifact([Part(text=f"booked with {turn.text}")])
    await updater.complete()


async def ask_if_book(turn, updater):
    """Ask only for messages starting with "book"; complete everything else at once."""
    if turn.text.startswith("book") and not turn.continued:
        await updater.requires_input(agent_message(updater, f"{turn.text}: window or aisle?"))
        return
    await updater.add_artifact([Part(text=f"done: {turn.text}")])
    await updater.complete()


def answer_aisle(_request: A2AInputRequest, _context: dict[str, Any]) -> str:
    return "aisle"


class TestSeveralCallsInOneStep:
    async def test_second_new_request_is_not_sent_to_the_paused_task(self, a2a_server, use_async):
        a2a_server.script.handler = ask_if_book
        tool = A2ATool(name="travel", url=a2a_server.url)
        agent = make_agent([tool], calls(("travel", {"message": "book flight"}), ("travel", {"message": "weather"})))

        result = await run_agent(agent, use_async=use_async)

        turns = a2a_server.script.received.turns
        assert [(t.text, t.continued) for t in turns] == [("book flight", False), ("weather", False)]
        assert turns[0].task_id != turns[1].task_id
        results = tool_results(result["messages"])
        assert results[0] == (
            "book flight: window or aisle?\n\n(travel is waiting for this answer. To answer, call travel again with "
            f'task_id "{turns[0].task_id}".)'
        )
        assert results[1] == (
            f'done: weather\n\n(Waiting for an answer: task_id "{turns[0].task_id}" asked '
            '"book flight: window or aisle?".)'
        )
        assert list(result["a2a_travel"]["tasks"]) == [turns[0].task_id]

    async def test_two_paused_tasks_are_answered_in_one_later_step(self, a2a_server, use_async):
        a2a_server.script.handler = ask_once
        tool = A2ATool(name="travel", url=a2a_server.url)
        first = await run_agent(
            make_agent([tool], calls(("travel", {"message": "flight"}), ("travel", {"message": "train"}))),
            use_async=use_async,
        )
        flight_id, train_id = (t.task_id for t in a2a_server.script.received.turns)
        assert list(first["a2a_travel"]["tasks"]) == [flight_id, train_id]

        second = await run_agent(
            make_agent(
                [tool],
                calls(
                    ("travel", {"message": "aisle", "task_id": train_id}),
                    ("travel", {"message": "window", "task_id": flight_id}),
                ),
            ),
            use_async=use_async,
            messages=[*first["messages"], ChatMessage.from_user("aisle for the train, window for the flight")],
            a2a_travel=first["a2a_travel"],
        )

        answers = [(t.text, t.task_id, t.continued) for t in a2a_server.script.received.turns[2:]]
        assert answers == [("aisle", train_id, True), ("window", flight_id, True)]
        assert second["a2a_travel"]["tasks"] == {}
        new_results = tool_results(second["messages"][len(first["messages"]) :])
        assert new_results[0] == (
            f'booked with aisle\n\n(Waiting for an answer: task_id "{flight_id}" asked "flight: window or aisle?".)'
        )
        assert new_results[1] == "booked with window"

    async def test_answer_and_new_request_in_one_step(self, a2a_server, use_async):
        a2a_server.script.handler = ask_if_book
        tool = A2ATool(name="travel", url=a2a_server.url)
        first = await run_agent(make_agent([tool], calls(("travel", {"message": "book flight"}))), use_async=use_async)
        flight_id = a2a_server.script.received.turns[0].task_id

        second = await run_agent(
            make_agent(
                [tool],
                calls(("travel", {"message": "aisle", "task_id": flight_id}), ("travel", {"message": "hotels?"})),
            ),
            use_async=use_async,
            messages=first["messages"],
            a2a_travel=first["a2a_travel"],
        )

        turns = a2a_server.script.received.turns[1:]
        assert [(t.text, t.continued, t.task_id == flight_id) for t in turns] == [
            ("aisle", True, True),
            ("hotels?", False, False),
        ]
        assert second["a2a_travel"]["tasks"] == {}

    async def test_calls_to_the_same_agent_run_one_after_another_in_the_same_context(self, a2a_server, use_async):
        gate = a2a_server.script.gate()

        async def first_waits(turn, updater):
            if turn.text == "first":
                await gate.wait()
            await updater.add_artifact([Part(text=turn.text)])
            await updater.complete()

        a2a_server.script.handler = first_waits
        tool = A2ATool(name="travel", url=a2a_server.url)
        agent = make_agent([tool], calls(("travel", {"message": "first"}), ("travel", {"message": "second"})))
        run = asyncio.create_task(run_agent(agent, use_async=use_async))
        await gate.reached_async()
        # If the second call ran in parallel, it would reach the server while the first one is held here
        await asyncio.sleep(0.3)
        assert a2a_server.script.received.texts() == ["first"]
        gate.open()

        result = await run

        turns = a2a_server.script.received.turns
        assert [t.text for t in turns] == ["first", "second"]
        assert turns[0].context_id == turns[1].context_id == result["a2a_travel"]["context_id"]

    async def test_calls_to_different_agents_overlap(self, make_server, use_async):
        servers = [make_server(), make_server()]
        both_running = threading.Barrier(2, timeout=10)

        async def wait_for_other(_turn, updater):
            await asyncio.to_thread(both_running.wait)
            await updater.add_artifact([Part(text="ok")])
            await updater.complete()

        for server in servers:
            server.script.handler = wait_for_other
        toolset = A2AToolset(agents={"a": servers[0].url, "b": servers[1].url})

        result = await run_agent(
            make_agent(toolset, calls(("a", {"message": "x"}), ("b", {"message": "y"}))), use_async=use_async
        )

        assert tool_results(result["messages"]) == ["ok", "ok"]
        assert result["a2a_a"]["context_id"]
        assert result["a2a_b"]["context_id"]

    async def test_a2a_call_and_ordinary_tool_overlap(self, a2a_server, use_async):
        both_running = threading.Barrier(2, timeout=10)

        async def wait_for_tool(_turn, updater):
            await asyncio.to_thread(both_running.wait)
            await updater.add_artifact([Part(text="remote ok")])
            await updater.complete()

        def local(city: str) -> str:
            both_running.wait()
            return f"sunny in {city}"

        a2a_server.script.handler = wait_for_tool
        weather = Tool(
            name="weather",
            description="Weather",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}},
            function=local,
        )
        travel = A2ATool(name="travel", url=a2a_server.url)

        result = await run_agent(
            make_agent([travel, weather], calls(("travel", {"message": "x"}), ("weather", {"city": "Rome"}))),
            use_async=use_async,
        )

        assert tool_results(result["messages"]) == ["remote ok", "sunny in Rome"]

    async def test_agent_a_b_a_keeps_order_and_routing(self, make_server, use_async):
        a, b = make_server(), make_server()
        a.script.handler = b.script.handler = ask_if_book
        toolset = A2AToolset(agents={"a": a.url, "b": b.url})

        result = await run_agent(
            make_agent(
                toolset, calls(("a", {"message": "book 1"}), ("b", {"message": "info"}), ("a", {"message": "info 2"}))
            ),
            use_async=use_async,
        )

        assert a.script.received.texts() == ["book 1", "info 2"]
        assert b.script.received.texts() == ["info"]
        results = tool_results(result["messages"])
        assert "book 1: window or aisle?" in results[0]
        assert results[1] == "done: info"
        assert results[2].startswith("done: info 2")
        assert len(result["a2a_a"]["tasks"]) == 1
        assert result["a2a_b"]["tasks"] == {}

    async def test_concurrent_runs_sharing_one_tool_keep_their_own_state(self, a2a_server):
        both_asked = threading.Barrier(2, timeout=10)

        async def ask_together(turn, updater):
            await asyncio.to_thread(both_asked.wait)
            await updater.requires_input(agent_message(updater, f"{turn.text}?"))

        a2a_server.script.handler = ask_together
        tool = A2ATool(name="travel", url=a2a_server.url)

        first, second = await asyncio.gather(
            *(
                make_agent([tool], calls(("travel", {"message": m}))).run_async(messages=[ChatMessage.from_user(m)])
                for m in ("one", "two")
            )
        )

        assert [t["question"] for t in first["a2a_travel"]["tasks"].values()] == ["one?"]
        assert [t["question"] for t in second["a2a_travel"]["tasks"].values()] == ["two?"]
        assert first["a2a_travel"]["context_id"] != second["a2a_travel"]["context_id"]


class TestRouting:
    @pytest.mark.parametrize("task_id", ["unknown", "other-agents-task", ["t1"], 0, False, [], {}])
    async def test_unknown_task_id_is_not_sent(self, a2a_server, use_async, task_id):
        tool = A2ATool(name="travel", url=a2a_server.url)
        state = {"context_id": "ctx", "tasks": {"t1": {"context_id": "ctx", "question": "Window?"}}}

        result = await run_agent(
            make_agent([tool], calls(("travel", {"message": "aisle", "task_id": task_id}))),
            use_async=use_async,
            a2a_travel=state,
        )

        assert a2a_server.script.received.turns == []
        assert tool_results(result["messages"])[0] == (
            f"No request with task_id {json.dumps(task_id)} is waiting for an answer, so the message was not sent. "
            'To start a new request, omit task_id.\n\n(Waiting for an answer: task_id "t1" asked "Window?".)'
        )
        assert result["a2a_travel"] == state

    async def test_state_argument_from_the_llm_is_ignored_with_an_input_handler(self, a2a_server, use_async):
        tool = A2ATool(name="travel", url=a2a_server.url, input_handler=answer_aisle)
        state = {"context_id": "ctx", "tasks": {"t1": {"context_id": "ctx", "question": "Window?"}}}
        forged = {"context_id": "other", "tasks": {"forged": {"context_id": "other", "question": "?"}}}

        result = await run_agent(
            make_agent([tool], calls(("travel", {"message": "aisle", "task_id": "forged", "a2a_state": forged}))),
            use_async=use_async,
            a2a_travel=state,
        )

        assert a2a_server.script.received.turns == []
        assert tool_results(result["messages"])[0].startswith('No request with task_id "forged" is waiting')
        assert result["a2a_travel"] == state

    async def test_task_id_when_nothing_waits_asks_for_the_full_request(self, a2a_server, use_async):
        tool = A2ATool(name="travel", url=a2a_server.url)

        result = await run_agent(
            make_agent([tool], calls(("travel", {"message": "aisle", "task_id": "t1"}))), use_async=use_async
        )

        assert a2a_server.script.received.turns == []
        assert tool_results(result["messages"])[0].endswith("Send the full request again without task_id.")

    @pytest.mark.parametrize("task_id", [None, ""])
    async def test_empty_task_id_starts_a_new_request(self, a2a_server, task_id):
        tool = A2ATool(name="travel", url=a2a_server.url)

        result = await tool.invoke_async(message="hi", task_id=task_id)

        assert result["reply"] == "echo: hi"
        assert a2a_server.script.received.turns[0].continued is False

    async def test_answer_without_task_id_starts_a_new_request_and_reminds(self, a2a_server, use_async):
        a2a_server.script.handler = ask_if_book
        tool = A2ATool(name="travel", url=a2a_server.url)
        first = await run_agent(make_agent([tool], calls(("travel", {"message": "book flight"}))), use_async=use_async)
        flight_id = a2a_server.script.received.turns[0].task_id

        second = await run_agent(
            make_agent([tool], calls(("travel", {"message": "aisle"}))),
            use_async=use_async,
            messages=first["messages"],
            a2a_travel=first["a2a_travel"],
        )

        assert a2a_server.script.received.turns[1].continued is False
        reply = tool_results(second["messages"][len(first["messages"]) :])[0]
        assert reply == (
            f'done: aisle\n\n(Waiting for an answer: task_id "{flight_id}" asked "book flight: window or aisle?".)'
        )
        assert list(second["a2a_travel"]["tasks"]) == [flight_id]

    async def test_paused_task_is_answered_in_a_later_step_of_the_same_run(self, a2a_server, use_async):
        a2a_server.script.handler = ask_once
        tool = A2ATool(name="travel", url=a2a_server.url)

        def answer_the_question(messages: list[ChatMessage]) -> ChatMessage:
            # As an LLM does, take the task_id from the tool result that carries the question
            task_id = re.search(r'task_id "([^"]+)"', tool_results(messages)[-1]).group(1)
            return calls(("travel", {"message": "aisle", "task_id": task_id}))

        result = await run_agent(
            make_agent([tool], calls(("travel", {"message": "flight"})), answer_the_question), use_async=use_async
        )

        question, answer = a2a_server.script.received.turns
        assert (answer.text, answer.continued, answer.task_id) == ("aisle", True, question.task_id)
        assert tool_results(result["messages"])[1] == "booked with aisle"
        assert result["a2a_travel"] == {"context_id": question.context_id, "tasks": {}}

    @pytest.mark.parametrize("with_messages", [True, False])
    async def test_continue_across_runs_with_state_passed_back(self, a2a_server, use_async, with_messages):
        a2a_server.script.handler = ask_once
        tool = A2ATool(name="travel", url=a2a_server.url)
        first = await run_agent(make_agent([tool], calls(("travel", {"message": "flight"}))), use_async=use_async)
        task_id = next(iter(first["a2a_travel"]["tasks"]))

        # The State alone is enough to continue: the messages of the first run are optional
        second = await run_agent(
            make_agent([tool], calls(("travel", {"message": "aisle", "task_id": task_id}))),
            use_async=use_async,
            messages=[*first["messages"], ChatMessage.from_user("aisle")] if with_messages else [],
            a2a_travel=first["a2a_travel"],
        )

        assert tool_results(second["messages"])[-1] == "booked with aisle"
        assert second["a2a_travel"] == {"context_id": first["a2a_travel"]["context_id"], "tasks": {}}
        answer = a2a_server.script.received.turns[1]
        assert answer.task_id == task_id
        assert answer.context_id == first["a2a_travel"]["context_id"]

    async def test_new_request_in_a_later_run_reuses_the_context(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url)
        first = await tool.invoke_async(message="one")
        await tool.invoke_async(message="two", a2a_state=first["a2a_state"])

        first_turn, second_turn = a2a_server.script.received.turns
        assert first_turn.context_id == second_turn.context_id
        assert first_turn.task_id != second_turn.task_id

    async def test_context_id_changed_by_the_remote_agent_is_stored(self, a2a_server, monkeypatch):
        question = Message(message_id="m1", role=Role.ROLE_AGENT, parts=[Part(text="Window or aisle?")])
        status = TaskStatus(state=TaskState.TASK_STATE_INPUT_REQUIRED, message=question)
        original_create = a2a_tool_module.create_session
        sent = []

        def create_session(*args, **kwargs):
            session = original_create(*args, **kwargs)

            async def moved_to_another_context(request, *, context=None):  # noqa: ARG001
                sent.append(request.message.context_id)
                yield StreamResponse(task=Task(id="t1", context_id="ctx-new", status=status))

            session._client.send_message = moved_to_another_context
            return session

        monkeypatch.setattr(a2a_tool_module, "create_session", create_session)
        tool = A2ATool(name="travel", url=a2a_server.url)

        result = await tool.invoke_async(message="flight", a2a_state={"context_id": "ctx-old", "tasks": {}})

        assert sent == ["ctx-old"]
        assert result["a2a_state"] == {
            "context_id": "ctx-new",
            "tasks": {"t1": {"context_id": "ctx-new", "question": "Window or aisle?"}},
        }

    async def test_run_without_state_rejects_an_old_task_id(self, a2a_server, use_async):
        a2a_server.script.handler = ask_once
        tool = A2ATool(name="travel", url=a2a_server.url)
        first = await run_agent(make_agent([tool], calls(("travel", {"message": "flight"}))), use_async=use_async)
        task_id = next(iter(first["a2a_travel"]["tasks"]))

        second = await run_agent(
            make_agent([tool], calls(("travel", {"message": "aisle", "task_id": task_id}))),
            use_async=use_async,
            messages=first["messages"],
        )

        assert len(a2a_server.script.received.turns) == 1
        assert "Send the full request again" in tool_results(second["messages"])[-1]

    async def test_task_finished_remotely_is_dropped_from_state(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url)
        done = await tool.invoke_async(message="hi")
        finished_id = a2a_server.script.received.turns[0].task_id
        context_id = done["a2a_state"]["context_id"]
        stale = {
            "context_id": context_id,
            "tasks": {
                finished_id: {"context_id": context_id, "question": "?"},
                "other": {"context_id": context_id, "question": "other?"},
            },
        }

        result = await tool.invoke_async(message="aisle", task_id=finished_id, a2a_state=stale)

        assert f'The request with task_id "{finished_id}" is no longer open' in result["reply"]
        assert list(result["a2a_state"]["tasks"]) == ["other"]
        assert a2a_server.script.received.cancels == []

    async def test_task_unknown_to_the_server_is_dropped_from_state(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url)
        state = {"context_id": None, "tasks": {"gone": {"context_id": None, "question": "?"}}}

        result = await tool.invoke_async(message="aisle", task_id="gone", a2a_state=state)

        assert "is no longer open" in result["reply"]
        assert result["a2a_state"]["tasks"] == {}
        assert a2a_server.script.received.cancels == []

    @pytest.mark.parametrize(
        "state",
        [
            "garbage",
            42,
            {"context_id": 5, "tasks": ["x"]},
            {"tasks": {"t": "not a dict", 3: {}, "": {"question": "?"}}},
        ],
    )
    async def test_malformed_state_is_treated_as_empty(self, a2a_server, state):
        tool = A2ATool(name="travel", url=a2a_server.url)

        result = await tool.invoke_async(message="hi", a2a_state=state)

        assert result["reply"] == "echo: hi"
        assert result["a2a_state"]["tasks"] == {}

    async def test_task_entry_with_values_of_the_wrong_type_is_still_usable(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url)
        state = {"context_id": "ctx", "tasks": {"t1": {"context_id": 5, "question": ["Window?"]}}}

        new_request = await tool.invoke_async(message="hi", a2a_state=state)
        answer = await tool.invoke_async(message="aisle", task_id="t1", a2a_state=state)

        assert new_request["reply"] == 'echo: hi\n\n(Waiting for an answer: task_id "t1" asked "a question".)'
        assert new_request["a2a_state"]["tasks"] == {"t1": {"context_id": None, "question": None}}
        # The message reaches the server, which doesn't know the task
        assert "is no longer open" in answer["reply"]

    async def test_missing_state_schema_entry_fails_with_a_clear_error(self, a2a_server):
        tool = A2ATool(name="travel", url=a2a_server.url)
        agent = make_agent([tool], calls(("travel", {"message": "hi"})))
        agent = Agent(chat_generator=agent.chat_generator, tools=[tool])

        with pytest.raises(RuntimeError, match="Key 'a2a_travel' not found in schema"):
            await agent.run_async(messages=[ChatMessage.from_user("hi")])
