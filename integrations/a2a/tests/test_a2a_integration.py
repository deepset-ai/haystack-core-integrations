# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests with a real LLM, which has to pass task_id back on its own."""

import os

import pytest
from a2a.types import Part
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from haystack_integrations.tools.a2a import A2ATool

from .a2a_server import agent_message

SYSTEM_PROMPT = (
    "You are an assistant that books travel through the travel_planner tool. The tool takes one booking per call: "
    "when the user asks for several bookings, make a separate tool call for each one. Relay the tool's questions to "
    "the user word for word."
)


async def book_with_seat(turn, updater):
    if not turn.continued:
        await updater.requires_input(agent_message(updater, f"For '{turn.text}': window or aisle seat?"))
        return
    seat = "aisle" if "aisle" in turn.text.lower() else "window"
    await updater.add_artifact([Part(text=f"Booked with a {seat} seat. Confirmation {turn.task_id[:6].upper()}.")])
    await updater.complete()


def conversation(text: str) -> list[ChatMessage]:
    # The system message is sent once here. `Agent(system_prompt=...)` would add it again on every run, because the
    # messages of the first run are passed back to the second.
    return [ChatMessage.from_system(SYSTEM_PROMPT), ChatMessage.from_user(text)]


def make_agent(tool: A2ATool) -> Agent:
    return Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4.1-mini"),
        tools=[tool],
        state_schema=tool.state_schema(),
    )


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
class TestWithLLM:
    def test_question_in_one_run_answer_in_the_next(self, a2a_server):
        a2a_server.script.handler = book_with_seat
        tool = A2ATool(name="travel_planner", url=a2a_server.url)
        agent = make_agent(tool)

        first = agent.run(messages=conversation("Book a flight from SFO to JFK on Dec 3."))
        second = agent.run(
            messages=[*first["messages"], ChatMessage.from_user("Aisle, please.")],
            a2a_travel_planner=first["a2a_travel_planner"],
        )

        turns = a2a_server.script.received.turns
        assert turns[0].continued is False
        assert any(turn.continued and turn.task_id == turns[0].task_id for turn in turns[1:])
        assert second["a2a_travel_planner"]["tasks"] == {}
        assert "aisle" in second["last_message"].text.lower()

    def test_two_requests_in_one_turn_both_answered(self, a2a_server):
        a2a_server.script.handler = book_with_seat
        tool = A2ATool(name="travel_planner", url=a2a_server.url)
        agent = make_agent(tool)

        first = agent.run(
            messages=conversation(
                "Make two separate bookings: a flight SFO to JFK on Dec 3, and a train from NYC to Boston on Dec 5."
            )
        )
        waiting = first["a2a_travel_planner"]["tasks"]
        assert len(waiting) == 2
        second = agent.run(
            messages=[*first["messages"], ChatMessage.from_user("Aisle for the flight, window for the train.")],
            a2a_travel_planner=first["a2a_travel_planner"],
        )

        answered = {turn.task_id for turn in a2a_server.script.received.turns if turn.continued}
        assert answered == set(waiting)
        assert second["a2a_travel_planner"]["tasks"] == {}
