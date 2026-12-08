# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# Questions from a remote A2A agent, answered by the LLM in a later run.
#
# Run 1: the LLM calls the same remote agent twice, in one step when the model chooses to. Each call starts its own
# remote task, and the agent pauses both to ask a question.
# Run 2: the LLM answers one question with its task_id and starts a new request in the same step.
#
#   pip install a2a-haystack "a2a-sdk[http-server]" uvicorn
#   export OPENAI_API_KEY=...
#   python examples/example_remote_agent_questions.py

import sys
import textwrap

from common import start_agents
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from haystack_integrations.tools.a2a import A2ATool

SYSTEM_PROMPT = (
    "You book flights with the flights tool. The tool takes one booking per call: for several bookings, make all "
    "the calls in the same step. When the tool asks a question, pass the question on to the user and don't guess "
    "the answer."
)


def show(result: dict, skip: int) -> None:
    for message in result["messages"][skip:]:
        if message.tool_calls:
            print(f"\nThe LLM made {len(message.tool_calls)} tool call(s) in one step:")
            for call in message.tool_calls:
                print(f"  flights({', '.join(f'{name}={value!r}' for name, value in call.arguments.items())})")
        for tool_result in message.tool_call_results:
            print(f"\nResult of flights:\n{textwrap.indent(str(tool_result.result), '  ')}")
    print(f"\nAssistant: {result['last_message'].text}")


def main() -> None:
    # Serves the two example agents of common.py on this machine, unless the URL of a running server is given
    url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else start_agents()

    flights = A2ATool(name="flights", url=f"{url}/flights")
    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4.1-mini"),
        tools=[flights],
        state_schema=flights.state_schema(),
    )

    # The system message is sent once here. `Agent(system_prompt=...)` would add it again in the second run.
    messages = [
        ChatMessage.from_system(SYSTEM_PROMPT),
        ChatMessage.from_user("Make two separate flight bookings to Rome, one for Alice and one for Bob."),
    ]
    print("Run 1: two bookings")
    first = agent.run(messages=messages)
    show(first, skip=len(messages))

    # The tool keeps the tasks that wait for an answer in the Agent's State, under the key `a2a_flights`
    state = first.get("a2a_flights", {})
    print("\nWaiting tasks in State:")
    for task_id, task in state.get("tasks", {}).items():
        print(f"  {task_id}: {task['question']}")

    # Pass the State value back with the messages, so that the tool can continue the waiting tasks
    messages = [*first["messages"], ChatMessage.from_user("Alice wants an aisle seat. What is the baggage allowance?")]
    print("\nRun 2: one answer and a new question")
    second = agent.run(messages=messages, a2a_flights=state)
    show(second, skip=len(messages))


if __name__ == "__main__":
    main()
