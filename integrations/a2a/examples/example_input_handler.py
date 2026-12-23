# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# A person answers the question of a remote A2A agent, through `input_handler`.
#
# Without a handler, a question from the remote agent goes back to the LLM. With a handler, the tool gets the answer
# from it within the same call, and the LLM sees only the final result. Use it for answers that the LLM must not give,
# such as an approval.
#
#   pip install a2a-haystack "a2a-sdk[http-server]" uvicorn
#   export OPENAI_API_KEY=...
#   python examples/example_input_handler.py

import sys
from typing import Any

from common import start_agents
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from haystack_integrations.tools.a2a import A2AInputRequest, A2ATool


def ask_user(request: A2AInputRequest, hook_context: dict[str, Any]) -> str | None:
    """
    Answer a question from the remote agent by asking the person at the terminal.

    `hook_context` is the value passed to `agent.run()`. Returning None cancels the remote task.
    """
    print(f"\n{hook_context.get('user', 'User')}, the hotels agent asks: {request.text}")
    try:
        return input("Your answer (leave empty to cancel): ").strip() or None
    except EOFError:
        return None


def main() -> None:
    # Serves the two example agents of common.py on this machine, unless the URL of a running server is given
    url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else start_agents()

    hotels = A2ATool(name="hotels", url=f"{url}/hotels", input_handler=ask_user)
    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4.1-mini"),
        tools=[hotels],
        system_prompt=(
            "Pass the user's request to the hotels tool as it is. When a request is declined or cancelled, tell the "
            "user and don't retry."
        ),
        state_schema=hotels.state_schema(),
    )

    result = agent.run(
        messages=[ChatMessage.from_user("Book Hotel Roma for two nights.")], hook_context={"user": "Alice"}
    )
    print(f"\nAssistant: {result['last_message'].text}")


if __name__ == "__main__":
    main()
