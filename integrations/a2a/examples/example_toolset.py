# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# A Haystack Agent that uses several remote A2A agents through `A2AToolset`.
#
#   pip install a2a-haystack "a2a-sdk[http-server]" uvicorn
#   export OPENAI_API_KEY=...
#   python examples/example_toolset.py

import sys

from common import start_agents
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from haystack_integrations.tools.a2a import A2AToolset


def main() -> None:
    # Serves the two example agents of common.py on this machine, unless the URL of a running server is given
    url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else start_agents()

    # The toolset creates one tool per remote agent, named by the key. Headers are set per agent, so a credential is
    # sent only to its own agent. With `Secret` from `haystack.utils`:
    #   headers={"flights": {"X-API-Key": Secret.from_env_var("FLIGHTS_API_KEY")}}
    remote = A2AToolset(agents={"flights": f"{url}/flights", "hotels": f"{url}/hotels"})
    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4.1-mini"),
        tools=remote,
        system_prompt="Use the flights and hotels tools to answer the user.",
        # One State key per remote agent
        state_schema=remote.state_schema(),
    )

    question = "What is the baggage allowance on a flight to Rome, and which hotel do you suggest there?"
    result = agent.run(messages=[ChatMessage.from_user(question)])

    for message in result["messages"]:
        for call in message.tool_calls:
            arguments = ", ".join(f"{name}={value!r}" for name, value in call.arguments.items())
            print(f"The LLM called {call.tool_name}({arguments})")
    print(f"\nAssistant: {result['last_message'].text}")


if __name__ == "__main__":
    main()
