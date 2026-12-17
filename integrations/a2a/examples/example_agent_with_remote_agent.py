# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# A Haystack Agent that uses a remote A2A agent as a tool.
#
#   pip install a2a-haystack "a2a-sdk[http-server]" uvicorn
#   export OPENAI_API_KEY=...
#   python examples/example_agent_with_remote_agent.py

import sys

from common import start_agents
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from haystack_integrations.tools.a2a import A2ATool


def main() -> None:
    # Serves the two example agents of common.py on this machine, unless the URL of a running server is given
    url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else start_agents()

    flights = A2ATool(name="flights", url=f"{url}/flights")
    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4.1-mini"),
        tools=[flights],
        system_prompt="Use the flights tool to answer the user.",
        # The tool keeps its remote conversation in the Agent's State, under its own key
        state_schema=flights.state_schema(),
    )

    result = agent.run(messages=[ChatMessage.from_user("What is the baggage allowance on my flight?")])
    print(f"\nAssistant: {result['last_message'].text}")


if __name__ == "__main__":
    main()
