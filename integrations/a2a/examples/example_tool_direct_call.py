# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# A remote A2A agent as a Haystack tool, called directly without an LLM.
#
#   pip install a2a-haystack "a2a-sdk[http-server]" uvicorn
#   python examples/example_tool_direct_call.py

import sys

from common import start_agents

from haystack_integrations.tools.a2a import A2ATool


def main() -> None:
    # Serves the two example agents of common.py on this machine, unless the URL of a running server is given
    url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else start_agents()

    flights = A2ATool(name="flights", url=f"{url}/flights")

    # warm_up() loads the Agent Card. Without a `description`, the tool takes its description from the card.
    flights.warm_up()
    print(f"Tool description, as the LLM sees it:\n{flights.description}\n")

    result = flights.invoke(message="What is the baggage allowance?")
    print(f"Reply: {result['reply']}")


if __name__ == "__main__":
    main()
