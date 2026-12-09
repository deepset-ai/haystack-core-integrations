# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# Two A2A agents for the examples in this directory, built with the A2A Python SDK. They follow fixed rules, so they
# need no LLM:
#   flights  asks for a seat preference before it books a flight, and answers baggage questions at once
#   hotels   offers a hotel, and asks for approval of the charge before it books one
#
# The examples call `start_agents()`, which serves both agents in a background thread. Each agent prints the messages
# it receives. To serve the agents from a separate process, run this file and pass its URL to an example:
#   pip install a2a-haystack "a2a-sdk[http-server]" uvicorn
#   python examples/common.py
#   python examples/example_tool_direct_call.py http://127.0.0.1:9999

import re
import socket
import threading
import time
from collections.abc import Awaitable, Callable

import uvicorn
from a2a.helpers import new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Part, Task
from starlette.applications import Starlette
from starlette.routing import Mount

HOST = "127.0.0.1"
PORT = 9999

Rules = Callable[[str, Task, bool, TaskUpdater], Awaitable[None]]

BOOKING_WORDS = {"book", "reserve"}


def words_of(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


async def ask(updater: TaskUpdater, question: str) -> None:
    """Pause the task until the client sends an answer."""
    await updater.requires_input(updater.new_agent_message([Part(text=question)]))


async def finish(updater: TaskUpdater, result: str) -> None:
    await updater.add_artifact([Part(text=result)])
    await updater.complete()


async def flights_rules(text: str, task: Task, continued: bool, updater: TaskUpdater) -> None:
    words = words_of(text)
    if continued:
        # The first message of the task is the booking request
        request = task.history[0].parts[0].text
        seat = next((seat for seat in ("window", "aisle") if seat in words), None)
        if seat is None:
            await ask(updater, f"For the request '{request}': please answer window or aisle.")
        else:
            confirmation = f"FL-{task.id[:4].upper()}"
            await finish(updater, f"Booked. Request: '{request}'. Seat: {seat}. Confirmation {confirmation}.")
    elif words & {"baggage", "luggage"} and not words & BOOKING_WORDS:
        await finish(updater, "Every ticket includes one 23 kg checked bag and one cabin bag.")
    else:
        await ask(updater, f"For the request '{text}': window or aisle seat?")


async def hotels_rules(text: str, task: Task, continued: bool, updater: TaskUpdater) -> None:
    answer = text.strip().lower()
    if continued:
        if answer in ("y", "yes"):
            await finish(updater, f"Hotel Roma is booked for 2 nights. Confirmation HT-{task.id[:4].upper()}.")
        elif answer in ("n", "no"):
            await finish(updater, "The charge was not approved, so nothing was booked.")
        else:
            await ask(updater, "Please answer yes or no. Approve the charge of EUR 240 for Hotel Roma?")
    # A question, such as "Which hotel can I book?", is not a booking request
    elif words_of(text) & BOOKING_WORDS and not answer.endswith("?"):
        await ask(updater, "Hotel Roma, 2 nights. Approve the charge of EUR 240? (yes/no)")
    else:
        await finish(updater, "Hotel Roma, city centre, EUR 120 per night. Ask me to book it if you want it.")


class RuleBasedAgent(AgentExecutor):
    """Creates the task for a new request, prints the message, and lets `rules` decide the reply."""

    def __init__(self, name: str, rules: Rules) -> None:
        self.name = name
        self.rules = rules

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        # A message that names a task the agent paused continues it. Any other message starts a new task.
        task = context.current_task
        continued = task is not None
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        text = context.get_user_input()
        print(f"  [{self.name} agent] {'answer to' if continued else 'new'} task {task.id[:8]}: {text}")

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        await self.rules(text, task, continued, updater)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        print(f"  [{self.name} agent] cancelled task {(context.task_id or '')[:8]}")
        await TaskUpdater(event_queue, context.task_id or "", context.context_id or "").cancel()


def agent_app(name: str, rules: Rules, url: str, description: str, skills: dict[str, str]) -> Starlette:
    """Build the ASGI app of one agent: its Agent Card and its JSON-RPC endpoint."""
    card = AgentCard(
        name=f"{name.title()} Agent",
        description=description,
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=url, protocol_version="1.0")],
        skills=[
            AgentSkill(id=skill.lower().replace(" ", "_"), name=skill, description=text, tags=[name])
            for skill, text in skills.items()
        ],
    )
    handler = DefaultRequestHandler(
        agent_executor=RuleBasedAgent(name, rules), task_store=InMemoryTaskStore(), agent_card=card
    )
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, rpc_url="/")])


def build_app(url: str) -> Starlette:
    """Build the server app with one agent under `/flights` and one under `/hotels`."""
    flights = agent_app(
        "flights",
        flights_rules,
        f"{url}/flights/",
        "Books flights and answers baggage questions. Send one request per passenger.",
        {
            "Book a flight": "Books a flight for one passenger. Asks for the seat preference before it confirms.",
            "Baggage rules": "Tells the baggage allowance.",
        },
    )
    hotels = agent_app(
        "hotels",
        hotels_rules,
        f"{url}/hotels/",
        "Finds hotels and books them.",
        {
            "Find a hotel": "Offers a hotel in a city.",
            "Book a hotel": "Books a hotel. Asks for approval of the charge before it confirms.",
        },
    )
    return Starlette(routes=[Mount("/flights", app=flights), Mount("/hotels", app=hotels)])


def start_agents() -> str:
    """Serve both agents in a background thread on a free local port and return their base URL."""
    sock = socket.socket()
    sock.bind((HOST, 0))
    url = f"http://{HOST}:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(build_app(url), log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            msg = "The example agents could not start."
            raise RuntimeError(msg)
        time.sleep(0.01)
    return url


if __name__ == "__main__":
    print(f"Serving the flights and hotels agents at http://{HOST}:{PORT}\n")
    uvicorn.run(build_app(f"http://{HOST}:{PORT}"), host=HOST, port=PORT, log_level="warning")
