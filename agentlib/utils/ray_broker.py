import asyncio
import collections
from typing import Union

from agentlib import AgentVariable
from agentlib.modules.communicator.communicator import Communicator
from agentlib.utils.broker import Broker

try:
    import ray
    @ray.remote
    class RayBroker:
        def __init__(self):
            # authoritative unread counts per actor
            self.backlog: dict[str, int] = {}
            # global queue of messages
            self.queue: collections.deque[AgentVariable] = collections.deque()
            # per-actor locks used as single-consumer permits
            self.events: dict[str, asyncio.Lock] = {}

        def register(self, actor_id: str):
            if actor_id in self.backlog:
                raise ValueError(f"Actor id {actor_id} is already registered.")
            # new actor should consume all messages in the global queue
            self.backlog[actor_id] = len(self.queue)
            self.events[actor_id] = asyncio.Lock()

        @staticmethod
        async def _lock(lock: asyncio.Lock):
            await lock.acquire()

        def deregister(self, actor_id: str):
            if actor_id not in self.backlog:
                raise ValueError(f"Actor id {actor_id} is not registered.")
            del self.backlog[actor_id]
            # release waiting recv calls
            if self.events[actor_id].locked():
                self.events[actor_id].release()
            del self.events[actor_id]

        def deregister_all(self):
            for actor_id in list(self.backlog.keys()):
                self.deregister(actor_id)

        def get_registered_clients(self):
            return list(self.backlog.keys())

        def send(self, msg: Union[AgentVariable, str]):
            if len(self.backlog) == 0:
                # no registered clients, nowhere to send to
                return

            # drop messages that every registered client has already consumed
            fully_read_messages = len(self.queue) - max(self.backlog.values(), default=0)
            for _ in range(fully_read_messages):
                self.queue.popleft()

            # append new message
            self.queue.append(msg)

            # increment per-actor backlog and release one waiting consumer only
            for actor_id, lock in self.events.items():
                self.backlog[actor_id] += 1
                if self.backlog[actor_id] == 1 and lock.locked():
                    lock.release()

        def _consume(self, actor_id: str, lock: asyncio.Lock) -> Union[AgentVariable, str]:
            """
            Must be called only after the caller has successfully acquired the actor's lock and there is subsequently a
            message to consume.
            """
            if actor_id not in self.backlog:
                # release so other recv calls can proceed also raising this error
                lock.release()
                raise EOFError(f"Invalid or unregistered actor id: {actor_id}")
            # consume oldest unread message
            content = self.queue[-self.backlog[actor_id]]
            self.backlog[actor_id] -= 1

            # If there are still unread messages after this consume,
            # release the lock to permit the next consumer to proceed.
            if self.backlog[actor_id] > 0 and self.events[actor_id].locked():
                # Hand-off to next recv call
                self.events[actor_id].release()
            return content

        async def recv(self, actor_id: str) -> Union[AgentVariable, str]:
            lock = self.events.get(actor_id)
            if lock is None:
                raise EOFError(f"Invalid or unregistered actor id: {actor_id}")
            # wait for the permit to consume a message
            # keep waiting until backlog > 0, since register creates an unlocked lock
            while True:
                await lock.acquire()
                if self.backlog.get(actor_id) != 0:
                    break
            return self._consume(actor_id, lock)

    class RayBrokerWrapper(Broker):
        def __init__(self):
            self.ray_broker = RayBroker.remote()

        def register_client(self, client: Communicator):
            ray.get(self.ray_broker.register.remote(client.agent.id))

        def delete_client(self, client: Communicator):
            ray.get(self.ray_broker.deregister.remote(client.agent.id))

        def delete_all_clients(self):
            ray.get(self.ray_broker.deregister_all.remote())

        def __del__(self):
            """Terminate the Ray broker by deregistering all clients."""
            self.delete_all_clients()
            ray.get(ray.kill(self.ray_broker))

        def __repr__(self):
            """Overwrite build-in function."""
            clients = ray.get(self.ray_broker.get_registered_clients.remote())
            return f"{self.__class__.__name__} around {self.ray_broker} with registered agents: {clients}"

except ModuleNotFoundError:
    RayBroker = None