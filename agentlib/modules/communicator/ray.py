import threading

from pydantic import Field

from agentlib.core.datamodels import AgentVariable
from agentlib.modules.communicator.communicator import (
    Communicator,
    CommunicationDict, CommunicatorConfig,
)
from agentlib.utils.ray_broker import RayBroker


class RayCommunicatorConfig(CommunicatorConfig):
    parse_json: bool = Field(
        title="Indicate whether variables are converted to json before sending. "
        "Increasing computing time but makes MAS more close to later stages"
        "which use MQTT or similar.",
        default=False,
    )

try:
    import ray
    class RayCommunicator(Communicator):
        """
        This communicator implements the communication between agents via a
        central process broker.
        """

        config: RayCommunicatorConfig
        ray_broker: RayBroker

        def ray_register(self, ray_broker: RayBroker):
            """Register the communicator with the Ray broker."""
            self.ray_broker = ray_broker
            ray.get(self.ray_broker.register.remote(self.agent.id))

        def process(self):
            """Only start the loop once the env is running."""
            _thread = threading.Thread(
                target=self._message_handler, name=str(self.source), daemon=True
            )
            _thread.start()
            self.agent.register_thread(thread=_thread)
            yield self.env.event()

        def _message_handler(self):
            """Reads messages that were put in the message queue."""
            if self.ray_broker is None:
                raise ValueError("Ray broker not set. Call ray_register first.")
            while True:
                try:
                    content = ray.get(self.ray_broker.recv.remote(self.agent.id)) # blocking call
                except ray.exceptions.RayTaskError as e:
                    if isinstance(e.as_instanceof_cause(), EOFError):
                        break
                    raise

                if isinstance(content, str) and self.config.parse_json:
                    content = AgentVariable.from_json(content)
                elif not isinstance(content, AgentVariable):
                    raise TypeError(f"Unexpected content type: {type(content)}")

                self.logger.debug(f"Received variable {content.name}.")
                self.agent.data_broker.send_variable(content)

        def _send(self, payload: CommunicationDict):
            """Sends a variable to the Broker."""
            if self.ray_broker is None:
                raise ValueError("Ray broker not set. Call ray_register first.")
            if self.config.parse_json:
                payload = self.to_json(payload)
            else:
                payload["name"] = payload["alias"]
                payload = AgentVariable(**payload)
            self.ray_broker.send.remote(payload)

        def terminate(self):
            # Terminating is important when running multiple
            # simulations/environments, otherwise the broker will keep spamming all
            # agents from the previous simulation, potentially filling their queues.
            ray.get(self.ray_broker.deregister.remote(self.agent.id))
            super().terminate()

except ImportError:
    RayCommunicator = None
