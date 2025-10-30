"""
Example of a local multi-agent-system consisting of two agents playing ping
pong. To set up a multi-agent-system by hand, the following steps are required:
    1. Specify the environment configuration
    2. Specify the config of all agents
    3. Create the environment and the agents
    4. Run the simulation by calling the run() method of the environment.
"""

import logging

import pingpong_module
from agentlib.core import Environment
from agentlib.utils import MultiProcessingBroker
from agentlib.utils.multi_agent_system import RayMAS
from agentlib.utils.ray_broker import RayBrokerWrapper

logging.basicConfig(level="DEBUG")
logger = logging.getLogger(__name__)


env_config = {"rt": True, "factor": 1}
agent_config1 = {
    "id": "FirstAgent",
    "modules": [
        {"module_id": "Ag1Com", "type": "ray"},
        {
            "module_id": "Ping",
            "type": {"file": pingpong_module.__file__, "class_name": "PingPong"},
            "start": True,
            "initial_wait": 2,
        },
    ],
}
agent_config2 = {
    "id": "SecondAgent",
    "modules": [
        {"module_id": "Ag2Com", "type": "ray"},
        {
            "module_id": "Pong",
            "type": {"file": pingpong_module.__file__, "class_name": "PingPong"},
        },
    ],
}


if __name__ == "__main__":
    import ray
    ray.init()
    broker = RayBrokerWrapper()
    env = Environment(config=env_config)
    mas = RayMAS(
        env=env_config,
        agent_configs=[
            agent_config1,
            agent_config2
        ],
        variable_logging=False,
        broker = broker
    )
    # Simulate
    mas.run(until=5)
    # Load results:
    results = mas.get_results(cleanup=True)
    del broker
    print(results)
