
import random


# ==========================================
# 1. Intelligent Traffic Agent
# ==========================================

class TrafficAgent:

    def __init__(self, name, road):
        self.name = name
        self.road = road
        self.queue_length = 0
        self.waiting_time = 0

    def perceive(self, queue_length, waiting_time):
        """Observe the current traffic conditions."""

        self.queue_length = queue_length
        self.waiting_time = waiting_time

    def calculate_pressure(self):
        """Calculate traffic pressure."""

        pressure = (
            self.queue_length
            + (self.waiting_time * 1.5)
        )

        return pressure

    def make_decision(self):
        """Request priority or yield based on traffic pressure."""

        pressure = self.calculate_pressure()

        if pressure >= 5:
            return "REQUEST_GREEN"

        return "YIELD"


# ==========================================
# 2. Traffic Environment
# ==========================================

class TrafficEnvironment:

    def __init__(self):

        self.roads = {
            "A": {"queue": 0, "waiting": 0},
            "B": {"queue": 0, "waiting": 0}
        }

        self.agents = {
            "A": TrafficAgent("Agent A", "A"),
            "B": TrafficAgent("Agent B", "B")
        }

        self.current_green = "A"
        self.total_steps = 0

    def generate_vehicles(self):
        """Simulate new arriving vehicles."""

        for road in self.roads:

            arrivals = random.randint(0, 3)

            self.roads[road]["queue"] += arrivals

    def update_agents(self):
        """Send traffic information to each agent."""

        for road, agent in self.agents.items():

            traffic = self.roads[road]

            agent.perceive(
                traffic["queue"],
                traffic["waiting"]
            )

    def select_traffic_signal(self):
        """Select the road with higher traffic pressure."""

        pressures = {}

        for road, agent in self.agents.items():

            pressures[road] = agent.calculate_pressure()

        if pressures["A"] > pressures["B"]:

            self.current_green = "A"

        elif pressures["B"] > pressures["A"]:

            self.current_green = "B"

        else:

            # Alternate roads when pressure is equal
            self.current_green = (
                "B" if self.current_green == "A" else "A"
            )

    def update_traffic(self):
        """Move vehicles and update waiting indicators."""

        for road in self.roads:

            traffic = self.roads[road]

            if road == self.current_green:

                passed = min(traffic["queue"], 3)

                traffic["queue"] -= passed

                traffic["waiting"] = max(
                    0,
                    traffic["waiting"] - 1
                )

            else:

                if traffic["queue"] > 0:

                    traffic["waiting"] += 1

    def step(self):
        """Execute one simulation step."""

        self.generate_vehicles()

        self.update_agents()

        self.select_traffic_signal()

        self.update_traffic()

        self.total_steps += 1

        print(f"\nStep {self.total_steps}")

        print(f"Green Light: Road {self.current_green}")

        for road, traffic in self.roads.items():

            print(
                f"Road {road}: "
                f"Queue = {traffic['queue']}, "
                f"Waiting = {traffic['waiting']}"
            )
