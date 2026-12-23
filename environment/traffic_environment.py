
import random

from game_theory.pure_nash import find_pure_nash_equilibria


# ==========================================
# 1. Game Theory Configuration
# ==========================================

ACTIONS = {
    "A": ("Go", "Yield"),
    "B": ("Go", "Yield")
}

# Payoff order: (Road A payoff, Road B payoff)
PAYOFFS = {
    ("Go", "Go"): (-10, -10),
    ("Go", "Yield"): (4, 1),
    ("Yield", "Go"): (1, 4),
    ("Yield", "Yield"): (0, 0)
}


# ==========================================
# 2. Intelligent Traffic Agent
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

        return (
            self.queue_length
            + (self.waiting_time * 1.5)
        )

    def make_decision(self):
        """Request priority or yield based on traffic pressure."""

        pressure = self.calculate_pressure()

        if pressure >= 5:
            return "REQUEST_GREEN"

        return "YIELD"


# ==========================================
# 3. Traffic Environment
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

        # Calculate PNE once because the payoff matrix is fixed.
        self.pne_equilibria = find_pure_nash_equilibria(
            ACTIONS,
            PAYOFFS
        )

    # ======================================
    # 4. Vehicle Generation
    # ======================================

    def generate_vehicles(self):
        """Simulate new arriving vehicles."""

        for road in self.roads:

            arrivals = random.randint(0, 3)

            self.roads[road]["queue"] += arrivals

    # ======================================
    # 5. Agent Updates
    # ======================================

    def update_agents(self):
        """Send traffic information to each agent."""

        for road, agent in self.agents.items():

            traffic = self.roads[road]

            agent.perceive(
                traffic["queue"],
                traffic["waiting"]
            )

    # ======================================
    # 6. Baseline Strategy
    # ======================================

    def select_pressure_signal(self):
        """Original pressure-based signal selection."""

        pressures = {
            road: agent.calculate_pressure()
            for road, agent in self.agents.items()
        }

        if pressures["A"] > pressures["B"]:
            return "A"

        elif pressures["B"] > pressures["A"]:
            return "B"

        # Alternate when pressures are equal.
        return "B" if self.current_green == "A" else "A"

    # ======================================
    # 7. Pure Nash Equilibrium Strategy
    # ======================================

    
    
    
    def select_pne_signal(self):
        pressures = {
            road: agent.calculate_pressure()
            for road, agent in self.agents.items()
        }

        waiting_a = self.roads["A"]["waiting"]
        waiting_b = self.roads["B"]["waiting"]

        pressure_a = pressures["A"]
        pressure_b = pressures["B"]

        dynamic_payoffs = {
            ("Go", "Go"): (-10, -10),
            ("Go", "Yield"): (pressure_a, -waiting_b),
            ("Yield", "Go"): (-waiting_a, pressure_b),
            ("Yield", "Yield"): (0, 0)
        }

        equilibria = find_pure_nash_equilibria(
            ACTIONS,
            dynamic_payoffs
        )

        if not equilibria:
            raise RuntimeError("No pure Nash equilibrium exists.")

        best_equilibrium = max(
            equilibria,
            key=lambda eq: sum(eq["payoffs"])
        )

        strategy_a = best_equilibrium["strategies"]["A"]
        strategy_b = best_equilibrium["strategies"]["B"]

        if strategy_a == "Go" and strategy_b == "Yield":
            return "A"

        elif strategy_a == "Yield" and strategy_b == "Go":
            return "B"

        elif strategy_a == "Go" and strategy_b == "Go":
            return "A" if pressure_a >= pressure_b else "B"

        else:
            return self.current_green


    
    # ======================================
    # 8. Strategy Selection
    # ======================================

    def select_traffic_signal(self, strategy="baseline"):
        """Select traffic signal using the chosen strategy."""

        if strategy == "baseline":

            self.current_green = self.select_pressure_signal()

        elif strategy == "pne":

            self.current_green = self.select_pne_signal()

        else:

            raise ValueError(
                "Strategy must be 'baseline' or 'pne'."
            )

        return self.current_green

    # ======================================
    # 9. Traffic Movement
    # ======================================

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

    # ======================================
    # 10. Simulation Step
    # ======================================

    def step(self, strategy="baseline"):
        """Execute one simulation step."""

        self.generate_vehicles()

        self.update_agents()

        self.select_traffic_signal(strategy)

        self.update_traffic()

        self.total_steps += 1

        print(f"\nStep {self.total_steps}")

        print(f"Strategy: {strategy}")

        print(f"Green Light: Road {self.current_green}")

        for road, traffic in self.roads.items():

            print(
                f"Road {road}: "
                f"Queue = {traffic['queue']}, "
                f"Waiting = {traffic['waiting']}"
            )
