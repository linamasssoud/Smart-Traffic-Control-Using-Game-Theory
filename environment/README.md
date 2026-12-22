# Traffic Environment and Intelligent Agents

## 1. Overview

This module implements a basic two-road traffic simulation using intelligent agents.

The environment simulates traffic conditions on Road A and Road B. Each road has an intelligent agent responsible for observing traffic conditions and calculating traffic pressure.

## 2. Intelligent Traffic Agent

Each TrafficAgent observes:

- Queue Length: Number of vehicles waiting on the road.
- Waiting Indicator: A simplified indicator of how long the road has been waiting.

The traffic pressure is calculated using:

`Pressure = Queue Length + (Waiting Indicator × 1.5)`

The agent's decision rule is:

- If pressure ≥ 5: REQUEST_GREEN.
- Otherwise: YIELD.

## 3. Traffic Environment

The TrafficEnvironment manages:

- Two roads (A and B).
- Two intelligent traffic agents.
- Random vehicle arrivals (0–3 vehicles per road per step).
- Traffic signal selection based on traffic pressure.
- Vehicle movement when a road receives the green light.
- Waiting indicator updates.

The green road can pass up to 3 vehicles per simulation step.

When both roads have equal traffic pressure, the environment alternates the green light between them.

## 4. Simulation Results

The simulation was evaluated over 50 steps.

| Metric | Result |
|---|---:|
| Total Vehicles Passed | 130 |
| Average Vehicles Passed per Step | 2.6 |
| Average Queue Length | 1.68 |
| Average Waiting Indicator | 0.54 |
| Maximum Queue Length | 7 |
| Maximum Waiting Indicator | 2 |
| Road A Green Light | 27 steps |
| Road B Green Light | 23 steps |

## 5. Performance Visualizations

The simulation results and performance graphs are stored in the repository root directory.

- `queue_length.png`: Queue length over time.
- `waiting_indicator.png`: Waiting indicator over time.
- `vehicles_passed.png`: Vehicles passed per simulation step.
- `green_light_distribution.png`: Green light distribution between the two roads.

## 6. Files

- `environment/traffic_environment.py`: Python implementation of the intelligent agents and traffic environment.
- `environment/README.md`: Documentation for this module.
- `traffic_environment.ipynb`: Complete simulation notebook.
- `simulation_results.csv`: Recorded simulation results.
- The four PNG files: Performance visualization graphs.

## 7. How to Run

Open `traffic_environment.ipynb` in Google Colab and run the notebook cells in order.

The standalone Python module can also be imported into another Python script:

```python
from environment.traffic_environment import TrafficEnvironment

env = TrafficEnvironment()

for _ in range(50):
    env.step()
```

## 8. Notes and Limitations

- Vehicle arrivals are randomly generated.
- The waiting indicator is a simplified simulation metric, not actual waiting time in seconds.
- The current implementation is a basic traffic simulation environment. Further integration with the Game Theory model can be added in the next development stage.
