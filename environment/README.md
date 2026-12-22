# Environment & Intelligent Agents

## 1. Overview

This module implements the traffic environment and intelligent agents for a two-road traffic control simulation.

The simulation models two roads (Road A and Road B), where each road has an intelligent agent responsible for monitoring traffic conditions and requesting green signals.

## 2. Intelligent Traffic Agent

Each `TrafficAgent` observes its road conditions through:

- Queue Length
- Waiting Indicator

The agent calculates traffic pressure using the following formula:

```python
pressure = queue_length + waiting_time * 1.5
```

Based on the calculated pressure:

- If pressure >= 5, the agent requests a green signal.
- Otherwise, the agent yields.

## 3. Traffic Environment

The `TrafficEnvironment` class manages the simulation.

Main responsibilities:

- Generate random vehicle arrivals on both roads.
- Update agent perceptions.
- Calculate traffic pressure for each road.
- Select the road that receives the green signal.
- Allow up to 3 vehicles to pass from the green road per simulation step.
- Update queue lengths and waiting indicators.
- Track simulation steps and traffic statistics.

When both roads have equal pressure, the environment alternates between them.

## 4. Simulation Results

The simulation was executed for 50 steps.

| Metric | Result |
|---|---:|
| Total Vehicles Passed | 130 |
| Average Vehicles Passed per Step | 2.6 |
| Average Queue Length | 1.68 |
| Average Waiting Indicator | 0.54 |
| Road A Average Queue | 1.78 |
| Road B Average Queue | 1.58 |
| Road A Average Waiting Indicator | 0.58 |
| Road B Average Waiting Indicator | 0.50 |
| Maximum Queue Length (Road A) | 6 |
| Maximum Queue Length (Road B) | 7 |
| Maximum Waiting Indicator | 2 |
| Road A Green Light Steps | 27 |
| Road B Green Light Steps | 23 |

## 5. Performance Visualizations

The following charts illustrate the simulation performance:

### Queue Length

![Queue Length](../queue_length.png)

### Waiting Indicator

![Waiting Indicator](../waiting_indicator.png)

### Vehicles Passed

![Vehicles Passed](../vehicles_passed.png)

### Green Light Distribution

![Green Light Distribution](../green_light_distribution.png)

## 6. Project Files

- `traffic_environment.py`: Contains the TrafficAgent and TrafficEnvironment classes.
- `traffic_environment.ipynb`: Google Colab notebook containing the simulation implementation and execution.
- `simulation_results.csv`: Contains the recorded simulation results.
- `queue_length.png`: Queue length visualization.
- `waiting_indicator.png`: Waiting indicator visualization.
- `vehicles_passed.png`: Vehicles passed visualization.
- `green_light_distribution.png`: Green light distribution visualization.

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

- Vehicle arrivals are randomly generated during each simulation step.
- The waiting indicator is a simplified indicator, not actual elapsed waiting time in seconds.
- The current signal selection uses traffic pressure as a heuristic.
- Game Theory integration can be added to the signal selection mechanism in a future stage.
