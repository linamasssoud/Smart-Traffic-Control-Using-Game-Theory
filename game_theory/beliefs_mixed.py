"""Belief tracking, expected payoff calculation, and mixed strategies.

Role: Person 4 - Beliefs & Mixed Strategies.

This module integrates with:
- Person 1 (Environment): consumes road/agent states from ``TrafficEnvironment``
  and ``TrafficAgent`` (roads ``"A"`` and ``"B"``, actions ``"REQUEST_GREEN"``
  and ``"YIELD"``, and pressure ``queue_length + waiting_time * 1.5``).
- Person 2 (Game Modeling): accepts 2x2 bimatrix payoff tables in common dict
  or nested-sequence / NumPy-array formats.
- Person 5 (Integration & Performance Analysis): exposes
  ``evaluate_traffic_game`` and ``evaluate_from_environment`` returning clean,
  JSON-friendly dictionaries.

No existing classes (``TrafficAgent`` / ``TrafficEnvironment``) are redefined
and only the Python standard library is required.
"""

from __future__ import annotations

from collections import deque
import math
import random
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Repository-consistent constants
# ---------------------------------------------------------------------------

ROAD_A = "A"
ROAD_B = "B"
ROADS: tuple[str, str] = (ROAD_A, ROAD_B)

# Matches TrafficAgent.make_decision() in environment/traffic_environment.py
ACTION_REQUEST_GREEN = "REQUEST_GREEN"
ACTION_YIELD = "YIELD"
DEFAULT_ACTIONS: tuple[str, str] = (ACTION_REQUEST_GREEN, ACTION_YIELD)

# Matches TrafficAgent.calculate_pressure() in environment/traffic_environment.py
WAITING_TIME_WEIGHT = 1.5
PRESSURE_THRESHOLD = 5.0

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _opponent_of(road: str) -> str:
    if road == ROAD_A:
        return ROAD_B
    if road == ROAD_B:
        return ROAD_A
    raise ValueError(f"Unknown road identifier {road!r}; expected 'A' or 'B'.")


def _validate_probability(prob: float, name: str = "probability") -> float:
    value = float(prob)
    if math.isnan(value) or value < -_EPS or value > 1.0 + _EPS:
        raise ValueError(f"{name} must be in [0, 1], got {prob!r}.")
    return min(1.0, max(0.0, value))


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _extract_road_state(state: Any) -> dict[str, float]:
    """Extract queue length, waiting time, and pressure from an agent or dict.

    If ``state`` is a ``TrafficAgent`` (exposing ``calculate_pressure()``), its
    own method is called directly to avoid duplicating environment logic.
    """
    if isinstance(state, Mapping):
        if "queue_length" in state:
            queue = float(state["queue_length"])
        elif "queue" in state:
            queue = float(state["queue"])
        else:
            raise KeyError("Road state dict must contain 'queue' or 'queue_length'.")

        if "waiting_time" in state:
            waiting = float(state["waiting_time"])
        elif "waiting" in state:
            waiting = float(state["waiting"])
        else:
            raise KeyError("Road state dict must contain 'waiting' or 'waiting_time'.")

        if "pressure" in state:
            pressure = float(state["pressure"])
        else:
            pressure = queue + (waiting * WAITING_TIME_WEIGHT)

        return {"queue_length": queue, "waiting_time": waiting, "pressure": pressure}

    # Duck-typed TrafficAgent support (avoids importing/recreating TrafficAgent).
    if hasattr(state, "queue_length") and hasattr(state, "waiting_time"):
        queue = float(state.queue_length)
        waiting = float(state.waiting_time)
        if callable(getattr(state, "calculate_pressure", None)):
            pressure = float(state.calculate_pressure())
        else:
            pressure = queue + (waiting * WAITING_TIME_WEIGHT)
        return {"queue_length": queue, "waiting_time": waiting, "pressure": pressure}

    raise TypeError(
        "Road state must be a TrafficAgent-like object or a dict with "
        "'queue'/'waiting' (or 'queue_length'/'waiting_time') keys."
    )


def _to_2x2_floats(matrix: Any, name: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """Convert a 2x2 nested sequence or NumPy array into float tuples."""
    raw = matrix.tolist() if hasattr(matrix, "tolist") else matrix
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 2:
        raise ValueError(f"{name} must be a 2x2 matrix.")
    rows: list[tuple[float, float]] = []
    for row in raw:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 2:
            raise ValueError(f"{name} must be a 2x2 matrix.")
        rows.append((float(row[0]), float(row[1])))
    return (rows[0], rows[1])


def _extract_pair(value: Any) -> tuple[float, float]:
    """Extract (payoff_A, payoff_B) from a 2-tuple/list/array or {'A': ..., 'B': ...} dict."""
    if isinstance(value, Mapping):
        if ROAD_A in value and ROAD_B in value:
            return (float(value[ROAD_A]), float(value[ROAD_B]))
        raise KeyError("Payoff entry dict must contain keys 'A' and 'B'.")

    raw = value.tolist() if hasattr(value, "tolist") else value
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 2:
        return (float(raw[0]), float(raw[1]))

    raise ValueError(
        f"Expected a payoff pair (payoff_A, payoff_B) or {{'A': ..., 'B': ...}}, got {value!r}."
    )


def parse_bimatrix(
    payoff_matrix: Any,
    actions: tuple[str, str] = DEFAULT_ACTIONS,
) -> tuple[tuple[tuple[float, float], tuple[float, float]], tuple[tuple[float, float], tuple[float, float]]]:
    """Normalize supported 2x2 payoff matrix representations into ``(A, B)``.

    Rows correspond to Player A's actions ``(actions[0], actions[1])`` and
    columns correspond to Player B's actions ``(actions[0], actions[1])``.

    Supported formats:
    1. Dict keyed by player:
       ``{"A": [[a00, a01], [a10, a11]], "B": [[b00, b01], [b10, b11]]}``
    2. Dict keyed by action pair tuple:
       ``{(a0, b0): (uA, uB), (a0, b1): (uA, uB), ...}``
       (value may also be ``{"A": uA, "B": uB}``)
    3. Nested dict keyed by action A then action B:
       ``{a0: {b0: (uA, uB), b1: (uA, uB)}, a1: {b0: (uA, uB), b1: (uA, uB)}}``
    4. Tuple/list of two 2x2 matrices: ``(matrix_A, matrix_B)``
       (compatible with NumPy ``(2, 2)`` arrays without importing NumPy).
    5. Single 2x2 grid of player-keyed payoff dicts:
       ``[[{"A": a00, "B": b00}, {"A": a01, "B": b01}], [{"A": a10, "B": b10}, {"A": a11, "B": b11}]]``

    Note: A raw ``(2, 2, 2)`` numeric structure is always interpreted as
    Format 4 ``(matrix_A, matrix_B)`` to avoid ambiguity with cell-pair grids.
    """
    a0, a1 = actions

    # Formats 1, 2, 3: Mapping
    if isinstance(payoff_matrix, Mapping):
        if ROAD_A in payoff_matrix and ROAD_B in payoff_matrix and len(payoff_matrix) == 2:
            return (
                _to_2x2_floats(payoff_matrix[ROAD_A], "payoff_matrix['A']"),
                _to_2x2_floats(payoff_matrix[ROAD_B], "payoff_matrix['B']"),
            )

        if (a0, a0) in payoff_matrix:
            p00 = _extract_pair(payoff_matrix[(a0, a0)])
            p01 = _extract_pair(payoff_matrix[(a0, a1)])
            p10 = _extract_pair(payoff_matrix[(a1, a0)])
            p11 = _extract_pair(payoff_matrix[(a1, a1)])
            return (
                ((p00[0], p01[0]), (p10[0], p11[0])),
                ((p00[1], p01[1]), (p10[1], p11[1])),
            )

        if a0 in payoff_matrix and a1 in payoff_matrix and isinstance(payoff_matrix[a0], Mapping):
            p00 = _extract_pair(payoff_matrix[a0][a0])
            p01 = _extract_pair(payoff_matrix[a0][a1])
            p10 = _extract_pair(payoff_matrix[a1][a0])
            p11 = _extract_pair(payoff_matrix[a1][a1])
            return (
                ((p00[0], p01[0]), (p10[0], p11[0])),
                ((p00[1], p01[1]), (p10[1], p11[1])),
            )

        raise ValueError(
            "Unsupported payoff_matrix dict format. Expected keys ('A', 'B'), "
            f"action pairs for {actions}, or nested action dicts."
        )

    # Formats 4 and 5: sequence / array-like
    raw = payoff_matrix.tolist() if hasattr(payoff_matrix, "tolist") else payoff_matrix
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 2:
        raise ValueError("payoff_matrix must be a dict, a (matrix_A, matrix_B) pair, or a 2x2 grid of payoff dicts.")

    first_row = raw[0].tolist() if hasattr(raw[0], "tolist") else raw[0]
    second_row = raw[1].tolist() if hasattr(raw[1], "tolist") else raw[1]
    if (
        isinstance(first_row, Sequence)
        and not isinstance(first_row, (str, bytes))
        and len(first_row) == 2
        and isinstance(second_row, Sequence)
        and not isinstance(second_row, (str, bytes))
        and len(second_row) == 2
    ):
        # Format 5: unambiguous 2x2 grid of {'A': ..., 'B': ...} dicts
        if isinstance(first_row[0], Mapping):
            p00 = _extract_pair(first_row[0])
            p01 = _extract_pair(first_row[1])
            p10 = _extract_pair(second_row[0])
            p11 = _extract_pair(second_row[1])
            return (
                ((p00[0], p01[0]), (p10[0], p11[0])),
                ((p00[1], p01[1]), (p10[1], p11[1])),
            )

        # Format 4: (matrix_A, matrix_B)
        return (
            _to_2x2_floats(first_row, "payoff_matrix[0] (Player A)"),
            _to_2x2_floats(second_row, "payoff_matrix[1] (Player B)"),
        )

    raise ValueError("Unsupported payoff_matrix structure.")


# ---------------------------------------------------------------------------
# 1. Beliefs
# ---------------------------------------------------------------------------

def pressure_to_probability(
    pressure: float,
    threshold: float = PRESSURE_THRESHOLD,
    scale: float = 0.5,
) -> float:
    """Map a road's traffic pressure to a probability in (0, 1).

    Centered at ``threshold`` (default ``5.0``, matching ``TrafficAgent.make_decision()``):
    pressure equal to 5 yields probability 0.5; higher pressure increases the
    probability of requesting green.
    """
    return _sigmoid(float(scale) * (float(pressure) - float(threshold)))


def compute_belief_probability(
    history: Sequence[str],
    target_action: str = ACTION_REQUEST_GREEN,
    alpha: float = 1.0,
    opponent_queue: float | None = None,
    opponent_waiting: float | None = None,
    opponent_pressure: float | None = None,
    pressure_weight: float = 0.0,
    pressure_threshold: float = PRESSURE_THRESHOLD,
    pressure_scale: float = 0.5,
) -> float:
    """Compute ``P(opponent chooses target_action)`` from history and optional pressure.

    Historical term (Laplace-smoothed empirical frequency):
        ``p_hist = (count(target_action) + alpha) / (len(history) + 2 * alpha)``

    If ``alpha == 0`` and ``history`` is empty, ``p_hist`` defaults to ``0.5``
    to avoid division by zero.

    When pressure information is supplied and ``pressure_weight > 0``, the
    final belief blends both signals:
        ``p = (1 - w) * p_hist + w * sigmoid(pressure_scale * (pressure - threshold))``
    """
    if alpha < 0.0:
        raise ValueError(f"Laplace smoothing alpha must be >= 0, got {alpha!r}.")
    if pressure_weight < 0.0 or pressure_weight > 1.0:
        raise ValueError(f"pressure_weight must be in [0, 1], got {pressure_weight!r}.")

    total = len(history)
    if total == 0 and alpha == 0.0:
        p_hist = 0.5
    else:
        hits = sum(1 for act in history if act == target_action)
        p_hist = (hits + alpha) / (total + 2.0 * alpha)

    if opponent_pressure is None and (opponent_queue is not None or opponent_waiting is not None):
        q = 0.0 if opponent_queue is None else float(opponent_queue)
        w = 0.0 if opponent_waiting is None else float(opponent_waiting)
        opponent_pressure = q + (w * WAITING_TIME_WEIGHT)

    if opponent_pressure is None or pressure_weight == 0.0:
        return _validate_probability(p_hist, "belief probability")

    p_press = pressure_to_probability(
        opponent_pressure,
        threshold=pressure_threshold,
        scale=pressure_scale,
    )
    blended = (1.0 - pressure_weight) * p_hist + pressure_weight * p_press
    return _validate_probability(blended, "belief probability")


class BeliefTracker:
    """Tracks action histories for roads ``"A"`` and ``"B"`` and computes beliefs.

    Parameters
    ----------
    actions:
        Ordered pair ``(primary_action, secondary_action)``. Defaults to
        ``("REQUEST_GREEN", "YIELD")`` to match ``TrafficAgent.make_decision()``.
        Pass e.g. ``("REQUEST_GREEN", "WAIT")`` if another module uses ``"WAIT"``.
    alpha:
        Laplace smoothing pseudocount (``>= 0``). ``1.0`` prevents zero/one
        extreme probabilities and handles empty histories smoothly.
    pressure_weight:
        Weight ``w`` in ``[0, 1]`` placed on the opponent's traffic pressure
        signal when queue/waiting/pressure values are supplied to
        ``get_belief()``. Defaults to ``0.3``.
    pressure_threshold:
        Pressure value corresponding to a 0.5 pressure-based probability
        (defaults to ``5.0`` to align with ``TrafficAgent.make_decision()``).
    pressure_scale:
        Slope of the logistic curve mapping pressure to probability.
    max_history:
        Optional sliding window size per road (``None`` keeps full history).
    """

    def __init__(
        self,
        actions: tuple[str, str] = DEFAULT_ACTIONS,
        alpha: float = 1.0,
        pressure_weight: float = 0.3,
        pressure_threshold: float = PRESSURE_THRESHOLD,
        pressure_scale: float = 0.5,
        max_history: int | None = None,
    ) -> None:
        if len(actions) != 2 or actions[0] == actions[1]:
            raise ValueError(f"actions must be two distinct strings, got {actions!r}.")
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha!r}.")
        if pressure_weight < 0.0 or pressure_weight > 1.0:
            raise ValueError(f"pressure_weight must be in [0, 1], got {pressure_weight!r}.")
        if max_history is not None and max_history <= 0:
            raise ValueError(f"max_history must be positive or None, got {max_history!r}.")

        self.actions: tuple[str, str] = (str(actions[0]), str(actions[1]))
        self.alpha = float(alpha)
        self.pressure_weight = float(pressure_weight)
        self.pressure_threshold = float(pressure_threshold)
        self.pressure_scale = float(pressure_scale)
        self.max_history = max_history

        self.history: dict[str, deque[str]] = {
            ROAD_A: deque(maxlen=max_history),
            ROAD_B: deque(maxlen=max_history),
        }

    def update(self, road: str, action: str) -> None:
        """Record an observed action taken by ``road`` (``'A'`` or ``'B'``)."""
        if road not in self.history:
            raise ValueError(f"Unknown road identifier {road!r}; expected 'A' or 'B'.")
        if action not in self.actions:
            raise ValueError(f"Unknown action {action!r}; expected one of {self.actions}.")
        self.history[road].append(action)

    def update_from_actions(self, actions_by_road: Mapping[str, str]) -> None:
        """Record observed actions for one or both roads from a mapping."""
        for road, action in actions_by_road.items():
            self.update(road, action)

    def historical_belief(self, opponent_road: str) -> float:
        """Return Laplace-smoothed ``P(opponent_road plays actions[0])``."""
        if opponent_road not in self.history:
            raise ValueError(f"Unknown road identifier {opponent_road!r}; expected 'A' or 'B'.")
        return compute_belief_probability(
            self.history[opponent_road],
            target_action=self.actions[0],
            alpha=self.alpha,
            pressure_weight=0.0,
        )

    def get_belief(
        self,
        observer_road: str,
        opponent_queue: float | None = None,
        opponent_waiting: float | None = None,
        opponent_pressure: float | None = None,
        pressure_weight: float | None = None,
    ) -> float:
        """Return ``observer_road``'s belief probability that its opponent plays ``actions[0]``."""
        opponent = _opponent_of(observer_road)
        weight = self.pressure_weight if pressure_weight is None else float(pressure_weight)
        return compute_belief_probability(
            self.history[opponent],
            target_action=self.actions[0],
            alpha=self.alpha,
            opponent_queue=opponent_queue,
            opponent_waiting=opponent_waiting,
            opponent_pressure=opponent_pressure,
            pressure_weight=weight,
            pressure_threshold=self.pressure_threshold,
            pressure_scale=self.pressure_scale,
        )

    def get_belief_distribution(
        self,
        observer_road: str,
        opponent_queue: float | None = None,
        opponent_waiting: float | None = None,
        opponent_pressure: float | None = None,
        pressure_weight: float | None = None,
    ) -> dict[str, float]:
        """Return full belief distribution ``{actions[0]: p, actions[1]: 1 - p}``."""
        p = self.get_belief(
            observer_road,
            opponent_queue=opponent_queue,
            opponent_waiting=opponent_waiting,
            opponent_pressure=opponent_pressure,
            pressure_weight=pressure_weight,
        )
        return {self.actions[0]: p, self.actions[1]: 1.0 - p}

    def reset(self) -> None:
        """Clear recorded action histories for both roads."""
        for buf in self.history.values():
            buf.clear()


# ---------------------------------------------------------------------------
# 2. Expected Payoff Calculation
# ---------------------------------------------------------------------------

def _belief_to_primary_prob(
    opponent_belief: float | Mapping[str, float],
    actions: tuple[str, str],
) -> float:
    a0, a1 = actions
    if isinstance(opponent_belief, Mapping):
        if a0 not in opponent_belief:
            raise KeyError(f"Belief dict missing action key {a0!r}.")
        p0 = _validate_probability(opponent_belief[a0], f"belief[{a0!r}]")
        if a1 in opponent_belief:
            p1 = _validate_probability(opponent_belief[a1], f"belief[{a1!r}]")
            if abs((p0 + p1) - 1.0) > 1e-6:
                raise ValueError(
                    f"Belief probabilities must sum to 1.0, got {p0} + {p1} = {p0 + p1}."
                )
        return p0
    return _validate_probability(opponent_belief, "opponent_belief")


def calculate_expected_payoffs(
    payoff_matrix: Any,
    opponent_belief: float | Mapping[str, float],
    player: str = ROAD_A,
    actions: tuple[str, str] = DEFAULT_ACTIONS,
) -> dict[str, float]:
    """Compute expected payoff for each of ``player``'s two actions.

    Parameters
    ----------
    payoff_matrix:
        2x2 bimatrix in any format supported by :func:`parse_bimatrix`.
    opponent_belief:
        Either ``P(opponent plays actions[0])`` as a float, or a distribution
        dict ``{actions[0]: p, actions[1]: 1 - p}``.
    player:
        ``"A"`` or ``"B"``.
    actions:
        Ordered pair of action names matching the payoff matrix rows/columns.

    Returns
    -------
    dict[str, float]
        Mapping ``{actions[0]: expected_payoff_0, actions[1]: expected_payoff_1}``.
    """
    mat_a, mat_b = parse_bimatrix(payoff_matrix, actions=actions)
    p_opp = _belief_to_primary_prob(opponent_belief, actions)
    a0, a1 = actions

    if player == ROAD_A:
        eu0 = p_opp * mat_a[0][0] + (1.0 - p_opp) * mat_a[0][1]
        eu1 = p_opp * mat_a[1][0] + (1.0 - p_opp) * mat_a[1][1]
    elif player == ROAD_B:
        eu0 = p_opp * mat_b[0][0] + (1.0 - p_opp) * mat_b[1][0]
        eu1 = p_opp * mat_b[0][1] + (1.0 - p_opp) * mat_b[1][1]
    else:
        raise ValueError(f"Unknown player {player!r}; expected 'A' or 'B'.")

    return {a0: eu0, a1: eu1}


# ---------------------------------------------------------------------------
# 3. Mixed Strategy Nash Equilibrium (MSNE) & Probabilistic Sampling
# ---------------------------------------------------------------------------

def _find_pure_nash_equilibria(
    mat_a: tuple[tuple[float, float], tuple[float, float]],
    mat_b: tuple[tuple[float, float], tuple[float, float]],
    actions: tuple[str, str],
    tol: float = 1e-9,
) -> list[tuple[int, int]]:
    equilibria: list[tuple[int, int]] = []
    for i in (0, 1):
        for j in (0, 1):
            a_best = mat_a[i][j] >= mat_a[1 - i][j] - tol
            b_best = mat_b[i][j] >= mat_b[i][1 - j] - tol
            if a_best and b_best:
                equilibria.append((i, j))
    return equilibria


def compute_mixed_nash_equilibrium(
    payoff_matrix: Any,
    actions: tuple[str, str] = DEFAULT_ACTIONS,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Analytically compute the 2x2 Mixed Strategy Nash Equilibrium ``(p, q)``.

    - ``p = P(A plays actions[0])`` makes Player B indifferent between actions.
    - ``q = P(B plays actions[0])`` makes Player A indifferent between actions.

    Edge-case handling:
    - If a strictly interior mixed equilibrium exists (``0 < p < 1`` and
      ``0 < q < 1``), it is returned with ``equilibrium_type="mixed"``.
    - Otherwise (pure dominance, boundary solutions, or zero denominators),
      pure Nash equilibria are computed; a unique pure NE is returned with
      ``equilibrium_type="pure"``. In degenerate games where both players are
      completely indifferent, ``(0.5, 0.5)`` is returned with
      ``equilibrium_type="degenerate_mixed"``.
    """
    mat_a, mat_b = parse_bimatrix(payoff_matrix, actions=actions)
    a0, a1 = actions

    # Player A indifference condition yields q = P(B plays a0)
    a00, a01 = mat_a[0]
    a10, a11 = mat_a[1]
    denom_q = a00 - a01 - a10 + a11
    num_q = a11 - a01

    # Player B indifference condition yields p = P(A plays a0)
    b00, b01 = mat_b[0]
    b10, b11 = mat_b[1]
    denom_p = b00 - b01 - b10 + b11
    num_p = b11 - b10

    pure_indices = _find_pure_nash_equilibria(mat_a, mat_b, actions, tol=tol)
    pure_names = [(actions[i], actions[j]) for i, j in pure_indices]

    if abs(denom_q) > tol and abs(denom_p) > tol:
        q_raw = num_q / denom_q
        p_raw = num_p / denom_p
        if tol < p_raw < 1.0 - tol and tol < q_raw < 1.0 - tol:
            return {
                "p": p_raw,
                "q": q_raw,
                ROAD_A: {a0: p_raw, a1: 1.0 - p_raw},
                ROAD_B: {a0: q_raw, a1: 1.0 - q_raw},
                "is_interior": True,
                "equilibrium_type": "mixed",
                "pure_equilibria": pure_names,
            }

    # Check degenerate case where every cell is a pure NE (complete indifference).
    if len(pure_indices) == 4:
        return {
            "p": 0.5,
            "q": 0.5,
            ROAD_A: {a0: 0.5, a1: 0.5},
            ROAD_B: {a0: 0.5, a1: 0.5},
            "is_interior": False,
            "equilibrium_type": "degenerate_mixed",
            "pure_equilibria": pure_names,
        }

    if len(pure_indices) >= 1:
        i_star, j_star = pure_indices[0]
        p = 1.0 if i_star == 0 else 0.0
        q = 1.0 if j_star == 0 else 0.0
        eq_type = "pure" if len(pure_indices) == 1 else "pure_multiple"
        return {
            "p": p,
            "q": q,
            ROAD_A: {a0: p, a1: 1.0 - p},
            ROAD_B: {a0: q, a1: 1.0 - q},
            "is_interior": False,
            "equilibrium_type": eq_type,
            "pure_equilibria": pure_names,
        }

    # Fallback clamp (unreachable for finite 2x2 games by Nash's theorem).
    p = min(1.0, max(0.0, num_p / denom_p)) if abs(denom_p) > tol else 0.5
    q = min(1.0, max(0.0, num_q / denom_q)) if abs(denom_q) > tol else 0.5
    return {
        "p": p,
        "q": q,
        ROAD_A: {a0: p, a1: 1.0 - p},
        ROAD_B: {a0: q, a1: 1.0 - q},
        "is_interior": False,
        "equilibrium_type": "boundary",
        "pure_equilibria": pure_names,
    }


def choose_mixed_strategy(
    prob_distribution: float | Mapping[str, float] | Sequence[float],
    actions: tuple[str, str] = DEFAULT_ACTIONS,
    rng: random.Random | None = None,
) -> str:
    """Sample an action probabilistically according to ``prob_distribution``.

    Parameters
    ----------
    prob_distribution:
        - Dict mapping action names to non-negative probabilities/weights, e.g.
          ``{"REQUEST_GREEN": 0.6, "YIELD": 0.4}``.
        - Float ``p`` interpreted as ``{actions[0]: p, actions[1]: 1 - p}``.
        - 2-element sequence ``[p0, p1]`` paired with ``actions``.
    actions:
        Action names used when ``prob_distribution`` is a float or sequence.
    rng:
        Optional ``random.Random`` instance for reproducible experiments.
    """
    generator = rng if rng is not None else random

    if isinstance(prob_distribution, Mapping):
        if not prob_distribution:
            raise ValueError("prob_distribution dict must not be empty.")
        items = [(str(k), float(v)) for k, v in prob_distribution.items()]
    elif isinstance(prob_distribution, (int, float)) and not isinstance(prob_distribution, bool):
        p = _validate_probability(float(prob_distribution), "probability")
        items = [(actions[0], p), (actions[1], 1.0 - p)]
    elif isinstance(prob_distribution, Sequence) and not isinstance(prob_distribution, (str, bytes)):
        if len(prob_distribution) != len(actions):
            raise ValueError(
                f"Expected sequence of length {len(actions)}, got {len(prob_distribution)}."
            )
        items = [(actions[i], float(prob_distribution[i])) for i in range(len(actions))]
    else:
        raise TypeError(
            "prob_distribution must be a dict, float, or sequence of probabilities."
        )

    weights: list[float] = []
    labels: list[str] = []
    for label, weight in items:
        if math.isnan(weight) or weight < -_EPS:
            raise ValueError(f"Probability for {label!r} must be non-negative, got {weight!r}.")
        labels.append(label)
        weights.append(max(0.0, weight))

    total = sum(weights)
    if total <= 0.0:
        raise ValueError("prob_distribution must have a positive sum.")

    threshold = generator.random() * total
    cumulative = 0.0
    for label, weight in zip(labels, weights):
        cumulative += weight
        if threshold < cumulative:
            return label
    return labels[-1]


# ---------------------------------------------------------------------------
# 4. Integration-Ready Wrapper Interface
# ---------------------------------------------------------------------------

def evaluate_traffic_game(
    road_a_state: Any,
    road_b_state: Any,
    payoff_matrix: Any,
    belief_tracker: BeliefTracker | None = None,
    actions: tuple[str, str] = DEFAULT_ACTIONS,
    update_history_with: Mapping[str, str] | None = None,
    pressure_weight: float | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Run one beliefs + expected-payoffs + mixed-Nash evaluation step.

    Parameters
    ----------
    road_a_state, road_b_state:
        Either ``TrafficAgent`` objects or road state dicts
        (e.g. ``env.roads["A"]`` and ``env.roads["B"]``).
    payoff_matrix:
        2x2 payoff matrix in any format supported by :func:`parse_bimatrix`.
    belief_tracker:
        Optional persistent :class:`BeliefTracker` across simulation steps.
        If omitted, a fresh tracker is created for this call.
    actions:
        Action label tuple (defaults to ``("REQUEST_GREEN", "YIELD")``).
    update_history_with:
        Optional mapping of observed previous actions (e.g.
        ``{"A": "REQUEST_GREEN", "B": "YIELD"}``) to record before updating
        beliefs.
    pressure_weight:
        Optional override for the tracker's pressure weight in ``[0, 1]``.
    rng:
        Optional ``random.Random`` instance for reproducible action sampling.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``belief_A_on_B``: float ``P(B plays actions[0])`` as believed by A
        - ``belief_B_on_A``: float ``P(A plays actions[0])`` as believed by B
        - ``expected_payoffs``: ``{"A": {action: val, ...}, "B": {action: val, ...}}``
        - ``mixed_nash_probs``: output of :func:`compute_mixed_nash_equilibrium`
        - ``sampled_actions``: ``{"A": action_a, "B": action_b}``
        - ``pressures``: ``{"A": pressure_a, "B": pressure_b}``
    """
    state_a = _extract_road_state(road_a_state)
    state_b = _extract_road_state(road_b_state)

    tracker = belief_tracker if belief_tracker is not None else BeliefTracker(actions=actions)
    if update_history_with is not None:
        tracker.update_from_actions(update_history_with)

    belief_a_on_b = tracker.get_belief(
        ROAD_A,
        opponent_queue=state_b["queue_length"],
        opponent_waiting=state_b["waiting_time"],
        opponent_pressure=state_b["pressure"],
        pressure_weight=pressure_weight,
    )
    belief_b_on_a = tracker.get_belief(
        ROAD_B,
        opponent_queue=state_a["queue_length"],
        opponent_waiting=state_a["waiting_time"],
        opponent_pressure=state_a["pressure"],
        pressure_weight=pressure_weight,
    )

    expected_payoffs = {
        ROAD_A: calculate_expected_payoffs(
            payoff_matrix, belief_a_on_b, player=ROAD_A, actions=actions
        ),
        ROAD_B: calculate_expected_payoffs(
            payoff_matrix, belief_b_on_a, player=ROAD_B, actions=actions
        ),
    }

    mixed_nash_probs = compute_mixed_nash_equilibrium(payoff_matrix, actions=actions)

    sampled_actions = {
        ROAD_A: choose_mixed_strategy(mixed_nash_probs[ROAD_A], actions=actions, rng=rng),
        ROAD_B: choose_mixed_strategy(mixed_nash_probs[ROAD_B], actions=actions, rng=rng),
    }

    return {
        "belief_A_on_B": belief_a_on_b,
        "belief_B_on_A": belief_b_on_a,
        "expected_payoffs": expected_payoffs,
        "mixed_nash_probs": mixed_nash_probs,
        "sampled_actions": sampled_actions,
        "pressures": {
            ROAD_A: state_a["pressure"],
            ROAD_B: state_b["pressure"],
        },
    }


def evaluate_from_environment(
    env: Any,
    payoff_matrix: Any,
    belief_tracker: BeliefTracker | None = None,
    actions: tuple[str, str] = DEFAULT_ACTIONS,
    update_history_with: Mapping[str, str] | None = None,
    pressure_weight: float | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Convenience wrapper that reads Road A/B state from a ``TrafficEnvironment``."""
    agents = getattr(env, "agents", None)
    if isinstance(agents, Mapping) and ROAD_A in agents and ROAD_B in agents:
        state_a, state_b = agents[ROAD_A], agents[ROAD_B]
    else:
        roads = getattr(env, "roads", None)
        if isinstance(roads, Mapping) and ROAD_A in roads and ROAD_B in roads:
            state_a, state_b = roads[ROAD_A], roads[ROAD_B]
        else:
            raise AttributeError("env must expose 'agents' or 'roads' with keys 'A' and 'B'.")

    return evaluate_traffic_game(
        road_a_state=state_a,
        road_b_state=state_b,
        payoff_matrix=payoff_matrix,
        belief_tracker=belief_tracker,
        actions=actions,
        update_history_with=update_history_with,
        pressure_weight=pressure_weight,
        rng=rng,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import sys

    # Ensure repository root is importable when executed as a standalone script.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    # PLACEHOLDER 2x2 payoff matrix until Person 2's game-modeling module is connected.
    # Format: {(action_A, action_B): (payoff_A, payoff_B)}
    # Intuition (traffic intersection Chicken / Hawk-Dove game):
    #   - Both REQUEST_GREEN: congestion / conflict (-5, -5)
    #   - One REQUEST_GREEN, other YIELD: requester passes cleanly (+4, 0) / (0, +4)
    #   - Both YIELD: wasted green phase (-1, -1)
    PLACEHOLDER_PAYOFF_MATRIX = {
        (ACTION_REQUEST_GREEN, ACTION_REQUEST_GREEN): (-5, -5),
        (ACTION_REQUEST_GREEN, ACTION_YIELD): (4, 0),
        (ACTION_YIELD, ACTION_REQUEST_GREEN): (0, 4),
        (ACTION_YIELD, ACTION_YIELD): (-1, -1),
    }

    rng = random.Random(42)
    tracker = BeliefTracker(alpha=1.0, pressure_weight=0.3)

    print("=== Person 4 Demo: Beliefs & Mixed Strategies ===")
    print("Note: Using PLACEHOLDER_PAYOFF_MATRIX until Person 2's matrix is connected.\n")

    try:
        from environment.traffic_environment import TrafficEnvironment

        env = TrafficEnvironment()
        print("Loaded TrafficEnvironment from environment.traffic_environment.\n")

        for step_idx in range(1, 6):
            env.generate_vehicles()
            env.update_agents()

            # Read each agent's heuristic decision to illustrate belief history updates
            observed = {
                ROAD_A: env.agents[ROAD_A].make_decision(),
                ROAD_B: env.agents[ROAD_B].make_decision(),
            }

            result = evaluate_from_environment(
                env,
                PLACEHOLDER_PAYOFF_MATRIX,
                belief_tracker=tracker,
                update_history_with=observed,
                rng=rng,
            )

            env.select_traffic_signal()
            env.update_traffic()
            env.total_steps += 1

            print(
                f"Step {step_idx} | "
                f"Pressure A={result['pressures']['A']:.1f}, B={result['pressures']['B']:.1f} | "
                f"Observed={observed}"
            )
            print(
                f"  Beliefs: A_on_B={result['belief_A_on_B']:.3f}, "
                f"B_on_A={result['belief_B_on_A']:.3f}"
            )
            print(
                f"  Expected Payoffs A={result['expected_payoffs']['A']}, "
                f"B={result['expected_payoffs']['B']}"
            )
            print(
                f"  MSNE ({result['mixed_nash_probs']['equilibrium_type']}): "
                f"p={result['mixed_nash_probs']['p']:.3f}, "
                f"q={result['mixed_nash_probs']['q']:.3f} | "
                f"Sampled={result['sampled_actions']}\n"
            )

    except ModuleNotFoundError:
        print(
            "environment.traffic_environment is not present on this branch "
            "(found on origin/feat/traffic-environment-simulation).\n"
            "Running demo with sample road state dicts instead:\n"
        )
        sample_steps = [
            ({"queue": 2, "waiting": 0}, {"queue": 5, "waiting": 1}),
            ({"queue": 4, "waiting": 1}, {"queue": 2, "waiting": 0}),
            ({"queue": 6, "waiting": 2}, {"queue": 4, "waiting": 1}),
        ]
        prior_actions: dict[str, str] | None = None
        for step_idx, (state_a, state_b) in enumerate(sample_steps, start=1):
            result = evaluate_traffic_game(
                road_a_state=state_a,
                road_b_state=state_b,
                payoff_matrix=PLACEHOLDER_PAYOFF_MATRIX,
                belief_tracker=tracker,
                update_history_with=prior_actions,
                rng=rng,
            )
            print(
                f"Step {step_idx} | "
                f"Pressure A={result['pressures']['A']:.1f}, B={result['pressures']['B']:.1f}"
            )
            print(
                f"  Beliefs: A_on_B={result['belief_A_on_B']:.3f}, "
                f"B_on_A={result['belief_B_on_A']:.3f}"
            )
            print(
                f"  Expected Payoffs A={result['expected_payoffs']['A']}, "
                f"B={result['expected_payoffs']['B']}"
            )
            print(
                f"  MSNE ({result['mixed_nash_probs']['equilibrium_type']}): "
                f"p={result['mixed_nash_probs']['p']:.3f}, "
                f"q={result['mixed_nash_probs']['q']:.3f} | "
                f"Sampled={result['sampled_actions']}\n"
            )
            prior_actions = result["sampled_actions"]
