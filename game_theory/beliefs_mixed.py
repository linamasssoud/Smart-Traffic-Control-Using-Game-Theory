import math
import os
import random
import sys
from collections import deque

# Constants matching environment/traffic_environment.py
ROAD_A = "A"
ROAD_B = "B"
ACTION_REQUEST_GREEN = "REQUEST_GREEN"
ACTION_YIELD = "YIELD"
DEFAULT_ACTIONS = (ACTION_REQUEST_GREEN, ACTION_YIELD)
WAITING_TIME_WEIGHT = 1.5
PRESSURE_THRESHOLD = 5.0


# Internal helpers
def _sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _extract_state(state):
    if isinstance(state, dict):
        q = float(state.get("queue_length", state.get("queue", 0.0)))
        w = float(state.get("waiting_time", state.get("waiting", 0.0)))
        p = float(state["pressure"]) if "pressure" in state else q + w * WAITING_TIME_WEIGHT
        return q, w, p
    q = float(state.queue_length)
    w = float(state.waiting_time)
    p = float(state.calculate_pressure()) if hasattr(state, "calculate_pressure") else q + w * WAITING_TIME_WEIGHT
    return q, w, p


def _to_2x2(m):
    raw = m.tolist() if hasattr(m, "tolist") else m
    return ((float(raw[0][0]), float(raw[0][1])), (float(raw[1][0]), float(raw[1][1])))


def _pair(v):
    if isinstance(v, dict):
        return float(v[ROAD_A]), float(v[ROAD_B])
    raw = v.tolist() if hasattr(v, "tolist") else v
    return float(raw[0]), float(raw[1])


# Normalize supported 2x2 payoff matrix formats into (matrix_A, matrix_B)
def parse_bimatrix(payoff_matrix, actions=DEFAULT_ACTIONS):
    a0, a1 = actions
    if isinstance(payoff_matrix, dict):
        if ROAD_A in payoff_matrix and ROAD_B in payoff_matrix:
            return _to_2x2(payoff_matrix[ROAD_A]), _to_2x2(payoff_matrix[ROAD_B])
        if (a0, a0) in payoff_matrix:
            cells = [_pair(payoff_matrix[(r, c)]) for r in (a0, a1) for c in (a0, a1)]
        else:
            cells = [_pair(payoff_matrix[r][c]) for r in (a0, a1) for c in (a0, a1)]
        return (
            ((cells[0][0], cells[1][0]), (cells[2][0], cells[3][0])),
            ((cells[0][1], cells[1][1]), (cells[2][1], cells[3][1])),
        )
    raw = payoff_matrix.tolist() if hasattr(payoff_matrix, "tolist") else payoff_matrix
    return _to_2x2(raw[0]), _to_2x2(raw[1])


# 1. Beliefs (action history + Laplace smoothing + optional pressure update)
class BeliefTracker:
    def __init__(self, actions=DEFAULT_ACTIONS, alpha=1.0, pressure_weight=0.3,
                 pressure_threshold=PRESSURE_THRESHOLD, pressure_scale=0.5, max_history=None):
        self.actions = tuple(actions)
        self.alpha = float(alpha)
        self.pressure_weight = float(pressure_weight)
        self.pressure_threshold = float(pressure_threshold)
        self.pressure_scale = float(pressure_scale)
        self.history = {ROAD_A: deque(maxlen=max_history), ROAD_B: deque(maxlen=max_history)}

    def update(self, road, action):
        self.history[road].append(action)

    def get_belief(self, observer_road, opponent_queue=None, opponent_waiting=None,
                   opponent_pressure=None, pressure_weight=None):
        if observer_road == ROAD_A:
            opp = ROAD_B
        elif observer_road == ROAD_B:
            opp = ROAD_A
        else:
            raise ValueError(f"Unknown observer_road: {observer_road!r}. Expected {ROAD_A!r} or {ROAD_B!r}.")
        hist = self.history[opp]
        if not hist and self.alpha == 0.0:
            p_hist = 0.5
        else:
            hits = sum(1 for a in hist if a == self.actions[0])
            p_hist = (hits + self.alpha) / (len(hist) + 2.0 * self.alpha)

        if opponent_pressure is None and (opponent_queue is not None or opponent_waiting is not None):
            opponent_pressure = float(opponent_queue or 0.0) + float(opponent_waiting or 0.0) * WAITING_TIME_WEIGHT

        w = self.pressure_weight if pressure_weight is None else float(pressure_weight)
        if opponent_pressure is None or w == 0.0:
            return min(1.0, max(0.0, p_hist))

        p_press = _sigmoid(self.pressure_scale * (float(opponent_pressure) - self.pressure_threshold))
        return min(1.0, max(0.0, (1.0 - w) * p_hist + w * p_press))


# 2. Expected payoff calculation
def calculate_expected_payoffs(payoff_matrix, opponent_belief, player=ROAD_A, actions=DEFAULT_ACTIONS):
    mat_a, mat_b = parse_bimatrix(payoff_matrix, actions)
    a0, a1 = actions
    p_opp = float(opponent_belief[a0] if isinstance(opponent_belief, dict) else opponent_belief)
    if player == ROAD_A:
        return {
            a0: p_opp * mat_a[0][0] + (1.0 - p_opp) * mat_a[0][1],
            a1: p_opp * mat_a[1][0] + (1.0 - p_opp) * mat_a[1][1],
        }
    if player == ROAD_B:
        return {
            a0: p_opp * mat_b[0][0] + (1.0 - p_opp) * mat_b[1][0],
            a1: p_opp * mat_b[0][1] + (1.0 - p_opp) * mat_b[1][1],
        }
    raise ValueError(f"Unknown player: {player!r}. Expected {ROAD_A!r} or {ROAD_B!r}.")


# 3. Analytical 2x2 Mixed Strategy Nash Equilibrium (MSNE)
def compute_mixed_nash_equilibrium(payoff_matrix, actions=DEFAULT_ACTIONS, tol=1e-9):
    mat_a, mat_b = parse_bimatrix(payoff_matrix, actions)
    a0, a1 = actions
    (a00, a01), (a10, a11) = mat_a
    (b00, b01), (b10, b11) = mat_b

    denom_q = a00 - a01 - a10 + a11
    denom_p = b00 - b01 - b10 + b11
    pure = [
        (i, j)
        for i in (0, 1)
        for j in (0, 1)
        if mat_a[i][j] >= mat_a[1 - i][j] - tol and mat_b[i][j] >= mat_b[i][1 - j] - tol
    ]

    if abs(denom_q) > tol and abs(denom_p) > tol:
        q = (a11 - a01) / denom_q
        p = (b11 - b10) / denom_p
        if tol < p < 1.0 - tol and tol < q < 1.0 - tol:
            eq_type = "mixed"
        elif len(pure) == 4:
            p, q, eq_type = 0.5, 0.5, "degenerate_mixed"
        elif pure:
            i, j = pure[0]
            p, q = (1.0 if i == 0 else 0.0), (1.0 if j == 0 else 0.0)
            eq_type = "pure" if len(pure) == 1 else "pure_multiple"
        else:
            p, q, eq_type = min(1.0, max(0.0, p)), min(1.0, max(0.0, q)), "boundary"
    elif len(pure) == 4:
        p, q, eq_type = 0.5, 0.5, "degenerate_mixed"
    elif pure:
        i, j = pure[0]
        p, q = (1.0 if i == 0 else 0.0), (1.0 if j == 0 else 0.0)
        eq_type = "pure" if len(pure) == 1 else "pure_multiple"
    else:
        p, q, eq_type = 0.5, 0.5, "boundary"

    return {
        "p": p,
        "q": q,
        ROAD_A: {a0: p, a1: 1.0 - p},
        ROAD_B: {a0: q, a1: 1.0 - q},
        "equilibrium_type": eq_type,
    }


# Probabilistic action selector
def choose_mixed_strategy(prob_distribution, actions=DEFAULT_ACTIONS, rng=None):
    gen = rng or random
    if isinstance(prob_distribution, dict):
        labels = list(prob_distribution.keys())
        weights = [max(0.0, float(v)) for v in prob_distribution.values()]
    elif isinstance(prob_distribution, (int, float)):
        p = min(1.0, max(0.0, float(prob_distribution)))
        labels, weights = list(actions), [p, 1.0 - p]
    else:
        labels = list(actions)
        weights = [max(0.0, float(v)) for v in prob_distribution]

    total = sum(weights)
    if total <= 0.0:
        raise ValueError("prob_distribution must have a positive sum.")
    r = gen.random() * total
    acc = 0.0
    for label, w in zip(labels, weights):
        acc += w
        if r < acc:
            return label
    return labels[-1]


# 4. Integration-ready wrapper
def evaluate_traffic_game(road_a_state, road_b_state, payoff_matrix, belief_tracker=None,
                          actions=DEFAULT_ACTIONS, update_history_with=None,
                          pressure_weight=None, rng=None):
    qa, wa, pa = _extract_state(road_a_state)
    qb, wb, pb = _extract_state(road_b_state)
    tracker = belief_tracker or BeliefTracker(actions=actions)

    if update_history_with:
        for road, action in update_history_with.items():
            tracker.update(road, action)

    b_ab = tracker.get_belief(ROAD_A, qb, wb, pb, pressure_weight)
    b_ba = tracker.get_belief(ROAD_B, qa, wa, pa, pressure_weight)
    msne = compute_mixed_nash_equilibrium(payoff_matrix, actions)

    return {
        "belief_A_on_B": b_ab,
        "belief_B_on_A": b_ba,
        "expected_payoffs": {
            ROAD_A: calculate_expected_payoffs(payoff_matrix, b_ab, ROAD_A, actions),
            ROAD_B: calculate_expected_payoffs(payoff_matrix, b_ba, ROAD_B, actions),
        },
        "mixed_nash_probs": msne,
        "sampled_actions": {
            ROAD_A: choose_mixed_strategy(msne[ROAD_A], actions, rng),
            ROAD_B: choose_mixed_strategy(msne[ROAD_B], actions, rng),
        },
    }


# Demo
if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    # Placeholder payoff matrix until Person 2 connects the real one
    PLACEHOLDER_PAYOFF_MATRIX = {
        (ACTION_REQUEST_GREEN, ACTION_REQUEST_GREEN): (-5, -5),
        (ACTION_REQUEST_GREEN, ACTION_YIELD): (4, 0),
        (ACTION_YIELD, ACTION_REQUEST_GREEN): (0, 4),
        (ACTION_YIELD, ACTION_YIELD): (-1, -1),
    }

    rng = random.Random(42)
    tracker = BeliefTracker(alpha=1.0, pressure_weight=0.3)

    try:
        from environment.traffic_environment import TrafficEnvironment

        env = TrafficEnvironment()
        for step in range(1, 6):
            env.generate_vehicles()
            env.update_agents()
            obs = {ROAD_A: env.agents[ROAD_A].make_decision(), ROAD_B: env.agents[ROAD_B].make_decision()}
            res = evaluate_traffic_game(env.agents[ROAD_A], env.agents[ROAD_B], PLACEHOLDER_PAYOFF_MATRIX,
                                        belief_tracker=tracker, update_history_with=obs, rng=rng)
            env.select_traffic_signal()
            env.update_traffic()
            print(f"Step {step}:", res)
    except ModuleNotFoundError:
        sample = [
            ({"queue": 2, "waiting": 0}, {"queue": 5, "waiting": 1}),
            ({"queue": 4, "waiting": 1}, {"queue": 2, "waiting": 0}),
            ({"queue": 6, "waiting": 2}, {"queue": 4, "waiting": 1}),
        ]
        prev = None
        for step, (sa, sb) in enumerate(sample, 1):
            res = evaluate_traffic_game(sa, sb, PLACEHOLDER_PAYOFF_MATRIX,
                                        belief_tracker=tracker, update_history_with=prev, rng=rng)
            print(f"Step {step}:", res)
            prev = res["sampled_actions"]
