from collections import deque
import random

ROAD_A = "A"
ROAD_B = "B"
DEFAULT_ACTIONS = ("REQUEST_GREEN", "YIELD")

# Placeholder 2x2 payoff matrix until Person 2's matrix is connected:
# Rows: Road A (REQUEST_GREEN, YIELD), Columns: Road B (REQUEST_GREEN, YIELD)
PLACEHOLDER_PAYOFF_MATRIX = {
    ("REQUEST_GREEN", "REQUEST_GREEN"): (-5, -5),
    ("REQUEST_GREEN", "YIELD"): (4, 0),
    ("YIELD", "REQUEST_GREEN"): (0, 4),
    ("YIELD", "YIELD"): (-1, -1),
}


def _to_2x2(m):
    return [[float(m[0][0]), float(m[0][1])], [float(m[1][0]), float(m[1][1])]]


def _pair(v):
    if isinstance(v, dict):
        return float(v[ROAD_A]), float(v[ROAD_B])
    return float(v[0]), float(v[1])


def parse_bimatrix(payoff_matrix, actions=DEFAULT_ACTIONS):
    """Normalize a 2x2 payoff matrix into (mat_a, mat_b)."""
    a0, a1 = actions
    if isinstance(payoff_matrix, dict):
        if ROAD_A in payoff_matrix and ROAD_B in payoff_matrix:
            return _to_2x2(payoff_matrix[ROAD_A]), _to_2x2(payoff_matrix[ROAD_B])
        mat_a = [[0.0, 0.0], [0.0, 0.0]]
        mat_b = [[0.0, 0.0], [0.0, 0.0]]
        for i, ra in enumerate((a0, a1)):
            for j, rb in enumerate((a0, a1)):
                pa, pb = _pair(payoff_matrix[(ra, rb)])
                mat_a[i][j], mat_b[i][j] = pa, pb
        return mat_a, mat_b
    mat_a = [[0.0, 0.0], [0.0, 0.0]]
    mat_b = [[0.0, 0.0], [0.0, 0.0]]
    for i in range(2):
        for j in range(2):
            pa, pb = _pair(payoff_matrix[i][j])
            mat_a[i][j], mat_b[i][j] = pa, pb
    return mat_a, mat_b


class BeliefTracker:
    """Tracks opponent action history and computes belief strictly as historical frequency."""

    def __init__(self, actions=DEFAULT_ACTIONS, max_history=None):
        self.actions = tuple(actions)
        self.history = {
            ROAD_A: deque(maxlen=max_history),
            ROAD_B: deque(maxlen=max_history),
        }

    def update(self, road, action):
        """Record an observed action for a given road ('A' or 'B')."""
        self.history[road].append(action)

    def get_belief(self, observer_road):
        """
        Compute P(opponent requests green) from historical frequency:
            P = count(REQUEST_GREEN) / total_steps
        Returns 0.5 as a neutral default if there is no history yet.
        """
        opp = ROAD_B if observer_road == ROAD_A else ROAD_A
        hist = self.history[opp]
        total = len(hist)
        if total == 0:
            return 0.5
        hits = sum(1 for a in hist if a == self.actions[0])
        return hits / total


def calculate_expected_payoffs(payoff_matrix, opponent_belief, player=ROAD_A, actions=DEFAULT_ACTIONS):
    """Compute expected payoff for each action given opponent belief p_opp."""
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
    raise ValueError(f"Unknown player: {player}")


def compute_mixed_nash_equilibrium(payoff_matrix, actions=DEFAULT_ACTIONS, tol=1e-9):
    """
    Compute 2x2 Mixed Strategy Nash Equilibrium (p, q) using indifference equations:
        q (Road B's prob of REQUEST_GREEN) from Road A's payoffs (mat_a)
        p (Road A's prob of REQUEST_GREEN) from Road B's payoffs (mat_b)
    Falls back to Pure NE if no interior mixed equilibrium exists.
    """
    mat_a, mat_b = parse_bimatrix(payoff_matrix, actions)
    a0, a1 = actions
    (a00, a01), (a10, a11) = mat_a
    (b00, b01), (b10, b11) = mat_b

    # Find pure Nash equilibria as fallback
    pure = []
    for i in range(2):
        for j in range(2):
            best_a = mat_a[i][j] >= mat_a[1 - i][j] - tol
            best_b = mat_b[i][j] >= mat_b[i][1 - j] - tol
            if best_a and best_b:
                pure.append((actions[i], actions[j]))

    denom_q = a00 - a01 - a10 + a11
    denom_p = b00 - b01 - b10 + b11

    if abs(denom_q) > tol and abs(denom_p) > tol:
        q = (a11 - a01) / denom_q
        p = (b11 - b10) / denom_p
        if 0.0 < p < 1.0 and 0.0 < q < 1.0:
            return {
                "equilibrium_type": "mixed",
                "p": p,
                "q": q,
                ROAD_A: {a0: p, a1: 1.0 - p},
                ROAD_B: {a0: q, a1: 1.0 - q},
                "pure_equilibria": pure,
            }

    if pure:
        ra, rb = pure[0]
        p = 1.0 if ra == a0 else 0.0
        q = 1.0 if rb == a0 else 0.0
        return {
            "equilibrium_type": "pure" if len(pure) == 1 else "pure_multiple",
            "p": p,
            "q": q,
            ROAD_A: {a0: p, a1: 1.0 - p},
            ROAD_B: {a0: q, a1: 1.0 - q},
            "pure_equilibria": pure,
        }

    return {
        "equilibrium_type": "degenerate_mixed",
        "p": 0.5,
        "q": 0.5,
        ROAD_A: {a0: 0.5, a1: 0.5},
        ROAD_B: {a0: 0.5, a1: 0.5},
        "pure_equilibria": pure,
    }


def choose_mixed_strategy(prob_distribution, actions=DEFAULT_ACTIONS, rng=None):
    """Select an action probabilistically (Roulette Wheel Selection)."""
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


def evaluate_traffic_game(payoff_matrix, belief_tracker=None, actions=DEFAULT_ACTIONS, rng=None):
    """Integration wrapper returning beliefs, expected payoffs, MSNE, and sampled actions."""
    tracker = belief_tracker or BeliefTracker(actions=actions)
    belief_a_on_b = tracker.get_belief(ROAD_A)
    belief_b_on_a = tracker.get_belief(ROAD_B)

    expected_payoffs = {
        ROAD_A: calculate_expected_payoffs(payoff_matrix, belief_a_on_b, player=ROAD_A, actions=actions),
        ROAD_B: calculate_expected_payoffs(payoff_matrix, belief_b_on_a, player=ROAD_B, actions=actions),
    }

    nash = compute_mixed_nash_equilibrium(payoff_matrix, actions=actions)

    actions_chosen = {
        ROAD_A: choose_mixed_strategy(nash[ROAD_A], actions=actions, rng=rng),
        ROAD_B: choose_mixed_strategy(nash[ROAD_B], actions=actions, rng=rng),
    }

    return {
        "belief_A_on_B": belief_a_on_b,
        "belief_B_on_A": belief_b_on_a,
        "expected_payoffs": expected_payoffs,
        "mixed_nash_probs": nash,
        "actions": actions_chosen,
    }


if __name__ == "__main__":
    tracker = BeliefTracker()
    tracker.update(ROAD_B, "REQUEST_GREEN")
    tracker.update(ROAD_B, "REQUEST_GREEN")
    tracker.update(ROAD_B, "YIELD")

    result = evaluate_traffic_game(PLACEHOLDER_PAYOFF_MATRIX, belief_tracker=tracker)
    print("Belief A on B:", result["belief_A_on_B"])
    print("Expected Payoffs:", result["expected_payoffs"])
    print("Mixed Nash:", result["mixed_nash_probs"])
    print("Chosen Actions:", result["actions"])
