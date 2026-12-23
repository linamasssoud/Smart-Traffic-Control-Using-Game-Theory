
from itertools import product


def validate_game(actions, payoff_matrix):
    """Validate players, strategies and payoff matrix."""

    if not actions:
        raise ValueError("At least one player is required.")

    players = list(actions.keys())

    for player, strategies in actions.items():
        if not strategies:
            raise ValueError(f"Player {player} has no strategies.")

    expected = set(
        product(*(actions[player] for player in players))
    )

    actual = set(payoff_matrix.keys())

    if expected != actual:
        raise ValueError(
            f"Invalid payoff matrix. "
            f"Missing: {expected - actual}, "
            f"Extra: {actual - expected}"
        )

    for profile, payoffs in payoff_matrix.items():
        if len(payoffs) != len(players):
            raise ValueError(
                f"Profile {profile} must contain "
                f"{len(players)} payoffs."
            )

    return True


def get_best_responses(
    player_index,
    opponents_strategies,
    actions,
    payoff_matrix
):
    """Find the best responses of one player."""

    players = list(actions.keys())
    player = players[player_index]

    candidates = []

    for strategy in actions[player]:
        profile = list(opponents_strategies)
        profile.insert(player_index, strategy)
        profile = tuple(profile)

        candidates.append(
            (strategy, payoff_matrix[profile][player_index])
        )

    best_value = max(value for _, value in candidates)

    return [
        strategy
        for strategy, value in candidates
        if value == best_value
    ]


def is_nash_equilibrium(profile, actions, payoff_matrix):
    """Check whether a strategy profile is a PNE."""

    players = list(actions.keys())

    if profile not in payoff_matrix:
        raise ValueError("Unknown strategy profile.")

    for player_index in range(len(players)):
        opponents = list(profile)
        opponents.pop(player_index)

        best_responses = get_best_responses(
            player_index,
            tuple(opponents),
            actions,
            payoff_matrix
        )

        if profile[player_index] not in best_responses:
            return False

    return True


def find_pure_nash_equilibria(actions, payoff_matrix):
    """Find all pure Nash equilibria."""

    validate_game(actions, payoff_matrix)

    players = list(actions.keys())
    equilibria = []

    for profile in product(
        *(actions[player] for player in players)
    ):
        profile = tuple(profile)

        if is_nash_equilibrium(
            profile, actions, payoff_matrix
        ):
            equilibria.append({
                "strategies": dict(zip(players, profile)),
                "payoffs": payoff_matrix[profile]
            })

    return equilibria
