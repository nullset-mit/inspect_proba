"""Small operations on probabilities that every method needs: making them sum
to one and keeping them inside [0, 1]."""


def normalised(probabilities: dict[str, float]) -> dict[str, float]:
    """Probabilities clipped at zero and scaled to sum to one (uniform if all zero)."""
    clipped = {option: max(0.0, value) for option, value in probabilities.items()}
    total = sum(clipped.values())
    if total == 0:
        return {option: 1 / len(clipped) for option in clipped}
    return {option: value / total for option, value in clipped.items()}


def clipped_to_unit_interval(probability: float) -> float:
    """A probability forced into [0, 1], for models that state 1.2 or -0.1."""
    return min(1.0, max(0.0, probability))
