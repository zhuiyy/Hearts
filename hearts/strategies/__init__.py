"""Computer strategies shared by evaluation and the web arena."""

from importlib import import_module


STRATEGY_LABELS = {
    "random": "Random",
    "win7": "win7",
    "rubis_v1": "Rubis V1",
    "rubis_v1_5": "Rubis V1.5",
    "rubis_v1_6": "Rubis V1.6",
    "moon": "Moon",
    "mad_rubis_v1": "Mad Rubis V1",
    "greedy_rubis_v1": "Greedy Rubis V1",
    "anti_moon_rubis": "Anti-Moon Rubis",
}

TABLE_FREE_STRATEGIES = {"random", "win7"}


def strategy_factory(name: str):
    """Load only selected strategies so Random and win7 work without NumPy."""
    if name not in STRATEGY_LABELS:
        raise ValueError(f"unknown computer strategy: {name}")
    return import_module(f"{__name__}.{name}.API").create_strategy
