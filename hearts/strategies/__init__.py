"""Computer strategies shared by evaluation and the web arena."""

from importlib import import_module


V16_VARIANTS = {
    "mad_rubis_v1_6": "Mad Rubis V1.6",
    "anti_moon_rubis_v1_6": "Anti-Moon Rubis V1.6",
    "moon_v1_6": "Moon V1.6",
    "greedy_rubis_v1_6": "Greedy Rubis V1.6",
}
V15_TABLE_STRATEGIES = {"rubis_v1_5", "rubis_v1_6", *V16_VARIANTS}

STRATEGY_LABELS = {
    "random": "Random",
    "win7": "win7",
    "learner": "learner",
    "rubis_v1": "Rubis V1",
    "rubis_v1_5": "Rubis V1.5",
    "rubis_v1_6": "Rubis V1.6",
    "moon": "Moon",
    "mad_rubis_v1": "Mad Rubis V1",
    "greedy_rubis_v1": "Greedy Rubis V1",
    "anti_moon_rubis": "Anti-Moon Rubis",
    **V16_VARIANTS,
}

TABLE_FREE_STRATEGIES = {"random", "win7", "learner"}


def strategy_factory(name: str):
    """Load only selected strategies so Random and win7 work without NumPy."""
    if name not in STRATEGY_LABELS:
        raise ValueError(f"unknown computer strategy: {name}")
    if name in V16_VARIANTS:
        from .rubis_v2.variants import VARIANTS
        return VARIANTS[name]
    return import_module(f"{__name__}.{name}.API").create_strategy
