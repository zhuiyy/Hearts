"""Computer strategies shared by evaluation and the web arena."""

from importlib import import_module


V16_VARIANTS = {
    "mad_rubis": "Mad Rubis",
    "anti_moon_rubis": "Anti-Moon Rubis",
    "moon": "Moon",
    "greedy_rubis": "Greedy Rubis",
}
V15_TABLE_STRATEGIES = {"rubis_v1_5", "rubis_v1_6", "cypher", *V16_VARIANTS}

STRATEGY_LABELS = {
    "random": "Random",
    "win7": "Win7",
    "learner": "learner",
    "rubis_v1": "Rubis V1",
    "rubis_v1_5": "Rubis V1.5",
    "rubis_v1_6": "Rubis V1.6",
    **V16_VARIANTS,
    "cypher": "Cypher",
}

TABLE_FREE_STRATEGIES = {"random", "win7", "learner"}


def strategy_factory(name: str):
    """Load only selected strategies so Random and win7 work without NumPy."""
    if name not in STRATEGY_LABELS:
        raise ValueError(f"unknown computer strategy: {name}")
    return import_module(f"{__name__}.{name}.API").create_strategy
