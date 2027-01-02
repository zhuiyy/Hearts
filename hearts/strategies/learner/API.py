"""Deterministic policy for four-player Hearts."""
from hearts.core.card import Card
from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.results import SettlementChoice
from hearts.core.rules import RuleSet

from .features import CARDS, encode
from .model import Decision, policy


class Learner:
    def analyze(self, observation: PrivateObservation) -> Decision:
        rules = observation.public.ruleset
        if rules.scoring != RuleSet().scoring or rules.play != RuleSet().play:
            raise ValueError("learner requires standard play and scoring")
        return policy().decide(*encode(observation))

    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]:
        if observation.public.phase != DealPhase.PASSING or observation.public.ruleset.passing.pass_count != 3:
            raise ValueError("learner expects a three-card pass")
        return tuple(CARDS[i] for i in self.analyze(observation).choice)

    def choose_play(self, observation: PrivateObservation) -> Card:
        if not observation.legal_cards:
            raise ValueError("Expected an observation with legal plays")
        if len(observation.legal_cards) == 1:
            return observation.legal_cards[0]
        return CARDS[self.analyze(observation).choice[0]]

    def choose_settlement(self, observation: PrivateObservation) -> SettlementChoice:
        scores = observation.public.scores
        if scores[observation.seat] >= min(scores) + 26:
            return SettlementChoice.SUBTRACT_SELF
        return SettlementChoice.ADD_TO_OTHERS


def create_strategy(seed: int | None = None) -> Learner:
    return Learner()
