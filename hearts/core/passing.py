from collections.abc import Sequence

from .card import Card
from .history import PassRecord
from .rules import PassDirection, RuleSet
from .observation import DealPhase
from .state import DealState


class Pass:
    @staticmethod
    def execute(
        state: DealState, rules: RuleSet, selections: Sequence[tuple[Card, ...]],
    ) -> tuple[PassRecord, ...]:
        if state.phase != DealPhase.PASSING or state.passing:
            raise ValueError("deal is not awaiting passing")
        direction = state.pass_direction
        if direction == PassDirection.HOLD or rules.passing.pass_count == 0:
            raise ValueError("passing is disabled for this deal")
        if direction != rules.passing.direction_for(state.deal_number):
            raise ValueError("passing direction conflicts with rules")
        if len(selections) != 4:
            raise ValueError("four passing selections are required")

        records = []
        for player, cards in zip(state.players, selections, strict=True):
            if not isinstance(cards, tuple) or len(cards) != rules.passing.pass_count:
                raise ValueError(f"seat {player.seat} selected an incorrect number of cards")
            if any(not isinstance(card, Card) or card not in player.hand for card in cards):
                raise ValueError(f"seat {player.seat} selected a card outside its hand")
            if len(set(cards)) != len(cards):
                raise ValueError(f"seat {player.seat} selected duplicate cards")
            records.append(PassRecord(state.deal_number, player.seat, direction.receiver(player.seat), cards))

        for record in records:
            for card in record.cards:
                state.players[record.sender].hand.remove(card)
        for record in records:
            for card in record.cards:
                state.players[record.receiver].hand.add(card)
        state.passing = tuple(records)
        state.phase = DealPhase.READY
        return state.passing
