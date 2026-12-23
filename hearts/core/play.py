from .card import Card
from .observation import DealPhase
from .rules import RuleSet
from .state import DealState
from .trick import CardPlay, Trick


class Play:
    @staticmethod
    def execute(state: DealState, rules: RuleSet, seat: int, card: Card) -> None:
        if state.phase != DealPhase.PLAYING or seat != state.current_seat:
            raise ValueError("card play is out of turn")
        hand = state.players[seat].hand
        context = rules.play_context(state.trick_records())
        if not isinstance(card, Card) or card not in rules.get_legal_cards(hand, context):
            raise ValueError(f"illegal card play at seat {seat}: {card!r}")

        trick = state.tricks[-1]
        hand.remove(card)
        trick.add_play(CardPlay(seat, card))
        if len(trick.plays) == 4:
            winner = rules.get_trick_winner(trick.snapshot())
            trick.finish(winner)
            if len(state.tricks) == 13:
                state.phase = DealPhase.SETTLING
            else:
                state.tricks.append(Trick(winner))
