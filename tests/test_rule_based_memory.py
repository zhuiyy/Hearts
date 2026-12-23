from unittest import TestCase

from hearts.core.deal import Deal
from hearts.core.observation import DealPhase
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.strategies.random.API import create_strategy
from hearts.strategies.rubis_v1.memory import CARDS, DealMemory


class MemoryTests(TestCase):
    def test_certain_locations_and_owner_candidates_match_actual_deals(self):
        rules = RuleSet.standard()
        memories = tuple(DealMemory() for _ in range(4))
        for number in range(1, 9):
            players = tuple(Player(PlayerState(seat), create_strategy(number * 4 + seat)) for seat in range(4))
            deal = Deal(players, rules, number + 100, number)
            deal.deal_cards()
            for seat in range(4):
                memories[seat].update(deal.get_observation(seat))
            if deal.state.phase == DealPhase.PASSING:
                deal.pass_cards()
            deal.start_play()
            while deal.state.phase == DealPhase.PLAYING:
                seat = deal.state.current_seat
                memory = memories[seat]
                memory.update(deal.get_observation(seat))
                played = {play.card: play.seat for trick in deal.state.tricks for play in trick.plays}
                owners = {card: player.seat for player in deal.state.players for card in player.hand}
                for index, card in enumerate(CARDS):
                    location = memory.card_locations[index]
                    if card in played:
                        self.assertEqual(location, -(played[card] + 1))
                    elif location:
                        self.assertEqual(location, owners[card] + 1)
                    else:
                        self.assertTrue(memory.possible_owners[index] & (1 << owners[card]))
                self.assertEqual(memory.remaining_counts, [len(player.hand) for player in deal.state.players])
                deal.play_next()
            for seat, memory in enumerate(memories):
                memory.update(deal.get_observation(seat))
                self.assertTrue(all(location < 0 for location in memory.card_locations))
            deal.settle()
