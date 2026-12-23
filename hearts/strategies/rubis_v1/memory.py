from hearts.core.card import Card, Suit, QUEEN_OF_SPADES
from hearts.core.observation import DealPhase, PrivateObservation


CARDS = tuple(Card(suit, rank) for suit in Suit for rank in range(2, 15))
CARD_INDEX = {card: index for index, card in enumerate(CARDS)}
SUIT_INDEX = {suit: index for index, suit in enumerate(Suit)}
_BIT_SEAT = {1 << seat: seat for seat in range(4)}
_MASK_SEATS = tuple(tuple(seat for seat in range(4) if mask & (1 << seat)) for mask in range(16))


class DealMemory:
    """Current certain card positions, derived solely from a player's observation."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.card_locations = [0] * 52
        self.possible_owners = [15] * 52
        self.void_suits = [0] * 4
        self.remaining_counts = [13] * 4
        self._known_counts = [0] * 4
        self._unknown = set(range(52))
        self._deal_number = None
        self._seat = None
        self._passing = False
        self._processed = 0
        self._hearts_broken = False

    def _assign(self, index: int, seat: int) -> None:
        existing = self.card_locations[index]
        if existing == seat + 1:
            return
        if existing != 0:
            raise ValueError("conflicting known card location")
        self.card_locations[index] = seat + 1
        self.possible_owners[index] = 1 << seat
        self._known_counts[seat] += 1
        self._unknown.remove(index)

    def _exclude(self, index: int, seat: int) -> None:
        if index in self._unknown:
            self.possible_owners[index] &= ~(1 << seat)
        elif self.card_locations[index] == seat + 1:
            raise ValueError("a known card contradicts an inferred exclusion")

    def _mark_void(self, seat: int, suit: Suit) -> None:
        suit_index = SUIT_INDEX[suit]
        if self.void_suits[seat] & (1 << suit_index):
            return
        self.void_suits[seat] |= 1 << suit_index
        for index in range(suit_index * 13, (suit_index + 1) * 13):
            self._exclude(index, seat)

    def _record_play(self, observation: PrivateObservation, trick_number: int, position: int) -> None:
        trick = observation.public.tricks[trick_number - 1]
        play = trick.plays[position]
        seat, card = play.seat, play.card
        rules = observation.public.ruleset.play

        if position and card.suit != trick.lead_suit:
            self._mark_void(seat, trick.lead_suit)
            forbidden_first = (
                (card.suit == Suit.HEARTS and not rules.allow_first_trick_hearts)
                or (card == QUEEN_OF_SPADES and not rules.allow_first_trick_queen_spades)
            )
            if trick_number == 1 and forbidden_first:
                for index in tuple(self._unknown):
                    other = CARDS[index]
                    if ((rules.allow_first_trick_hearts or other.suit != Suit.HEARTS)
                            and (rules.allow_first_trick_queen_spades or other != QUEEN_OF_SPADES)):
                        self._exclude(index, seat)
        elif position == 0 and card.suit == Suit.HEARTS and rules.require_hearts_broken and not self._hearts_broken:
            for suit in Suit:
                if suit != Suit.HEARTS:
                    self._mark_void(seat, suit)

        index = CARD_INDEX[card]
        previous = self.card_locations[index]
        if previous > 0:
            if previous != seat + 1:
                raise ValueError("played card contradicts a known location")
            self._known_counts[seat] -= 1
        elif previous == 0:
            self._unknown.remove(index)
        else:
            raise ValueError("card was already played")
        self.card_locations[index] = -(seat + 1)
        self.possible_owners[index] = 0
        self.remaining_counts[seat] -= 1
        self._processed += 1
        if card.suit == Suit.HEARTS or (card == QUEEN_OF_SPADES and rules.queen_spades_breaks_hearts):
            self._hearts_broken = True

    def _infer_locations(self) -> None:
        while self._unknown:
            capacities = [count - known for count, known in zip(self.remaining_counts, self._known_counts, strict=True)]
            available = sum(1 << seat for seat, capacity in enumerate(capacities) if capacity > 0)
            candidates = [[] for _ in range(4)]
            forced = []
            for index in self._unknown:
                mask = self.possible_owners[index] & available
                if not mask:
                    raise ValueError("unknown card has no possible owner")
                self.possible_owners[index] = mask
                if mask in _BIT_SEAT:
                    forced.append((index, _BIT_SEAT[mask]))
                for seat in _MASK_SEATS[mask]:
                    candidates[seat].append(index)

            if not forced:
                for seat, capacity in enumerate(capacities):
                    if capacity and len(candidates[seat]) == capacity:
                        forced = [(index, seat) for index in candidates[seat]]
                        break
            if not forced:
                return
            for index, seat in forced:
                self._assign(index, seat)

    def update(self, observation: PrivateObservation) -> None:
        public = observation.public
        passing = public.phase == DealPhase.PASSING
        if self._deal_number != public.deal_number or self._seat != observation.seat or (self._passing and not passing):
            self.reset()
            self._deal_number = public.deal_number
            self._seat = observation.seat
            self._passing = passing
            self.possible_owners = [15 ^ (1 << observation.seat)] * 52
            for card in observation.hand:
                self._assign(CARD_INDEX[card], observation.seat)
            for record in observation.pass_history:
                if record.deal_number == public.deal_number and record.sender == observation.seat:
                    for card in record.cards:
                        self._assign(CARD_INDEX[card], record.receiver)

        if passing:
            return
        start_trick, start_position = divmod(self._processed, 4)
        for index in range(start_trick, len(public.tricks)):
            start = start_position if index == start_trick else 0
            for position in range(start, len(public.tricks[index].plays)):
                self._record_play(observation, index + 1, position)
        self._infer_locations()
