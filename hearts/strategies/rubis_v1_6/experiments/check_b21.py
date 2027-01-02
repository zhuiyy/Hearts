"""Replay historical B2.1 against A on the 12 ace discards and two other losses."""

from itertools import product
import json

from hearts.core.card import Suit
from hearts.core.observation import PrivateObservation
from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX, DealMemory
from hearts.evaluation.experiments.e05.analysis import replay
from .. import tournament as panel
from ..API import RubisV16, lone_collector
from . import win7_fresh


ORIGINAL = ("2-09-WRWR-0", "3-10-WRRR-3")
FRESH = (
    "1-07-WWRR-3", "1-11-WRWR-0", "1-11-WRWR-2", "2-04-WRWR-3",
    "2-07-RWWW-3", "3-05-WWRR-1", "3-07-WRWR-0", "3-07-WRWR-2",
    "4-01-WRRR-2", "4-04-WRWR-1", "3-01-RWWW-0", "1-11-RWWW-2",
)


def _can_complete(owners: dict[int, int], capacities: list[int]) -> bool:
    # Hall's condition for the unplayed cards and the four seats' remaining slots.
    if not all(owners.values()):
        return False
    for subset in range(1, 15):
        slots = sum(n for seat, n in enumerate(capacities) if subset & (1 << seat))
        if sum(not (mask & ~subset) for mask in owners.values()) > slots:
            return False
    return True


def _collector_can_win(obs: PrivateObservation, memory: DealMemory, collector: int) -> bool:
    """Check legal continuations of a discard using only the acting seat's information."""
    trick = obs.public.tricks[-1]
    top = max((p for p in trick.plays if p.card.suit == trick.lead_suit),
              key=lambda p: p.card.rank)
    later = [(obs.seat + j) % 4 for j in range(1, 4 - len(trick.plays))]
    if collector not in later and top.seat != collector:
        return False
    if not later:
        return True

    owners = {i: mask for i, mask in enumerate(memory.possible_owners) if mask}
    suit = [i for i in owners if CARDS[i].suit == trick.lead_suit]
    # At most two players are left. None represents a void, regardless of discard.
    options = []
    for seat in later:
        cards = [i for i in suit if owners[i] & (1 << seat)]
        if seat == collector:
            options.append([i for i in cards if CARDS[i].rank > top.card.rank])
        else:
            options.append([None, *cards])
    for replies in product(*options):
        played = {seat: i for seat, i in zip(later, replies) if i is not None}
        if len(set(played.values())) != len(played):
            continue
        ranks = {seat: CARDS[i].rank for seat, i in played.items()}
        ranks[top.seat] = top.card.rank
        if max(ranks, key=ranks.get) != collector:
            continue
        possible = owners.copy()
        for seat, card in zip(later, replies):
            if card is None:
                for i in suit:
                    possible[i] &= ~(1 << seat)
            else:
                possible[card] = 1 << seat
        if _can_complete(possible, memory.remaining_counts):
            return True
    return False


class HistoricalB21(RubisV16):
    """B2.1 protected only after the queen settled and only with a lower heart."""

    def __init__(self, **parameters):
        super().__init__(keep_max=False, **parameters)

    def choose_play(self, observation):
        card = super().choose_play(observation)
        scores = self.last_scores
        collector = lone_collector(observation)
        if scores and collector is not None:
            self.last_scores = _keep_b21(observation, self.memory, scores, collector)
            return self.last_scores[0].card
        return card


def _keep_b21(obs, memory, scores, collector):
    trick = obs.public.tricks[-1]
    card = scores[0].card
    if not trick.plays or trick.lead_suit == Suit.HEARTS or card.suit != Suit.HEARTS:
        return scores
    hearts = sorted((s for s in scores if s.card.suit == Suit.HEARTS), key=lambda s: s.card.rank)
    if len(hearts) >= 2 and card == hearts[-1].card:
        if scores[0].break_probability < 1 or _collector_can_win(obs, memory, collector):
            i = scores.index(hearts[-2])
            return (scores[i], *scores[:i], *scores[i + 1:])
    return scores


def check(root, name):
    b, n, layout, rotation = name.split("-")
    key = int(b), int(n), layout, int(rotation)
    archived = panel.read(panel.path_for(root, "win7", *key))
    passes = {}
    control = panel.play("win7", *key, passes)
    if json.loads(json.dumps(control)) != archived:
        raise ValueError(f"{name} A differs from the archive")

    deal = panel.make_deal("win7", *key, passes, rubis=HistoricalB21)
    edits = []
    for i in range(52):
        seat = deal.state.current_seat
        policy = deal.players[seat].strategy
        deal.play_next()
        if not isinstance(policy, panel.PairedPlayer) or not policy.agent.last_scores:
            continue
        scores = policy.agent.last_scores
        chosen = CARD_INDEX[scores[0].card]
        base = CARD_INDEX[min(scores, key=lambda s: (s.loss, CARD_INDEX[s.card])).card]
        if chosen != base:
            edits.append([i // 4 + 1, seat, base, chosen])
    deal.settle()
    result = panel.e05.record(deal.history)
    result["scores"] = list(result["scores"])
    replay(result)
    if any(result[k] != archived[k] for k in ("seed", "number", "direction", "passes")):
        raise ValueError(f"{name} deck or exchange changed")
    if bool(edits) != (result["tricks"] != archived["tricks"]):
        raise ValueError(f"{name} unexplained play change")
    print(json.dumps(dict(batch=panel.SEED, case=name, order=panel.e05.seats(*key[2:]),
                          before=archived["scores"], edits=edits, result=result)), flush=True)


if __name__ == "__main__":
    for root, cases in ((panel.ROOT, ORIGINAL), (win7_fresh.ROOT, FRESH)):
        if root == win7_fresh.ROOT:
            win7_fresh.configure()
        if not panel.matches_panel(json.loads((root / "config.json").read_text(encoding="utf-8"))):
            raise ValueError("unexpected A snapshot")
        for case in cases:
            check(root, case)
