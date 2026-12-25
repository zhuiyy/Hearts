"""Evaluate the current trick by rolling out private, frozen V1 replies."""

from dataclasses import replace
from random import Random

import numpy as np

from hearts.core.history import PassRecord
from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import PassDirection, RuleSet
from hearts.core.trick import CardPlay, TrickRecord
from ..rubis_v1.API import RubisV1
from ..rubis_v1.memory import CARDS, CARD_INDEX
from ..rubis_v1.playing import PlayScore, TrickRisk
from ..rubis_v1.sampling import sample_allocations


def sample_passes(obs, hands, rng):
    """Complete hidden exchanges from *post*-pass ownership, including played cards."""
    public = obs.public
    direction = public.pass_direction
    count = public.ruleset.passing.pass_count
    if direction == PassDirection.HOLD or count == 0:
        return ()
    known = {p.sender: p for p in obs.pass_history if p.deal_number == public.deal_number}
    original = [list(hand) for hand in hands]
    for trick in public.tricks:
        for play in trick.plays:
            original[play.seat].append(play.card)
    for sender in range(4):
        receiver = direction.receiver(sender)
        if sender not in known:
            # No evidence about which of the recipient's cards was transferred.
            cards = tuple(rng.sample(original[receiver], count))
            known[sender] = PassRecord(public.deal_number, sender, receiver, cards)
    return tuple(known[s] for s in range(4))


def world(obs, owners, rng):
    hands = tuple(tuple(CARDS[k] for k in np.flatnonzero(owners == seat)) for seat in range(4))
    passes = sample_passes(obs, hands, rng)
    histories = tuple(tuple(p for p in passes if seat in (p.sender, p.receiver)) for seat in range(4))
    return hands, histories, tuple(rng.getrandbits(64) for _ in range(4))


def finish_trick(obs, candidate, scenario):
    hands, histories, seeds = scenario
    public = obs.public
    rules = public.ruleset
    current = public.tricks[-1]
    plays = current.plays + (CardPlay(obs.seat, candidate),)
    while len(plays) < 4:
        partial = TrickRecord(current.leader, plays)
        seat = partial.next_seat
        tricks = public.tricks[:-1] + (partial,)
        hand = hands[seat]
        legal = rules.get_legal_cards(hand, rules.play_context(tricks))
        if len(legal) == 1:
            reply = legal[0]
        else:
            # A fresh V1 reconstructs memory from the acting seat's information.
            # It cannot see other hands, the outer allocation or future actions.
            state = replace(public, current_seat=seat, tricks=tricks)
            private = PrivateObservation(state, seat, hand, histories[seat], legal)
            reply = RubisV1(seed=seeds[seat]).choose_play(private)
        plays += (CardPlay(seat, reply),)
    winner = rules.get_trick_winner(TrickRecord(current.leader, plays))
    penalty = sum(rules.scoring.points(p.card) for p in plays)
    return winner, penalty % 13, penalty // 13


def trick_risks(obs, candidate, worlds):
    totals = np.zeros((4, 3))
    for scenario in worlds:
        winner, hearts, pig = finish_trick(obs, candidate, scenario)
        totals[winner] += (1, hearts, pig)
    return tuple(TrickRisk(*map(float, row)) for row in totals / len(worlds))


class PlayingV15:
    def __init__(self, risk, samples=256, rollouts=16):
        if not 1 <= rollouts <= samples:
            raise ValueError("require 1 <= rollouts <= samples")
        self.risk = risk
        self.samples = samples
        self.rollouts = rollouts

    def evaluate(self, observation, memory, rng: Random):
        public = observation.public
        seat = observation.seat
        if public.phase != DealPhase.PLAYING or public.current_seat != seat:
            raise ValueError("expected the acting player's observation")
        if public.ruleset.play != RuleSet().play or public.ruleset.scoring != RuleSet().scoring:
            raise ValueError("Rubis V1.5 requires standard play and scoring")
        memory.update(observation)
        owners = sample_allocations(memory, seat, self.samples, rng)
        # Matched allocations and per-opponent seeds reduce comparison noise.
        if len(public.tricks[-1].plays) == 3:
            worlds = [((), (), ())]
        else:
            worlds = [world(observation, row, rng) for row in owners[:self.rollouts]]
        results = []
        for card in sorted(observation.legal_cards, key=CARD_INDEX.__getitem__):
            risks = trick_risks(observation, card, worlds)
            remaining = owners.copy()
            remaining[:, CARD_INDEX[card]] = -1
            h, q = self.risk.estimate(remaining, seat)
            results.append(PlayScore(card, risks, seat, float(h.mean()), float(q.mean())))
        return tuple(sorted(results, key=lambda item: item.loss))
