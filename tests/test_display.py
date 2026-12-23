from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from hearts.core.card import Card, Suit
from hearts.evaluation import Evaluation, EvaluationConfig, EvaluationMode, StrategySpec
from hearts.evaluation.display import TerminalDisplay, format_card, format_cards
from hearts.strategies.random import create_strategy


class RecordingDisplay(TerminalDisplay):
    def __init__(self, view, stream):
        super().__init__(view, stream=stream)
        self.observations = []

    def on_state(self, public, observations):
        self.observations.extend(observations)
        super().on_state(public, observations)


class DisplayTests(TestCase):
    def config(self, mode=EvaluationMode.FIXED_DEALS):
        return EvaluationConfig(
            mode, 1, tuple(StrategySpec(f"Random {seat}", create_strategy) for seat in range(4)),
            seed=42, save_history=True,
        )

    def test_card_notation(self):
        self.assertEqual(format_card(Card(Suit.HEARTS, 2)), "H2")
        self.assertEqual(format_card(Card(Suit.SPADES, 12)), "SQ")
        self.assertEqual(format_card(Card(Suit.DIAMONDS, 10)), "D10")
        self.assertEqual(format_card(Card(Suit.CLUBS, 14)), "CA")

    def test_all_view_displays_complete_deal_without_changing_results(self):
        config = self.config()
        baseline = Evaluation(config).run()
        stream = StringIO()
        result = Evaluation(config).run(TerminalDisplay("all", stream=stream))
        self.assertEqual(result, baseline)
        output = stream.getvalue()
        history = result.histories[0].deals[0]
        for seat in range(4):
            self.assertIn(f"Seat {seat} hand:", output)
            self.assertIn(f"Seat {seat} legal:", output)
        for record in history.passing:
            self.assertIn(f"Seat {record.sender} -> Seat {record.receiver}: {format_cards(record.cards)}", output)
        self.assertEqual(output.count(" played "), 52)
        self.assertEqual(output.count("Winner: Seat "), 13)
        for trick in history.public.tricks:
            for play in trick.plays:
                self.assertIn(f"Seat {play.seat} played {format_card(play.card)}", output)
        self.assertIn("Scores after settlement:", output)

    def test_single_seat_observer_receives_and_prints_only_visible_private_information(self):
        config = self.config()
        for seat in range(4):
            with self.subTest(seat=seat):
                stream = StringIO()
                observer = RecordingDisplay(f"seat{seat}", stream)
                result = Evaluation(config).run(observer)
                output = stream.getvalue()
                history = result.histories[0].deals[0]
                self.assertTrue(observer.observations)
                self.assertTrue(all(observation.seat == seat for observation in observer.observations))
                self.assertTrue(all(seat in (record.sender, record.receiver)
                                    for observation in observer.observations for record in observation.pass_history))
                self.assertIn(f"Seat {seat} hand:", output)
                self.assertEqual(output.count(f"Seat {seat} legal:"), 13)
                for other in range(4):
                    if other != seat:
                        self.assertNotIn(f"Seat {other} hand:", output)
                        self.assertNotIn(f"Seat {other} legal:", output)
                for record in history.passing:
                    line = f"Seat {record.sender} -> Seat {record.receiver}: {format_cards(record.cards)}"
                    if seat in (record.sender, record.receiver):
                        self.assertIn(line, output)
                    else:
                        self.assertNotIn(line, output)
                self.assertNotIn(str(history.seed), output)
                self.assertEqual(output.count(" played "), 52)
                self.assertEqual(output.count("Winner: Seat "), 13)

    def test_full_game_display_retains_previous_public_history(self):
        config = self.config(EvaluationMode.FIRST_TO_100)
        stream = StringIO()
        observer = RecordingDisplay("seat2", stream)
        result = Evaluation(config).run(observer)
        self.assertEqual(result, Evaluation(config).run())
        history = result.histories[0]
        self.assertEqual(stream.getvalue().count(" played "), 52 * result.trials[0].deal_count)
        self.assertIn("Game complete", stream.getvalue())
        self.assertTrue(any(len(obs.public.deal_history) == len(history.deals) - 1
                            for obs in observer.observations))
        self.assertTrue(all(obs.seat == 2 for obs in observer.observations))

    def test_step_prompts_between_game_events(self):
        stream = StringIO()
        with patch("builtins.input", return_value="") as pause:
            result = Evaluation(self.config()).run(TerminalDisplay("seat0", step=True, stream=stream))
        self.assertEqual(result.trials[0].deal_count, 1)
        self.assertEqual(pause.call_count, 56)
