"""Tests for the session score: 20 attacks, defended and conceded, and a summary."""

from app.session import SessionScore
from sim.rules import Outcome


def test_a_session_counts_20_attacks_and_the_summary_adds_up() -> None:
    """12 defended in three ways, 8 conceded: finished after 20, totals add up."""
    score = SessionScore(attacks=20)
    outcomes = (
        [Outcome("defender", "ball won")] * 6
        + [Outcome("defender", "wide")] * 4
        + [Outcome("defender", "time")] * 2
        + [Outcome("attacker", "goal")] * 8
    )
    for i, outcome in enumerate(outcomes):
        assert not score.finished
        assert score.attack_number == i + 1
        score.record(outcome)
    assert score.finished
    assert (score.defended, score.conceded) == (12, 8)
    assert score.by_reason == {"ball won": 6, "wide": 4, "time": 2, "goal": 8}
    assert sum(score.by_reason.values()) == 20


def test_restart_resets_the_score() -> None:
    """R starts over at attack 1 with nothing counted."""
    score = SessionScore(attacks=20)
    score.record(Outcome("attacker", "goal"))
    score.reset()
    assert (score.attack_number, score.defended, score.conceded) == (1, 0, 0)
    assert score.by_reason == {}


def test_scoreboard_text() -> None:
    """What the top of the screen shows during play."""
    score = SessionScore(attacks=20)
    score.record(Outcome("defender", "ball won"))
    assert score.scoreboard() == "Attack 2 / 20   Defended 1   Conceded 0   Missed 0"


def test_missed_chances_count_for_nobody_but_use_up_an_attack() -> None:
    """A missed chance is neither defended nor conceded, and still counts toward the 20."""
    score = SessionScore(attacks=2)
    score.record(Outcome("nobody", "missed"))
    assert (score.defended, score.conceded, score.missed) == (0, 0, 1)
    assert score.attack_number == 2
    score.record(Outcome("defender", "wide"))
    assert score.finished
    assert score.summary()[2] == "Missed chances 1"


def test_own_goals_count_as_conceded_and_are_named_in_the_summary() -> None:
    """Two goals, one of them an own goal: conceded 2, summary says (1 own goal)."""
    score = SessionScore(attacks=2)
    score.record(Outcome("attacker", "goal"))
    score.record(Outcome("attacker", "own goal"))
    assert score.conceded == 2
    assert score.summary()[1] == "Conceded 2 (1 own goal)"
