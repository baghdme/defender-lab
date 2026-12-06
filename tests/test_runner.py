"""Tests for the defender bots, one attack without a window, and the runner (P5, T5.1)."""

import numpy as np
import pytest

from sim.attack import AttackResult, attack_setup, play_attack, step_rng
from sim.bots import BOTS, jockeys, presses, stands
from sim.config import Config
from sim.state import Body, Intent, State
from sim.vec2 import Vec2
from tools.run import run_attacks, summarise

CONFIG = Config()
R = CONFIG.player_radius


def state(defender: Vec2, ball: Vec2 = Vec2(0, 20), possession: str | None = "attacker") -> State:
    """The attacker at (0, 20.5) with the ball, and the defender at `defender`."""
    return State(
        tick=0,
        ball=Body(pos=ball, vel=Vec2(0, 0), radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(0, 20.5), vel=Vec2(0, 0), radius=R),
        defender=Body(pos=defender, vel=Vec2(0, 0), radius=R),
        possession=possession,
    )


# --- The bots ------------------------------------------------------------------------------


def test_the_three_bots_are_named() -> None:
    """The runner picks a bot by name."""
    assert {"stands": stands, "jockeys": jockeys, "presses": presses}.items() <= BOTS.items()


def test_stands_does_nothing() -> None:
    """No movement, no tackle."""
    assert stands(state(Vec2(5, 10)), CONFIG) == Intent()


def test_jockeys_heads_goal_side_at_half_speed_and_never_tackles() -> None:
    """Its spot is 2 m from the ball toward the middle of the goal: (0, 18) here."""
    intent = jockeys(state(Vec2(4, 18)), CONFIG)
    assert intent.move.length() == pytest.approx(0.5)
    assert intent.move.normalized().x == pytest.approx(-1)  # straight across to (0, 18)
    assert not jockeys(state(Vec2(0.3, 19.5)), CONFIG).tackle


def test_presses_runs_at_the_ball_and_tackles_only_within_0_6_m() -> None:
    """Full speed at the ball; a tackle at 0.5 m but not at 0.8 m, and never on a loose ball."""
    far = presses(state(Vec2(0, 15)), CONFIG)
    assert far.move == Vec2(0, 1) and not far.tackle
    assert presses(state(Vec2(0, 19.5)), CONFIG).tackle
    assert not presses(state(Vec2(0, 19.2)), CONFIG).tackle
    assert not presses(state(Vec2(0, 19.5), possession=None), CONFIG).tackle


# --- One attack ----------------------------------------------------------------------------


def test_the_game_and_the_runner_set_up_attacks_the_same_way() -> None:
    """The window imports the same setup code, so attack n starts identically in both."""
    import app.game

    assert app.game.attack_setup is attack_setup
    assert app.game.step_rng is step_rng


def test_same_seed_and_number_give_the_same_attack() -> None:
    """Result, step count and final hash repeat exactly; other numbers give other attacks."""
    first = play_attack(0, 3, presses, CONFIG)
    assert isinstance(first, AttackResult)
    assert play_attack(0, 3, presses, CONFIG) == first
    others = {play_attack(0, n, presses, CONFIG).final_hash for n in range(1, 9)}
    assert len(others) == 8


def test_every_attack_ends_by_the_time_limit() -> None:
    """Even against a defender who stands still, an attack never runs past 20 s."""
    limit = round(CONFIG.attack_time_limit / CONFIG.dt)
    for n in range(1, 21):
        assert play_attack(0, n, stands, CONFIG).steps <= limit


# --- The runner ----------------------------------------------------------------------------


def test_two_cores_give_exactly_the_same_results_as_one() -> None:
    """Attacks are split across processes and put back in order."""
    one = run_attacks("jockeys", attacks=12, seed=5, cores=1, config=CONFIG)
    two = run_attacks("jockeys", attacks=12, seed=5, cores=2, config=CONFIG)
    assert one == two


def test_summary_counts_every_attack() -> None:
    """Defended + conceded + missed = attacks, and the reasons add up too."""
    results = run_attacks("presses", attacks=15, seed=1, cores=1, config=CONFIG)
    score = summarise(results)
    assert score.played == 15
    assert sum(score.by_reason.values()) == 15
    assert sum(r.steps for r in results) > 0
    np.testing.assert_equal(score.finished, True)
