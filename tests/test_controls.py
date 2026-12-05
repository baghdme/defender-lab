"""Tests for the keyboard controls (P4, task T4.1).

Held arrow keys become a wish to move (Shift halves it, for jockeying), and a Space press
becomes exactly one tackle: it waits for the first simulation step after it and is
given to that step only, however many steps a frame runs.
"""

import numpy as np
import pytest

from app.controls import JOCKEY_SHARE, PressLatch, move_from_keys
from sim.config import Config
from sim.state import Body, Intent, Intents, State
from sim.step import step
from sim.vec2 import Vec2

CONFIG = Config()


# --- Moving ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ((False, False, False, False), Vec2(0, 0)),
        ((True, False, False, False), Vec2(0, 1)),
        ((False, True, False, False), Vec2(0, -1)),
        ((False, False, True, False), Vec2(-1, 0)),
        ((False, False, False, True), Vec2(1, 0)),
        ((True, True, False, False), Vec2(0, 0)),
        ((False, False, True, True), Vec2(0, 0)),
    ],
    ids=["none", "up", "down", "left", "right", "up+down cancel", "left+right cancel"],
)
def test_keys_give_the_right_direction(keys: tuple[bool, bool, bool, bool], expected: Vec2) -> None:
    """Each arrow points its way (up is up the pitch); opposite arrows cancel."""
    assert move_from_keys(*keys, jockey=False) == expected


def test_diagonal_is_full_speed_not_more() -> None:
    """Up and right together: length 1, pointing up and right."""
    move = move_from_keys(True, False, False, True, jockey=False)
    assert move.length() == pytest.approx(1)
    assert move.x == pytest.approx(move.y)


@pytest.mark.parametrize(
    "keys", [(True, False, False, False), (True, False, False, True)], ids=["up", "diagonal"]
)
def test_jockey_halves_the_wish_in_any_direction(keys: tuple[bool, bool, bool, bool]) -> None:
    """With Shift the wish has length 0.5, straight or diagonal (shortened, then halved)."""
    assert move_from_keys(*keys, jockey=True).length() == pytest.approx(JOCKEY_SHARE)


@pytest.mark.parametrize(("jockey", "top"), [(False, 8.0), (True, 4.0)])
def test_shift_halves_the_defenders_top_speed(jockey: bool, top: float) -> None:
    """Through step(), holding a diagonal for 3 s: 8 m/s top speed, or 4 m/s with Shift."""
    state = State(
        tick=0,
        ball=Body(pos=Vec2(30, 30), vel=Vec2(0, 0), radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(-25, 30), vel=Vec2(0, 0), radius=CONFIG.player_radius),
        defender=Body(pos=Vec2(-10, 5), vel=Vec2(0, 0), radius=CONFIG.player_radius),
    )
    move = move_from_keys(True, False, False, True, jockey=jockey)
    intents = Intents(attacker=Intent(), defender=Intent(move=move))
    rng = np.random.default_rng(0)
    speeds = []
    for _ in range(180):
        state, _ = step(state, intents, rng, CONFIG)
        speeds.append(state.defender.vel.length())
    assert max(speeds) == pytest.approx(top)


# --- One press, one tackle -----------------------------------------------------------------


def tackles_in_frames(steps_per_frame: list[int], latch: PressLatch) -> list[bool]:
    """Run frames with the given numbers of steps; return each step's tackle flag."""
    return [latch.take() for steps in steps_per_frame for _ in range(steps)]


@pytest.mark.parametrize("frames", [[1], [3], [0, 1], [0, 0, 3]], ids=["1", "3", "0,1", "0,0,3"])
def test_one_press_gives_exactly_one_tackle(frames: list[int]) -> None:
    """Whether the next frame runs 1 or 3 steps, or first runs none, exactly one step tackles."""
    latch = PressLatch()
    latch.press()
    flags = tackles_in_frames(frames + [3, 3], latch)
    assert flags.count(True) == 1
    assert flags[0] is True


def test_no_press_no_tackle_and_a_second_press_tackles_again() -> None:
    """Nothing pressed: no tackle. Each new press gives one more."""
    latch = PressLatch()
    assert tackles_in_frames([3, 3], latch).count(True) == 0
    latch.press()
    assert tackles_in_frames([2], latch) == [True, False]
    latch.press()
    assert tackles_in_frames([2], latch) == [True, False]
