"""Tests for interpolation: drawing positions between the last two states."""

import pytest

from app.interpolate import interpolate, lerp
from sim.state import Body, State
from sim.vec2 import Vec2


def body_at(x: float, y: float) -> Body:
    """A body at (x, y), standing still."""
    return Body(pos=Vec2(x, y), vel=Vec2(0, 0), radius=0.4)


def make_prev() -> State:
    """The earlier of two states, one tick apart."""
    return State(tick=10, ball=body_at(10, 0), attacker=body_at(0, 20), defender=body_at(-4, 8))


def make_curr() -> State:
    """The later of two states, one tick apart."""
    return State(tick=11, ball=body_at(11, 0), attacker=body_at(0, 18), defender=body_at(-2, 8))


PREV = make_prev()
CURR = make_curr()


def test_lerp_endpoints_and_middle() -> None:
    """lerp at 0 is the start, at 1 the end, at 0.5 halfway."""
    a, b = Vec2(10, 0), Vec2(11, 4)
    assert lerp(a, b, 0.0) == a
    assert lerp(a, b, 1.0) == b
    assert lerp(a, b, 0.5) == Vec2(10.5, 2)


def test_alpha_zero_draws_previous_positions() -> None:
    """At alpha 0 every body is drawn where it was in the previous state."""
    drawn = interpolate(PREV, CURR, 0.0)
    assert drawn.ball.pos == PREV.ball.pos
    assert drawn.attacker.pos == PREV.attacker.pos
    assert drawn.defender.pos == PREV.defender.pos


def test_alpha_one_draws_current_positions() -> None:
    """At alpha 1 every body is drawn where it is in the current state."""
    drawn = interpolate(PREV, CURR, 1.0)
    assert drawn.ball.pos == CURR.ball.pos
    assert drawn.attacker.pos == CURR.attacker.pos
    assert drawn.defender.pos == CURR.defender.pos


def test_alpha_half_draws_the_middle() -> None:
    """At alpha 0.5 every body is drawn halfway between the two states."""
    drawn = interpolate(PREV, CURR, 0.5)
    assert drawn.ball.pos.x == pytest.approx(10.5)
    assert drawn.attacker.pos.y == pytest.approx(19)
    assert drawn.defender.pos.x == pytest.approx(-3)


def test_interpolate_changes_neither_state() -> None:
    """Interpolation only reads; both states equal fresh copies afterwards."""
    prev, curr = make_prev(), make_curr()
    interpolate(prev, curr, 0.3)
    assert prev == make_prev()
    assert curr == make_curr()
