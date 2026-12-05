"""Tests for `step()`, the only function that moves the world forward.

These are the P1 "done when" checks from docs/SPEC.md that concern the simulation.
"""

import numpy as np
import pytest

from sim.config import Config
from sim.state import Body, Intent, Intents, State, state_hash
from sim.step import step
from sim.vec2 import Vec2

CONFIG = Config()


def make_state() -> State:
    """A fixed starting state: ball rolling toward goal, both players standing."""
    return State(
        tick=300,
        ball=Body(pos=Vec2(0, 20), vel=Vec2(3, -6), radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(0, 25), vel=Vec2(0, 0), radius=CONFIG.player_radius),
        defender=Body(pos=Vec2(1, 12), vel=Vec2(0, 0), radius=CONFIG.player_radius),
    )


def make_intents() -> Intents:
    """Attacker runs straight at goal; defender steps up and to the right."""
    return Intents(attacker=Intent(move=Vec2(0, -1)), defender=Intent(move=Vec2(0.6, 0.8)))


def rng() -> np.random.Generator:
    """A random generator with a fixed seed."""
    return np.random.default_rng(42)


def test_step_moves_bodies_by_velocity_times_dt_and_advances_tick() -> None:
    """One step: ball moves by its velocity × dt, players by intent × max speed × dt."""
    state = make_state()
    new, _ = step(state, make_intents(), rng(), CONFIG)

    dt = CONFIG.dt
    max_speed = CONFIG.player_max_speed
    assert new.tick == state.tick + 1
    assert new.ball.pos == state.ball.pos + state.ball.vel * dt
    assert new.ball.vel == state.ball.vel
    assert new.attacker.vel == Vec2(0, -1) * max_speed
    assert new.attacker.pos == state.attacker.pos + Vec2(0, -1) * max_speed * dt
    assert new.defender.vel == Vec2(0.6, 0.8) * max_speed
    assert new.defender.pos == state.defender.pos + Vec2(0.6, 0.8) * max_speed * dt


def test_step_returns_no_events_in_p1() -> None:
    """Nothing can happen in P1, so the events are an empty tuple."""
    _, events = step(make_state(), make_intents(), rng(), CONFIG)
    assert events == ()


def test_step_does_not_change_its_input() -> None:
    """The state given to step() is equal to a fresh copy afterwards."""
    state = make_state()
    step(state, make_intents(), rng(), CONFIG)
    assert state == make_state()
    assert state_hash(state) == state_hash(make_state())


def test_step_is_deterministic() -> None:
    """The same state, intents and seed give an equal new state and an equal hash."""
    a, _ = step(make_state(), make_intents(), rng(), CONFIG)
    b, _ = step(make_state(), make_intents(), rng(), CONFIG)
    assert a == b
    assert state_hash(a) == state_hash(b)


def test_diagonal_intent_never_exceeds_max_speed() -> None:
    """Holding two directions at once, (1, 1), still gives exactly max speed."""
    intents = Intents(attacker=Intent(move=Vec2(1, 1)), defender=Intent(move=Vec2(-1, -1)))
    new, _ = step(make_state(), intents, rng(), CONFIG)
    assert new.attacker.vel.length() == pytest.approx(CONFIG.player_max_speed)
    assert new.defender.vel.length() == pytest.approx(CONFIG.player_max_speed)


def test_hash_changes_when_any_value_changes() -> None:
    """A different tick, or a tiny change in one position, gives a different hash."""
    base = make_state()
    later = State(tick=301, ball=base.ball, attacker=base.attacker, defender=base.defender)
    nudged_ball = Body(pos=Vec2(1e-12, 20), vel=base.ball.vel, radius=base.ball.radius)
    nudged = State(tick=300, ball=nudged_ball, attacker=base.attacker, defender=base.defender)
    assert state_hash(later) != state_hash(base)
    assert state_hash(nudged) != state_hash(base)
