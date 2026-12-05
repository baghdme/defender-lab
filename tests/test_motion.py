"""Tests for how bodies speed up and slow down (P2, task T2.1).

Players move their velocity toward what they wish, limited by acceleration and braking.
The ball is slowed by the grass (the same amount every second) and the air (more when
fast). These are P2 "done when" checks from docs/SPEC.md.
"""

import numpy as np
import pytest

from sim.config import Config
from sim.state import Body, Intent, Intents, State
from sim.step import step
from sim.vec2 import Vec2

CONFIG = Config()
STEPS_PER_SECOND = round(1 / CONFIG.dt)
STAND_STILL = Intents(attacker=Intent(), defender=Intent())


def make_state(
    defender_vel: Vec2 = Vec2(0, 0),
    ball_vel: Vec2 = Vec2(0, 0),
) -> State:
    """Players and ball far apart, so nothing touches. Only velocities are chosen."""
    return State(
        tick=0,
        ball=Body(pos=Vec2(-20, 20), vel=ball_vel, radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(20, 30), vel=Vec2(0, 0), radius=CONFIG.player_radius),
        defender=Body(pos=Vec2(0, 10), vel=defender_vel, radius=CONFIG.player_radius),
    )


def defender_wants(move: Vec2) -> Intents:
    """The defender wishes to move; the attacker stands still."""
    return Intents(attacker=Intent(), defender=Intent(move=move))


def run(state: State, intents: Intents, steps: int) -> list[State]:
    """Step the same intents `steps` times; return every new state in order."""
    rng = np.random.default_rng(0)
    states = []
    for _ in range(steps):
        state, _ = step(state, intents, rng, CONFIG)
        states.append(state)
    return states


# --- Players -----------------------------------------------------------------------------


def test_first_step_from_standing_gains_acceleration_times_dt() -> None:
    """From standing, one step of a full wish adds 7 × 1/60 ≈ 0.117 m/s."""
    (new,) = run(make_state(), defender_wants(Vec2(1, 0)), steps=1)
    assert new.defender.vel.x == pytest.approx(CONFIG.player_acceleration * CONFIG.dt)
    assert new.defender.vel.y == 0


def test_full_wish_reaches_max_speed_in_about_1_15_s_and_never_exceeds_it() -> None:
    """8 m/s at 0.117 m/s per step takes 69 steps (about 1.15 s), then stays at 8."""
    states = run(make_state(), defender_wants(Vec2(1, 0)), steps=3 * STEPS_PER_SECOND)
    speeds = [s.defender.vel.length() for s in states]

    assert all(v <= CONFIG.player_max_speed + 1e-9 for v in speeds)
    first_at_max = next(i for i, v in enumerate(speeds) if v == pytest.approx(8, abs=1e-9))
    assert first_at_max + 1 == 69
    assert speeds[-1] == pytest.approx(CONFIG.player_max_speed)


def test_letting_go_at_full_speed_stops_in_about_0_67_s_without_going_backwards() -> None:
    """From 8 m/s, a zero wish brakes at 0.2 m/s per step: stopped after 40 steps."""
    states = run(make_state(defender_vel=Vec2(8, 0)), STAND_STILL, steps=STEPS_PER_SECOND)
    speeds = [s.defender.vel.length() for s in states]

    assert speeds[38] > 0  # still moving after 39 steps
    assert speeds[39] == pytest.approx(0, abs=1e-9)  # stopped after 40 steps
    assert all(s.defender.vel.x >= 0 for s in states)  # never moves backwards
    assert speeds[-1] == 0


def test_stop_distance_is_within_half_a_step_of_the_formula() -> None:
    """Braking from 8 m/s covers speed² / (2 × braking) = 2.67 m, less half a step's travel.

    Each step moves by the new, already reduced velocity (semi-implicit Euler, see
    DECISIONS.md), so the sim stops short of the smooth formula by `speed × dt / 2`
    (about 7 cm). This pins that gap: a change to the movement rule fails here.
    """
    start = make_state(defender_vel=Vec2(8, 0))
    states = run(start, STAND_STILL, steps=STEPS_PER_SECOND)
    distance = states[-1].defender.pos.x - start.defender.pos.x

    formula = 8**2 / (2 * CONFIG.player_braking)
    half_step_travel = 8 * CONFIG.dt / 2
    assert distance == pytest.approx(formula - half_step_travel)
    assert formula - distance <= half_step_travel + 1e-9


def test_half_wish_settles_at_half_max_speed() -> None:
    """A wish of length 0.5 aims at 4 m/s and stays there."""
    states = run(make_state(), defender_wants(Vec2(0, 0.5)), steps=2 * STEPS_PER_SECOND)
    assert states[-1].defender.vel.length() == pytest.approx(CONFIG.player_max_speed / 2)
    assert all(s.defender.vel.length() <= CONFIG.player_max_speed / 2 + 1e-9 for s in states)


def test_slowing_from_full_to_half_wish_uses_braking() -> None:
    """Going from 8 m/s to a half wish (4 m/s) loses 12 × 1/60 = 0.2 m/s per step."""
    (new,) = run(make_state(defender_vel=Vec2(8, 0)), defender_wants(Vec2(0.5, 0)), steps=1)
    assert new.defender.vel.x == pytest.approx(8 - CONFIG.player_braking * CONFIG.dt)


def test_turning_back_brakes_first() -> None:
    """At +8 m/s wishing to go the other way, the first step uses the braking rate."""
    (new,) = run(make_state(defender_vel=Vec2(8, 0)), defender_wants(Vec2(-1, 0)), steps=1)
    assert new.defender.vel.x == pytest.approx(8 - CONFIG.player_braking * CONFIG.dt)


def test_player_moves_by_its_new_velocity_times_dt() -> None:
    """Position moves by the velocity after this step's change, times dt."""
    state = make_state()
    (new,) = run(state, defender_wants(Vec2(0, 1)), steps=1)
    assert new.defender.pos == state.defender.pos + new.defender.vel * CONFIG.dt


# --- Ball --------------------------------------------------------------------------------


def test_first_step_takes_friction_and_drag_off_the_ball() -> None:
    """At 5 m/s the ball loses (1 + 0.015 × 5²) × 1/60 m/s in one step, keeping direction."""
    (new,) = run(make_state(ball_vel=Vec2(5, 0)), STAND_STILL, steps=1)
    expected_drop = (CONFIG.ball_friction + CONFIG.ball_drag * 5**2) * CONFIG.dt
    assert new.ball.vel.x == pytest.approx(5 - expected_drop)
    assert new.ball.vel.y == 0


def test_rolling_ball_slows_every_step_then_stops_at_exactly_zero() -> None:
    """A 5 m/s ball gets slower every step, stops at exactly 0, stays there, never reverses."""
    states = run(make_state(ball_vel=Vec2(3, 4)), STAND_STILL, steps=10 * STEPS_PER_SECOND)
    speeds = [s.ball.vel.length() for s in states]

    stopped_at = speeds.index(0.0)
    moving = [5.0] + speeds[:stopped_at]
    assert all(later < earlier for earlier, later in zip(moving, moving[1:]))
    assert all(v == 0.0 for v in speeds[stopped_at:])
    assert all(s.ball.vel.x >= 0 and s.ball.vel.y >= 0 for s in states)


def test_ball_moves_by_its_new_velocity_times_dt() -> None:
    """Position moves by the velocity after this step's slowing, times dt."""
    state = make_state(ball_vel=Vec2(5, 0))
    (new,) = run(state, STAND_STILL, steps=1)
    assert new.ball.pos == state.ball.pos + new.ball.vel * CONFIG.dt


def test_fast_ball_loses_more_speed_per_step_than_a_slow_one() -> None:
    """Air drag grows with speed, so a 25 m/s ball slows faster than a 5 m/s one."""
    (fast,) = run(make_state(ball_vel=Vec2(25, 0)), STAND_STILL, steps=1)
    (slow,) = run(make_state(ball_vel=Vec2(5, 0)), STAND_STILL, steps=1)
    assert 25 - fast.ball.vel.x > 5 - slow.ball.vel.x


def test_ball_at_rest_stays_at_rest() -> None:
    """A still ball has nothing to slow down and does not move."""
    state = make_state()
    (new,) = run(state, STAND_STILL, steps=1)
    assert new.ball == state.ball
