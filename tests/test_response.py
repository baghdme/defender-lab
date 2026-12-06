"""Tests for collision response (P2, task T2.3).

For each contact found by detection, bodies are pushed apart by the overlap and the part
of their velocity still moving into each other is reversed and scaled by the bounciness
(0 for players, 0.5 for the ball off a player, 0.7 for the ball off a post).
"""

import numpy as np
import pytest

from sim.collide import find_contacts, post_positions, resolve_contacts
from sim.config import Config
from sim.state import Body, Intent, Intents, State
from sim.step import step
from sim.vec2 import Vec2

CONFIG = Config(run_off=0.0)
"""The P2 edge rules: players stopped exactly at the lines. The 2 m run-off strip
(added in P4) is tested in test_rules.py."""
R = CONFIG.player_radius
BALL_R = CONFIG.ball_radius
STEPS_PER_SECOND = round(1 / CONFIG.dt)
EPS = 1e-9


def body(x: float, y: float, vx: float = 0.0, vy: float = 0.0, radius: float = R) -> Body:
    """A body at (x, y) moving at (vx, vy)."""
    return Body(pos=Vec2(x, y), vel=Vec2(vx, vy), radius=radius)


def ball(x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> Body:
    """The ball at (x, y) moving at (vx, vy)."""
    return body(x, y, vx, vy, radius=BALL_R)


def make_state(ball_body: Body, attacker: Body, defender: Body) -> State:
    """A state with the given bodies."""
    return State(tick=0, ball=ball_body, attacker=attacker, defender=defender)


def resolve(state: State) -> State:
    """Detect, then resolve, the contacts in a state."""
    return resolve_contacts(state, find_contacts(state, CONFIG), CONFIG)


def run(state: State, intents: Intents, steps: int) -> list[State]:
    """Step the same intents `steps` times; return every new state in order."""
    rng = np.random.default_rng(0)
    states = []
    for _ in range(steps):
        state, _ = step(state, intents, rng, CONFIG)
        states.append(state)
    return states


FAR_ATTACKER = body(-20, 30)
FAR_BALL = ball(20, 30)


# --- Ball bounces ------------------------------------------------------------------------


def test_ball_off_a_standing_player_comes_back_at_half_speed() -> None:
    """A 10 m/s ball into a standing player comes back at 5 m/s; the player does not move."""
    defender = body(0, 10)
    state = make_state(ball(0, 10.45, vy=-10), FAR_ATTACKER, defender)
    new = resolve(state)
    assert new.ball.vel.x == pytest.approx(0)
    assert new.ball.vel.y == pytest.approx(5)
    assert new.defender == defender


def test_running_player_knocks_a_still_ball_ahead_faster() -> None:
    """A player at 6 m/s into a still ball sends it off at 6 × (1 + 0.5) = 9 m/s."""
    defender = body(0, 10, vy=6)
    state = make_state(ball(0, 10.45), FAR_ATTACKER, defender)
    new = resolve(state)
    assert new.ball.vel.y == pytest.approx(9)
    assert new.defender.vel == Vec2(0, 6)


def test_ball_off_a_post_comes_back_at_seven_tenths() -> None:
    """A 10 m/s ball straight into a post comes back at 7 m/s."""
    _, right = post_positions(CONFIG)
    state = make_state(ball(right.x - 0.15, 0, vx=10), FAR_ATTACKER, body(0, 10))
    new = resolve(state)
    assert new.ball.vel.x == pytest.approx(-7)
    assert new.ball.vel.y == pytest.approx(0)


def test_ball_is_pushed_out_of_what_it_hit() -> None:
    """After resolving, the ball no longer overlaps the player."""
    state = make_state(ball(0, 10.45, vy=-10), FAR_ATTACKER, body(0, 10))
    new = resolve(state)
    assert (new.ball.pos - new.defender.pos).length() >= R + BALL_R - EPS


def test_ball_off_a_player_in_a_full_step() -> None:
    """Through step(): a 16 m/s ball reaching a standing player bounces back at about 8 m/s.

    Since P3 a loose ball under 12 m/s is collected instead (see test_dribble.py), so this
    uses a ball too fast to control. The 10 m/s to 5 m/s rule itself is tested above on
    `resolve_contacts`. Friction and drag take a little speed off, so it is just under 8.
    """
    state = make_state(ball(0, 10 + R + BALL_R + 0.1, vy=-16), FAR_ATTACKER, body(0, 10))
    still = Intents(attacker=Intent(), defender=Intent())
    states = run(state, still, steps=5)
    bounced = next(s for s in states if s.ball.vel.y > 0)
    assert bounced.ball.vel.length() == pytest.approx(8, rel=0.01)
    assert bounced.possession is None


# --- Players -----------------------------------------------------------------------------


def test_player_running_into_a_still_player_pushes_it_without_bouncing() -> None:
    """At 8 m/s into a still player: both end at 4 m/s together, exactly apart."""
    state = make_state(FAR_BALL, body(0, 10.7), body(0, 10, vy=8))
    new = resolve(state)
    assert new.defender.vel.y == pytest.approx(4)
    assert new.attacker.vel.y == pytest.approx(4)
    assert (new.attacker.pos - new.defender.pos).length() == pytest.approx(2 * R)


def test_bodies_already_moving_apart_keep_their_velocities() -> None:
    """Overlapping but separating: pushed apart, velocities left alone."""
    state = make_state(FAR_BALL, body(0, 10.7, vy=3), body(0, 10, vy=-3))
    new = resolve(state)
    assert new.attacker.vel == Vec2(0, 3)
    assert new.defender.vel == Vec2(0, -3)
    assert (new.attacker.pos - new.defender.pos).length() == pytest.approx(2 * R)


def test_player_running_into_a_post_stops_pushing_into_it() -> None:
    """The part of the velocity into the post is removed; the player is pushed out."""
    left, _ = post_positions(CONFIG)
    defender = body(left.x + 0.15, R + 0.01, vx=-5)  # touching the post, not the goal line
    state = make_state(FAR_BALL, FAR_ATTACKER, defender)
    (contact,) = find_contacts(state, CONFIG)
    new = resolve(state)
    assert new.defender.vel.dot(contact.normal) == pytest.approx(0, abs=EPS)
    distance = (new.defender.pos - left).length()
    assert distance >= R + CONFIG.post_radius - EPS


def test_player_past_an_edge_is_put_back_and_stops_moving_out() -> None:
    """A player 0.2 m past the right edge, still running out, ends inside and stopped."""
    state = make_state(FAR_BALL, FAR_ATTACKER, body(33.8, 10, vx=5, vy=2))
    new = resolve(state)
    assert new.defender.pos.x + R == pytest.approx(34)
    assert new.defender.vel == Vec2(0, 2)


# --- Over many steps ---------------------------------------------------------------------


def test_players_running_at_each_other_never_end_a_step_overlapping() -> None:
    """Head on for 3 s: after every step they are at least 0.8 m apart."""
    state = make_state(FAR_BALL, body(0, 14), body(0, 10))
    intents = Intents(attacker=Intent(move=Vec2(0, -1)), defender=Intent(move=Vec2(0, 1)))
    for s in run(state, intents, steps=3 * STEPS_PER_SECOND):
        assert (s.attacker.pos - s.defender.pos).length() >= 2 * R - EPS


def test_players_never_leave_the_area() -> None:
    """Running into the right edge and the far edge for 3 s, the body stays inside."""
    state = make_state(FAR_BALL, body(30, 31), body(30, 3))
    intents = Intents(attacker=Intent(move=Vec2(1, 1)), defender=Intent(move=Vec2(1, -1)))
    for s in run(state, intents, steps=3 * STEPS_PER_SECOND):
        for p in (s.attacker, s.defender):
            assert -34 - EPS <= p.pos.x - R and p.pos.x + R <= 34 + EPS
            assert -EPS <= p.pos.y - R and p.pos.y + R <= 35 + EPS


def test_player_running_into_a_post_never_ends_a_step_overlapping_it() -> None:
    """Running sideways along the goal line into the right post for 3 s."""
    _, right = post_positions(CONFIG)
    state = make_state(FAR_BALL, FAR_ATTACKER, body(right.x - 3, R + 0.02))
    intents = Intents(attacker=Intent(), defender=Intent(move=Vec2(1, 0)))
    for s in run(state, intents, steps=3 * STEPS_PER_SECOND):
        assert (s.defender.pos - right).length() >= R + CONFIG.post_radius - EPS


def test_ball_can_still_leave_the_area() -> None:
    """Nothing stops the ball at an edge."""
    state = make_state(ball(33, 20, vx=10), FAR_ATTACKER, body(0, 10))
    still = Intents(attacker=Intent(), defender=Intent())
    states = run(state, still, steps=STEPS_PER_SECOND)
    assert states[-1].ball.pos.x > 34
