"""Tests for the ball's whole-path check: no tunnelling (P2, task T2.4).

The ball's straight path within a step is checked against every post and player, so a
fast ball can never pass through anything unseen. The 10,000-shot test is the tracker's
metric: it judges each shot by geometry alone (does the line pass close enough to hit?),
not by trusting the code under test.
"""

import math

import numpy as np
import pytest

from sim.collide import post_positions
from sim.config import Config
from sim.state import Body, Intent, Intents, State
from sim.step import step
from sim.sweep import time_of_impact
from sim.vec2 import Vec2

CONFIG = Config()
R = CONFIG.player_radius
BALL_R = CONFIG.ball_radius
STILL = Intents(attacker=Intent(), defender=Intent())
_, RIGHT_POST = post_positions(CONFIG)


def body(pos: Vec2, vel: Vec2 = Vec2(0, 0), radius: float = R) -> Body:
    """A body at `pos` moving at `vel`."""
    return Body(pos=pos, vel=vel, radius=radius)


def make_state(ball: Body, attacker: Body | None = None, defender: Body | None = None) -> State:
    """A state; players default to far from the ball, the posts and each other."""
    return State(
        tick=0,
        ball=ball,
        attacker=attacker or body(Vec2(-20, 30)),
        defender=defender or body(Vec2(20, 30)),
    )


def run(state: State, steps: int, intents: Intents = STILL) -> list[State]:
    """Step `steps` times; return every new state in order."""
    rng = np.random.default_rng(0)
    states = []
    for _ in range(steps):
        state, _ = step(state, intents, rng, CONFIG)
        states.append(state)
    return states


# --- When does a moving circle first touch another? ----------------------------------------


def test_time_of_impact_head_on() -> None:
    """1 m apart at 10 m/s, touching at 0.17 m: first touch after (1 − 0.17) / 10 s."""
    tau = time_of_impact(Vec2(-1, 0), Vec2(10, 0), 0.17, t_max=1.0)
    assert tau == pytest.approx(0.083)


def test_time_of_impact_none_when_missing_moving_away_or_too_late() -> None:
    """Passing wide, moving away, or touching only after the time allowed: None."""
    assert time_of_impact(Vec2(-1, 0.5), Vec2(10, 0), 0.17, t_max=1.0) is None
    assert time_of_impact(Vec2(-1, 0), Vec2(-10, 0), 0.17, t_max=1.0) is None
    assert time_of_impact(Vec2(-1, 0), Vec2(10, 0), 0.17, t_max=0.05) is None


def test_time_of_impact_zero_when_already_overlapping_and_closing() -> None:
    """Already overlapping and still moving closer: touch right away."""
    assert time_of_impact(Vec2(-0.1, 0), Vec2(10, 0), 0.17, t_max=1.0) == 0.0


# --- Fast balls never pass through ---------------------------------------------------------


def test_the_old_tunnelling_case_now_bounces() -> None:
    """A 35 m/s ball 0.3 m before a post used to jump to 0.28 m past it unseen."""
    ball = body(RIGHT_POST - Vec2(0.3, 0), Vec2(35, 0), BALL_R)
    (new,) = run(make_state(ball), steps=1)
    assert new.ball.vel.x < 0
    assert new.ball.pos.x < RIGHT_POST.x


def test_40_m_s_ball_at_a_post_bounces_and_never_gets_past() -> None:
    """Straight at the post from 1 m: it comes back at about 0.7 × its speed."""
    ball = body(RIGHT_POST - Vec2(1, 0), Vec2(40, 0), BALL_R)
    states = run(make_state(ball), steps=10)
    assert all(s.ball.pos.x < RIGHT_POST.x for s in states)
    assert states[-1].ball.vel.x < 0
    assert -states[1].ball.vel.x == pytest.approx(0.7 * 40, rel=0.03)


def test_40_m_s_ball_at_a_standing_player_bounces() -> None:
    """Straight at a standing defender from 2 m: it comes back at about half its speed."""
    defender = body(Vec2(0, 10))
    ball = body(Vec2(-2, 10), Vec2(40, 0), BALL_R)
    states = run(make_state(ball, defender=defender), steps=10)
    assert all(s.ball.pos.x < 0 for s in states)
    assert states[-1].ball.vel.x < 0


def test_defender_running_into_a_40_m_s_shot_sends_it_back_harder() -> None:
    """Head on: ball at 40, defender at 8 the other way. Back at 8 + 0.5 × 48 = 32 m/s."""
    defender = body(Vec2(0, 10), Vec2(-8, 0))
    ball = body(Vec2(-1, 10), Vec2(40, 0), BALL_R)
    run_left = Intents(attacker=Intent(), defender=Intent(move=Vec2(-1, 0)))
    (new,) = run(make_state(ball, defender=defender), steps=1, intents=run_left)
    assert new.ball.vel.x == pytest.approx(-32, rel=0.01)


def _hits(offset: float, touch: float) -> bool:
    """Geometry alone: a straight shot hits a circle when it passes closer than `touch`."""
    return abs(offset) < touch


@pytest.mark.parametrize("target", ["post", "player"])
def test_no_tunnels_in_10000_fast_shots(target: str) -> None:
    """Random fast shots (20 to 40 m/s, any angle, random sideways offset).

    A shot whose line passes closer than the touch distance must bounce (its direction
    changes); a shot passing further away must not. 5,000 shots per target.
    """
    rng = np.random.default_rng(2026)
    if target == "post":
        centre, touch = RIGHT_POST, BALL_R + CONFIG.post_radius
        defender = None
    else:
        centre, touch = Vec2(0, 15), BALL_R + R
        defender = body(centre)

    failures = []
    for i in range(5000):
        angle = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(20, 40)
        offset = rng.uniform(-1.3 * touch, 1.3 * touch)
        if abs(abs(offset) - touch) < 1e-6:
            continue  # a graze on the exact edge is neither a clear hit nor a clear miss
        direction = Vec2(math.cos(angle), math.sin(angle))
        sideways = Vec2(-direction.y, direction.x)
        start = centre - direction * 2.0 + sideways * offset
        ball = body(start, direction * speed, BALL_R)

        final = run(make_state(ball, defender=defender), steps=9)[-1].ball.vel
        turned = abs(final.x * direction.y - final.y * direction.x) > 1e-9 or (
            final.dot(direction) < 0
        )
        if turned != _hits(offset, touch):
            failures.append((i, speed, angle, offset))

    assert failures == []


def test_players_move_too_little_per_step_to_pass_through_anything() -> None:
    """Players are not swept, which is safe only while one step's move is small.

    The smallest thing a player can hit is a post, 2 × (player radius + post radius)
    across. A player moving at most half that per step can never jump over it.
    """
    smallest_width = 2 * (CONFIG.player_radius + CONFIG.post_radius)
    assert CONFIG.player_max_speed * CONFIG.dt < smallest_width / 2
