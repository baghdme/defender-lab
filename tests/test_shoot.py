"""Tests for the shot (P3, task T3.3).

The attacker with the ball at their feet can shoot at a target point with a power from
0 to 1. The ball leaves at 15 + 15 × power m/s toward the target, turned by a random
error whose typical size is 4° + 3° × power + pressure, where pressure is up to 5° when
the defender is close, fading to 0 at 2 m.
"""

import math

import numpy as np
import pytest

from sim.config import Config
from sim.events import Goal, Shot, Tackle
from sim.shoot import shoot_ball, shot_error
from sim.state import Body, Intent, Intents, Shoot, State
from sim.step import step
from sim.vec2 import Vec2

CONFIG = Config()
R = CONFIG.player_radius
TARGET = Vec2(2.5, 0)

ATTACKER = Body(pos=Vec2(0, 16), vel=Vec2(0, 0), radius=R)
BALL = Body(pos=Vec2(0, 15.5), vel=Vec2(0, 0), radius=CONFIG.ball_radius)
FAR_DEFENDER = Body(pos=Vec2(20, 30), vel=Vec2(0, 0), radius=R)


class FixedRng:
    """Stands in for the random generator: every number it gives is chosen."""

    def __init__(self, normal: float = 0.0, uniform: float = 0.5) -> None:
        self._normal = normal
        self._uniform = uniform

    def normal(self) -> float:
        return self._normal

    def random(self) -> float:
        return self._uniform


def defender_at(distance: float) -> Body:
    """A still defender `distance` metres to the attacker's side."""
    return Body(pos=ATTACKER.pos + Vec2(distance, 0), vel=Vec2(0, 0), radius=R)


def angle_off_target(ball: Body) -> float:
    """How many degrees the ball's direction is off the straight line to the target."""
    aim = (TARGET - BALL.pos).normalized()
    went = ball.vel.normalized()
    return math.degrees(math.atan2(aim.x * went.y - aim.y * went.x, aim.dot(went)))


# --- Speed and direction -------------------------------------------------------------------


@pytest.mark.parametrize(("power", "speed"), [(0.0, 15.0), (0.5, 22.5), (1.0, 30.0)])
def test_power_sets_the_speed(power: float, speed: float) -> None:
    """Power 0 to 1 maps linearly onto 15 to 30 m/s."""
    ball = shoot_ball(BALL, ATTACKER, FAR_DEFENDER, Shoot(TARGET, power), FixedRng(), CONFIG)  # type: ignore[arg-type]
    assert ball.vel.length() == pytest.approx(speed)


def test_with_no_error_the_ball_goes_straight_at_the_target() -> None:
    """A zero random number leaves the direction exactly on target."""
    ball = shoot_ball(BALL, ATTACKER, FAR_DEFENDER, Shoot(TARGET, 1.0), FixedRng(), CONFIG)  # type: ignore[arg-type]
    assert angle_off_target(ball) == pytest.approx(0, abs=1e-9)


# --- How big the error is ----------------------------------------------------------------


def test_error_size_from_power_and_pressure() -> None:
    """4° base, +3° at full power, +5° × (1 − distance / 2 m) when the defender is close."""
    assert shot_error(ATTACKER, FAR_DEFENDER, 0.0, CONFIG) == pytest.approx(4)
    assert shot_error(ATTACKER, FAR_DEFENDER, 1.0, CONFIG) == pytest.approx(7)
    assert shot_error(ATTACKER, defender_at(1.0), 1.0, CONFIG) == pytest.approx(9.5)
    assert shot_error(ATTACKER, defender_at(2.5), 1.0, CONFIG) == pytest.approx(7)


@pytest.mark.parametrize(
    ("power", "defender", "expected"),
    [(0.0, FAR_DEFENDER, 4.0), (1.0, FAR_DEFENDER, 7.0), (1.0, defender_at(1.0), 9.5)],
    ids=["calm, power 0", "calm, full power", "full power, defender at 1 m"],
)
def test_10000_shots_have_the_planned_error(power: float, defender: Body, expected: float) -> None:
    """Measured over 10,000 seeded shots, the error is centred on 0 with the planned size."""
    rng = np.random.default_rng(21)
    angles = [
        angle_off_target(shoot_ball(BALL, ATTACKER, defender, Shoot(TARGET, power), rng, CONFIG))
        for _ in range(10_000)
    ]
    assert np.mean(angles) == pytest.approx(0, abs=0.15)
    assert np.std(angles) == pytest.approx(expected, abs=0.15)


# --- Through step() ------------------------------------------------------------------------


def shooting_state(defender: Body = FAR_DEFENDER, possession: str | None = "attacker") -> State:
    """The attacker standing 16 m out with the ball at their feet."""
    return State(0, BALL, ATTACKER, defender, possession=possession)


def attacker_shoots(power: float = 1.0, tackle: bool = False) -> Intents:
    """The attacker shoots at the target; the defender may tackle."""
    return Intents(attacker=Intent(shoot=Shoot(TARGET, power)), defender=Intent(tackle=tackle))


def test_a_shot_gives_one_event_and_frees_the_ball() -> None:
    """One Shot event on the update it is taken; the ball is loose and flying."""
    rng = np.random.default_rng(0)
    new, events = step(shooting_state(), attacker_shoots(), rng, CONFIG)
    assert events == (Shot(tick=new.tick),)
    assert new.possession is None
    assert new.ball.vel.length() > 25


def test_a_full_power_shot_from_16_m_can_score() -> None:
    """With no error, a shot at the corner crosses the line between the posts."""
    state, _ = step(shooting_state(), attacker_shoots(), FixedRng(), CONFIG)  # type: ignore[arg-type]
    rng = np.random.default_rng(0)
    goals = []
    for _ in range(60):
        state, events = step(state, Intents(attacker=Intent(), defender=Intent()), rng, CONFIG)
        goals += [e for e in events if isinstance(e, Goal)]
    assert len(goals) == 1


def test_no_shot_without_the_ball_at_the_feet() -> None:
    """Loose ball, defender's ball, or the ball out of reach: the wish is ignored."""
    rng = np.random.default_rng(0)
    for possession in (None, "defender"):
        _, events = step(shooting_state(possession=possession), attacker_shoots(), rng, CONFIG)
        assert events == ()
    out_of_reach = State(
        0,
        Body(pos=Vec2(0, 14.5), vel=Vec2(0, 0), radius=CONFIG.ball_radius),
        ATTACKER,
        FAR_DEFENDER,
        possession="attacker",
    )
    _, events = step(out_of_reach, attacker_shoots(), rng, CONFIG)
    assert events == ()


def test_a_won_tackle_in_the_same_update_stops_the_shot() -> None:
    """The tackle comes first; once it wins the ball there is nothing to shoot."""
    close = Body(pos=BALL.pos + Vec2(0, -0.5), vel=Vec2(0, 0), radius=R)
    _, events = step(
        shooting_state(defender=close),
        attacker_shoots(tackle=True),
        FixedRng(uniform=0.0),  # type: ignore[arg-type]
        CONFIG,
    )
    assert Tackle in [type(e) for e in events]
    assert Shot not in [type(e) for e in events]


def test_same_seed_same_shot() -> None:
    """The error comes from the seeded generator, so a replay gives the same shot."""
    first = step(shooting_state(), attacker_shoots(), np.random.default_rng(9), CONFIG)
    again = step(shooting_state(), attacker_shoots(), np.random.default_rng(9), CONFIG)
    assert first == again
