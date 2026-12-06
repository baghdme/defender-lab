"""Tests for the tackle and recovery after a miss (P3, task T3.2).

Chance = best chance (85%) × distance factor × angle factor. The distance factor is 1
up to 0.5 m and falls linearly to 0 at 1.2 m (ball to defender); the angle factor is
1.0 from the front, 0.6 from the side and 0.3 from behind the attacker's running
direction. One roll gives one of three outcomes:

- won (that chance): the ball is poked toward the defender, who collects it;
- poked loose (half the remaining chance, times the distance factor): the ball squirts
  sideways at 5 m/s, nobody has it or can trap it for 0.3 s (then it is a race), and
  there is no recovery;
- missed: the ball is untouched and the defender recovers for 0.6 s at 30% speed.
"""

import math

import numpy as np
import pytest

from sim.config import Config
from sim.events import Tackle
from sim.state import Body, Intent, Intents, State, state_hash
from sim.step import step
from sim.tackle import attempt_tackle, loose_chance, tackle_chance
from sim.vec2 import Vec2

CONFIG = Config()
R = CONFIG.player_radius
RECOVERY_STEPS = round(CONFIG.recovery_time / CONFIG.dt)

ATTACKER = Body(pos=Vec2(0, 10), vel=Vec2(5, 0), radius=R)
BALL = Body(pos=Vec2(0.3, 10), vel=Vec2(5, 0), radius=CONFIG.ball_radius)


def defender_at(x: float, y: float) -> Body:
    """A still defender at (x, y)."""
    return Body(pos=Vec2(x, y), vel=Vec2(0, 0), radius=R)


class FixedRng:
    """Stands in for the random generator: every number it gives is chosen."""

    def __init__(self, uniform: float) -> None:
        self.uniform = uniform

    def random(self) -> float:
        return self.uniform

    def normal(self) -> float:
        return 0.0


# --- The chance --------------------------------------------------------------------------

CASES = [
    # (name, defender position, expected chance)
    ("0.4 m, front", (0.7, 10), 0.85),
    ("0.6 m, front", (0.9, 10), 0.85 * (1 - 0.1 / 0.7)),
    ("0.6 m, side", (0.3, 10.6), 0.85 * (1 - 0.1 / 0.7) * 0.6),
    ("0.6 m, behind", (-0.3, 10), 0.85 * (1 - 0.1 / 0.7) * 0.3),
    ("1.1 m, front", (1.4, 10), 0.85 * (1 - 0.6 / 0.7)),
]
DISTANCE_FACTORS = [1.0, 1 - 0.1 / 0.7, 1 - 0.1 / 0.7, 1 - 0.1 / 0.7, 1 - 0.6 / 0.7]
LOOSE_CASES = [
    (name, where, 0.5 * (1 - win) * factor)
    for (name, where, win), factor in zip(CASES, DISTANCE_FACTORS)
]


@pytest.mark.parametrize(("name", "where", "expected"), CASES, ids=[c[0] for c in CASES])
def test_chance_from_distance_and_angle(
    name: str, where: tuple[float, float], expected: float
) -> None:
    """The formula: about 73% / 44% / 22% at 0.6 m front / side / behind, 12% at 1.1 m."""
    assert tackle_chance(BALL, ATTACKER, defender_at(*where), CONFIG) == pytest.approx(expected)


def test_chance_is_zero_beyond_reach() -> None:
    """Ball 1.5 m from the defender: no chance at all."""
    assert tackle_chance(BALL, ATTACKER, defender_at(1.8, 10), CONFIG) == 0


def test_standing_attacker_counts_as_front() -> None:
    """With no running direction, a defender at the side gets the front factor."""
    standing = Body(pos=ATTACKER.pos, vel=Vec2(0, 0), radius=R)
    side = defender_at(0.3, 10.6)
    assert tackle_chance(BALL, standing, side, CONFIG) == pytest.approx(0.85 * (1 - 0.1 / 0.7))


@pytest.mark.parametrize(
    ("name", "where", "expected"), LOOSE_CASES, ids=[c[0] for c in LOOSE_CASES]
)
def test_loose_chance_is_half_the_rest_times_the_distance_factor(
    name: str, where: tuple[float, float], expected: float
) -> None:
    """About 12% / 24% / 33% at 0.6 m front / side / behind, 6% at 1.1 m."""
    assert loose_chance(BALL, ATTACKER, defender_at(*where), CONFIG) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("name", "where", "win", "loose"),
    [(c[0], c[1], c[2], lc[2]) for c, lc in zip(CASES, LOOSE_CASES)],
    ids=[c[0] for c in CASES],
)
def test_measured_outcomes_match_the_formula(
    name: str, where: tuple[float, float], win: float, loose: float
) -> None:
    """10,000 seeded tackles per spot: won and loose rates each within 2 points."""
    rng = np.random.default_rng(11)
    defender = defender_at(*where)
    outcomes = [attempt_tackle(BALL, ATTACKER, defender, rng, CONFIG)[0] for _ in range(10_000)]
    assert outcomes.count("won") / 10_000 == pytest.approx(win, abs=0.02)
    assert outcomes.count("loose") / 10_000 == pytest.approx(loose, abs=0.02)


def test_success_pokes_the_ball_toward_the_defender_at_6_m_s() -> None:
    """A won tackle sends the ball from where it is straight at the defender."""
    defender = defender_at(0.9, 10)
    outcome, ball = attempt_tackle(BALL, ATTACKER, defender, FixedRng(0.0), CONFIG)  # type: ignore[arg-type]
    assert outcome == "won"
    assert ball.vel.x == pytest.approx(CONFIG.poke_speed)
    assert ball.vel.y == pytest.approx(0)


def test_poke_is_6_m_s_relative_to_a_running_defender() -> None:
    """A defender charging in at 8 m/s still meets the ball at 6 m/s, so can collect it."""
    defender = Body(pos=Vec2(0.9, 10), vel=Vec2(-8, 0), radius=R)
    outcome, ball = attempt_tackle(BALL, ATTACKER, defender, FixedRng(0.0), CONFIG)  # type: ignore[arg-type]
    assert outcome == "won"
    assert (ball.vel - defender.vel).length() == pytest.approx(CONFIG.poke_speed)
    assert (ball.vel - defender.vel).length() < CONFIG.control_speed_limit


def test_beyond_reach_is_a_miss_without_a_roll() -> None:
    """Out of reach the ball is untouched and no random number is used."""

    class NoRolls:
        def random(self) -> float:
            raise AssertionError("no roll should be made beyond reach")

    outcome, ball = attempt_tackle(BALL, ATTACKER, defender_at(1.8, 10), NoRolls(), CONFIG)  # type: ignore[arg-type]
    assert outcome == "missed"
    assert ball == BALL


@pytest.mark.parametrize("roll", [0.75, 0.80, 0.84], ids=["low", "middle", "high"])
def test_poked_loose_ball_squirts_sideways_and_away_from_the_attacker(roll: float) -> None:
    """At 0.6 m in front (won below 0.729, loose up to 0.845): sideways (± 15°), 5 m/s."""
    defender = defender_at(0.9, 10)
    outcome, ball = attempt_tackle(BALL, ATTACKER, defender, FixedRng(roll), CONFIG)  # type: ignore[arg-type]
    assert outcome == "loose"
    assert ball.vel.length() == pytest.approx(CONFIG.loose_speed)
    away = (BALL.pos - ATTACKER.pos).normalized()
    angle = math.degrees(math.acos(ball.vel.normalized().dot(away)))
    assert 75 <= angle <= 105


# --- Through step() ----------------------------------------------------------------------


def dribble_state(defender: Body, possession: str | None = "attacker") -> State:
    """The attacker standing with the ball at their feet, the defender nearby."""
    attacker = Body(pos=Vec2(0, 10), vel=Vec2(0, 0), radius=R)
    ball = Body(pos=Vec2(0.3, 10), vel=Vec2(0, 0), radius=CONFIG.ball_radius)
    return State(0, ball, attacker, defender, possession=possession)


def defender_does(move: Vec2 = Vec2(0, 0), tackle: bool = False) -> Intents:
    """The attacker stands still; the defender moves and maybe tackles."""
    return Intents(attacker=Intent(), defender=Intent(move=move, tackle=tackle))


def test_won_tackle_frees_the_ball_and_the_defender_collects_it() -> None:
    """Event Tackle(outcome="won"); the attacker loses the ball and the defender collects it.

    From close range the defender may collect it in the same update (the poked ball is
    already within reach and coming toward them), so it is loose or already theirs.
    """
    state = dribble_state(defender_at(0.9, 10))
    new, events = step(state, defender_does(tackle=True), FixedRng(0.0), CONFIG)  # type: ignore[arg-type]
    event = events[0]  # since P4 a BallWon event may follow when collected at once
    assert isinstance(event, Tackle)
    assert (event.tick, event.outcome) == (new.tick, "won")
    assert event.win_chance == pytest.approx(0.85 * (1 - 0.1 / 0.7))
    assert new.possession in (None, "defender")
    assert new.recovery == 0

    rng = np.random.default_rng(0)
    for _ in range(10):
        new, _ = step(new, defender_does(), rng, CONFIG)
    assert new.possession == "defender"


def test_missed_tackle_costs_0_6_s_at_30_percent_speed() -> None:
    """After a miss: 36 steps no faster than 2.4 m/s and no new tackle, then normal again."""
    state = dribble_state(defender_at(1.8, 10))  # beyond reach: a sure miss
    rng = np.random.default_rng(0)
    run_and_tackle = defender_does(move=Vec2(0, 1), tackle=True)

    state, events = step(state, run_and_tackle, rng, CONFIG)
    (event,) = events
    assert isinstance(event, Tackle)
    assert (event.tick, event.outcome, event.win_chance) == (state.tick, "missed", 0.0)
    assert state.recovery == RECOVERY_STEPS

    slow = CONFIG.player_max_speed * CONFIG.recovery_speed_factor
    for _ in range(RECOVERY_STEPS):
        state, events = step(state, run_and_tackle, rng, CONFIG)
        assert events == ()
        assert state.defender.vel.length() <= slow + 1e-9
    assert state.recovery == 0

    state, events = step(state, run_and_tackle, rng, CONFIG)
    assert [type(e) for e in events] == [Tackle]


def test_poked_loose_frees_the_ball_without_recovery() -> None:
    """Outcome "loose": nobody has the ball or can trap it for 0.3 s, then it is a race."""
    state = dribble_state(defender_at(0.9, 10))
    new, events = step(state, defender_does(tackle=True), FixedRng(0.8), CONFIG)  # type: ignore[arg-type]
    (event,) = events
    assert isinstance(event, Tackle)
    assert event.outcome == "loose"
    assert new.recovery == 0
    assert new.ball.vel.length() == pytest.approx(CONFIG.loose_speed, rel=0.02)

    scramble_steps = round(CONFIG.scramble_time / CONFIG.dt)
    assert new.scramble == scramble_steps - 1
    rng = np.random.default_rng(0)
    for _ in range(scramble_steps - 1):
        assert new.possession is None
        new, _ = step(new, defender_does(), rng, CONFIG)
    assert new.scramble == 0
    assert (new.ball.pos - BALL.pos).length() > 1.0  # it got away before anyone could trap it


def test_tackle_is_ignored_unless_the_attacker_has_the_ball() -> None:
    """A loose ball or the defender's own ball: no event and no recovery."""
    rng = np.random.default_rng(0)
    for possession in (None, "defender"):
        state = dribble_state(defender_at(0.9, 10), possession=possession)
        new, events = step(state, defender_does(tackle=True), rng, CONFIG)
        assert events == ()
        assert new.recovery == 0


def test_same_seed_same_tackle_outcome() -> None:
    """The roll comes from the seeded generator, so a replay gives the same result."""
    state = dribble_state(defender_at(0.9, 10))
    first = step(state, defender_does(tackle=True), np.random.default_rng(4), CONFIG)
    again = step(state, defender_does(tackle=True), np.random.default_rng(4), CONFIG)
    assert first == again


def test_recovery_is_in_the_state_and_its_hash() -> None:
    """Recovery defaults to 0, and a state that is recovering has a different hash."""
    base = dribble_state(defender_at(0.9, 10))
    assert base.recovery == 0
    recovering = State(0, base.ball, base.attacker, base.defender, "attacker", recovery=5)
    assert state_hash(recovering) != state_hash(base)
