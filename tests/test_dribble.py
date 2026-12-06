"""Tests for possession and dribble touches (P3, task T3.1).

The player in possession runs to the ball (dribble assist) and pushes it where they wish
to go whenever it comes back within reach, 15% faster than they run, with small seeded
errors in direction (about 3°) and strength (about 8%). They lose the ball if it gets
more than 2.5 m away or leaves the area, and anyone (the dribbler included) controls a
loose ball within reach that is slower than 12 m/s relative to them.
"""

import dataclasses
import math

import numpy as np
import pytest

from sim.collide import find_contacts, post_positions
from sim.config import Config
from sim.dribble import touch
from sim.state import Body, Intent, Intents, State, state_hash
from sim.step import step
from sim.sweep import obstacles
from sim.vec2 import Vec2

CONFIG = Config()
R = CONFIG.player_radius
STEPS_PER_SECOND = round(1 / CONFIG.dt)


def body(x: float, y: float, vx: float = 0.0, vy: float = 0.0, radius: float = R) -> Body:
    """A body at (x, y) moving at (vx, vy)."""
    return Body(pos=Vec2(x, y), vel=Vec2(vx, vy), radius=radius)


def ball(x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> Body:
    """The ball at (x, y) moving at (vx, vy)."""
    return body(x, y, vx, vy, radius=CONFIG.ball_radius)


def dribbling_state(x: float = -30.0, y: float = 5.0) -> State:
    """The attacker standing at (x, y) with the ball at their feet; defender far away."""
    return State(
        tick=0,
        ball=ball(x + 0.5, y),
        attacker=body(x, y),
        defender=body(30, 32),
        possession="attacker",
    )


def attacker_wants(move: Vec2) -> Intents:
    """The attacker wishes to move; the defender stands still."""
    return Intents(attacker=Intent(move=move), defender=Intent())


# --- One touch ---------------------------------------------------------------------------


def test_touch_sends_the_ball_15_percent_faster_than_the_run() -> None:
    """With the errors at zero (a generator that returns 0), the touch is exact."""

    class NoError:
        def normal(self) -> float:
            return 0.0

    player = body(0, 10, vx=8)
    new = touch(ball(0.5, 10, vx=5), player, Vec2(1, 0), NoError(), CONFIG)  # type: ignore[arg-type]
    assert new is not None
    assert new.vel.x == pytest.approx(8 * 1.15)
    assert new.vel.y == pytest.approx(0)


def test_no_touch_when_out_of_reach_standing_or_ball_already_ahead() -> None:
    """Ball beyond 0.7 m, no wish to move, or ball outrunning the player: no touch."""
    rng = np.random.default_rng(0)
    player = body(0, 10, vx=8)
    assert touch(ball(1.0, 10, vx=5), player, Vec2(1, 0), rng, CONFIG) is None
    assert touch(ball(0.5, 10), body(0, 10), Vec2(0, 0), rng, CONFIG) is None
    assert touch(ball(0.5, 10, vx=10), player, Vec2(1, 0), rng, CONFIG) is None


def test_10000_touches_have_the_planned_errors() -> None:
    """Measured direction error is about 3° and strength error about 8%, centred on 0."""
    rng = np.random.default_rng(7)
    player = body(0, 10, vx=8)
    angles, strengths = [], []
    for _ in range(10_000):
        new = touch(ball(0.5, 10, vx=5), player, Vec2(1, 0), rng, CONFIG)
        assert new is not None
        angles.append(math.degrees(math.atan2(new.vel.y, new.vel.x)))
        strengths.append(new.vel.length() / (8 * 1.15) - 1)
    assert np.mean(angles) == pytest.approx(0, abs=0.1)
    assert np.std(angles) == pytest.approx(3, abs=0.1)
    assert np.mean(strengths) == pytest.approx(0, abs=0.003)
    assert np.std(strengths) == pytest.approx(0.08, abs=0.003)


# --- Dribbling through step() ------------------------------------------------------------


BIG_PITCH = dataclasses.replace(CONFIG, pitch_width=200.0, pitch_depth=200.0)
"""A test-only empty pitch, so long full-speed runs never reach an edge."""


def full_speed_dribble(seed: int, turn_rate: float) -> tuple[bool, float, float]:
    """10 s at full speed on the big pitch: 6 s straight, then 4 s turning left.

    The attacker behaves like any attacker: with the ball, they wish to go the planned
    way (dribble assist runs them to the ball); when it is loose, they run at it.

    Args:
        seed: Seed for the random generator.
        turn_rate: How fast the planned direction turns after 6 s, in radians per
            second. 0.3 is a gentle bend (about 27 m radius at 8 m/s); 0.6 is tight
            (about 13 m).

    Returns:
        Whether the attacker has the ball at the end, the share of the time it was
        loose, and the top speed reached.
    """
    state = State(0, ball(-29.5, 50), body(-30, 50), body(90, 190), possession="attacker")
    rng = np.random.default_rng(seed)
    loose_steps, top_speed = 0, 0.0
    steps = 10 * STEPS_PER_SECOND
    for i in range(steps):
        turn = max(0.0, i / STEPS_PER_SECOND - 6) * turn_rate
        planned = Vec2(math.cos(turn), math.sin(turn))
        chase = (state.ball.pos - state.attacker.pos).normalized()
        move = planned if state.possession == "attacker" else chase
        state, _ = step(state, attacker_wants(move), rng, BIG_PITCH)
        loose_steps += state.possession is None
        top_speed = max(top_speed, state.attacker.vel.length())
    return state.possession == "attacker", loose_steps / steps, top_speed


def test_attacker_keeps_the_ball_at_full_speed_in_95_percent_of_runs() -> None:
    """Straight then a gentle bend, 20 seeded runs: in control at the end in at least 19."""
    runs = [full_speed_dribble(seed, turn_rate=0.3) for seed in range(1, 21)]
    assert sum(kept for kept, _, _ in runs) >= 19
    assert all(top == pytest.approx(CONFIG.player_max_speed) for _, _, top in runs)


def test_tight_turn_at_full_sprint_usually_holds_but_sometimes_loses_the_ball() -> None:
    """Speed costs control: a tight bend at a sprint keeps the ball in most runs, but a
    heavy touch loses it now and then (about 1 run in 10).

    Replaces "loses it often" (P3): with every touch at full strength the attacker lost
    the ball around once per attack, which looked like weak shots. Now a touch is a push
    of limited strength, and only a small chance of a heavy touch remains in sharp turns.
    """
    runs = [full_speed_dribble(seed, turn_rate=0.6) for seed in range(1, 41)]
    lost = sum(not kept for kept, _, _ in runs)
    assert 1 <= lost <= 8


class ChosenRng:
    """Stands in for the random generator: both bell-curve numbers 0, the even one chosen."""

    def __init__(self, uniform: float) -> None:
        self.uniform = uniform

    def normal(self) -> float:
        return 0.0

    def random(self) -> float:
        return self.uniform


def test_a_touch_is_a_push_of_limited_strength() -> None:
    """Sprinting along x and asking for a right-angle turn: the ball's velocity changes by
    at most 4 m/s away from the player's own, so it comes round over several touches."""
    player = body(0, 10, vx=8)
    new = touch(ball(0.5, 10, vx=5), player, Vec2(0, 1), ChosenRng(0.99), CONFIG)  # type: ignore[arg-type]
    assert new is not None
    assert (new.vel - player.vel).length() == pytest.approx(CONFIG.touch_max_change)
    assert new.vel.x > 5  # still mostly carried along by the run


def test_a_sharp_turn_at_speed_sometimes_gives_a_heavy_touch() -> None:
    """With the small chance coming up, the limit does not apply: the full turn at once."""
    player = body(0, 10, vx=8)
    new = touch(ball(0.5, 10, vx=5), player, Vec2(0, 1), ChosenRng(0.0), CONFIG)  # type: ignore[arg-type]
    assert new is not None
    assert new.vel.x == pytest.approx(0, abs=1e-9)
    assert new.vel.y == pytest.approx(8 * 1.15)


def test_a_slower_wish_gives_a_softer_touch() -> None:
    """Running at 8 m/s but wishing half speed: the touch plans 4 m/s × 1.15, not 8."""
    player = body(0, 10, vx=8)
    new = touch(ball(0.5, 10, vx=5), player, Vec2(0.5, 0), ChosenRng(0.99), CONFIG)  # type: ignore[arg-type]
    assert new is not None
    assert new.vel.x == pytest.approx(4 * 1.15)


def test_dribbler_sprints_to_catch_a_ball_out_of_reach() -> None:
    """Even wishing to stand still, the player with the ball runs to it while it is out of
    reach; within reach, a zero wish leaves him standing."""
    rng = np.random.default_rng(0)
    away = State(0, ball(1.5, 10), body(0, 10), body(20, 30), possession="attacker")
    new, _ = step(away, attacker_wants(Vec2(0, 0)), rng, CONFIG)
    assert new.attacker.vel.x > 0
    at_feet = State(0, ball(0.5, 10), body(0, 10), body(20, 30), possession="attacker")
    new, _ = step(at_feet, attacker_wants(Vec2(0, 0)), rng, CONFIG)
    assert new.attacker.vel.length() == 0


def average_gap(move: Vec2) -> float:
    """Average distance from attacker to ball over the last 3 s of a 5 s straight dribble."""
    state = dribbling_state()
    rng = np.random.default_rng(3)
    gaps = []
    for i in range(5 * STEPS_PER_SECOND):
        state, _ = step(state, attacker_wants(move), rng, CONFIG)
        if i >= 2 * STEPS_PER_SECOND:
            gaps.append((state.ball.pos - state.attacker.pos).length())
    return float(np.mean(gaps))


def test_faster_running_keeps_the_ball_further_ahead() -> None:
    """Sprinting at 8 m/s gives a bigger average gap than jogging at 4 m/s."""
    assert average_gap(Vec2(1, 0)) > average_gap(Vec2(0.5, 0))


def test_same_seed_same_dribble_different_seed_different_touches() -> None:
    """3 s of dribbling: seed 1 twice gives equal hashes; seed 2 gives another result."""

    def run(seed: int) -> str:
        state = dribbling_state()
        rng = np.random.default_rng(seed)
        for _ in range(3 * STEPS_PER_SECOND):
            state, _ = step(state, attacker_wants(Vec2(1, 0)), rng, CONFIG)
        return state_hash(state)

    assert run(1) == run(1)
    assert run(1) != run(2)


def test_standing_still_with_the_ball_leaves_it_at_the_feet() -> None:
    """No wish to move: no touch, the ball does not move, possession is kept."""
    state = dribbling_state()
    rng = np.random.default_rng(0)
    for _ in range(STEPS_PER_SECOND):
        state, _ = step(state, attacker_wants(Vec2(0, 0)), rng, CONFIG)
    assert state.ball.pos == dribbling_state().ball.pos
    assert state.possession == "attacker"


# --- Losing the ball ---------------------------------------------------------------------


def test_possession_is_kept_within_2_5_m_and_lost_beyond() -> None:
    """A still ball 2 m away stays the attacker's; 3 m away it becomes nobody's."""
    rng = np.random.default_rng(0)
    still = attacker_wants(Vec2(0, 0))
    near = State(0, ball(2, 10), body(0, 10), body(30, 32), possession="attacker")
    far = State(0, ball(3, 10), body(0, 10), body(30, 32), possession="attacker")
    assert step(near, still, rng, CONFIG)[0].possession == "attacker"
    assert step(far, still, rng, CONFIG)[0].possession is None


def test_possession_is_lost_when_the_ball_leaves_the_area() -> None:
    """The ball rolls over the right edge: nobody has it any more."""
    rng = np.random.default_rng(0)
    state = State(0, ball(33.95, 10, vx=5), body(33, 10), body(0, 32), possession="attacker")
    new, _ = step(state, attacker_wants(Vec2(0, 0)), rng, CONFIG)
    assert new.ball.pos.x > CONFIG.pitch_width / 2
    assert new.possession is None


# --- The dribbler is not an obstacle -----------------------------------------------------


def test_ball_does_not_bounce_off_the_player_in_possession() -> None:
    """Contacts skip ball–attacker while the attacker has it, but not ball–defender."""
    overlapping = State(0, ball(0.3, 10), body(0, 10), body(0.6, 10), possession="attacker")
    pairs = [(c.a, c.b) for c in find_contacts(overlapping, CONFIG)]
    assert ("ball", "attacker") not in pairs
    assert ("ball", "defender") in pairs


def test_sweep_can_leave_out_the_player_in_possession() -> None:
    """Without `ignore` there are 4 obstacles; ignoring the attacker leaves 3."""
    attacker, defender = body(0, 10), body(5, 10)
    posts = post_positions(CONFIG)
    assert len(obstacles(attacker, defender, posts, CONFIG)) == 4
    remaining = obstacles(attacker, defender, posts, CONFIG, ignore=("attacker",))
    assert len(remaining) == 3
    assert all(o.pos != attacker.pos for o in remaining)


# --- The state -----------------------------------------------------------------------------


def test_possession_defaults_to_nobody_and_changes_the_hash() -> None:
    """A state built without possession has none; giving it to the attacker changes the hash."""
    base = State(0, ball(0, 10), body(0, 12), body(0, 8))
    assert base.possession is None
    owned = State(0, ball(0, 10), body(0, 12), body(0, 8), possession="attacker")
    assert state_hash(owned) != state_hash(base)


def test_vec2_rotated_turns_counter_clockwise() -> None:
    """(1, 0) turned by a quarter turn is (0, 1)."""
    turned = Vec2(1, 0).rotated(math.pi / 2)
    assert turned.x == pytest.approx(0, abs=1e-12)
    assert turned.y == pytest.approx(1)


# --- Winning a loose ball ------------------------------------------------------------------


def loose_state(ball_body: Body, attacker: Body, defender: Body) -> State:
    """A state where nobody has the ball."""
    return State(0, ball_body, attacker, defender, possession=None)


def test_slow_loose_ball_within_reach_is_controlled() -> None:
    """A ball rolling at 5 m/s into a standing attacker's reach becomes theirs."""
    rng = np.random.default_rng(0)
    state = loose_state(ball(0.75, 10, vx=-5), body(0, 10), body(20, 30))
    new, _ = step(state, attacker_wants(Vec2(0, 0)), rng, CONFIG)
    assert new.possession == "attacker"


def test_fast_loose_ball_bounces_without_control() -> None:
    """At 20 m/s it cannot be controlled: it bounces off, and the rebound moving away
    (10 m/s, under the limit) cannot be controlled either."""
    rng = np.random.default_rng(0)
    state = loose_state(ball(0.7, 10, vx=-20), body(0, 10), body(20, 30))
    new, _ = step(state, attacker_wants(Vec2(0, 0)), rng, CONFIG)
    assert new.possession is None
    assert new.ball.vel.x > 0


def test_closer_player_wins_a_loose_ball() -> None:
    """Both within reach of a still ball: the closer one gets it."""
    rng = np.random.default_rng(0)
    state = loose_state(ball(0, 10), body(-0.55, 10), body(0.6, 10))
    new, _ = step(state, Intents(attacker=Intent(), defender=Intent()), rng, CONFIG)
    assert new.possession == "attacker"


def test_exact_tie_is_settled_by_the_seed() -> None:
    """Equal distances: one of them gets it, and the same seed always picks the same one."""
    state = loose_state(ball(0, 10), body(-0.6, 10), body(0.6, 10))
    still = Intents(attacker=Intent(), defender=Intent())
    first = step(state, still, np.random.default_rng(5), CONFIG)[0].possession
    again = step(state, still, np.random.default_rng(5), CONFIG)[0].possession
    assert first in ("attacker", "defender")
    assert first == again


def test_defender_who_gains_the_ball_stops_it_at_their_feet() -> None:
    """The ball takes the defender's velocity: it stays with them."""
    rng = np.random.default_rng(0)
    state = loose_state(ball(0.6, 10, vx=-3), body(-20, 30), body(0, 10))
    new, _ = step(state, Intents(attacker=Intent(), defender=Intent()), rng, CONFIG)
    assert new.possession == "defender"
    assert new.ball.vel == new.defender.vel


def test_dribbler_runs_to_the_ball() -> None:
    """Dribble assist: with the ball off to the side, the attacker's velocity turns toward it."""
    rng = np.random.default_rng(0)
    state = State(0, ball(1.0, 11.5), body(0, 10), body(20, 30), possession="attacker")
    new, _ = step(state, attacker_wants(Vec2(1, 0)), rng, CONFIG)
    to_ball = (state.ball.pos - state.attacker.pos).normalized()
    assert new.attacker.vel.normalized().dot(to_ball) == pytest.approx(1)


def test_attacker_who_controls_a_rolling_ball_stops_it_at_their_feet() -> None:
    """A ball rolling into a standing attacker is controlled and stays on the near side.

    Found in the demo: a controlled ball kept rolling and passed straight over him.
    """
    rng = np.random.default_rng(0)
    state = loose_state(ball(0.75, 10, vx=-5), body(0, 10), body(20, 30))
    still = attacker_wants(Vec2(0, 0))
    state, _ = step(state, still, rng, CONFIG)
    assert state.possession == "attacker"
    assert state.ball.vel == state.attacker.vel
    for _ in range(60):
        state, _ = step(state, still, rng, CONFIG)
    assert state.possession == "attacker"
    assert state.ball.pos.x > state.attacker.pos.x  # still in front, never rolled over him
