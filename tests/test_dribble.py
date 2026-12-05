"""Tests for possession and dribble touches (P3, task T3.1).

The player in possession pushes the ball ahead whenever it comes back within reach,
30% faster than they run, with small seeded errors in direction (about 3°) and strength
(about 8%). They lose the ball if it gets more than 2.5 m away or leaves the area.
"""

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


def test_touch_sends_the_ball_30_percent_faster_than_the_run() -> None:
    """With the errors at zero (a generator that returns 0), the touch is exact."""

    class NoError:
        def normal(self) -> float:
            return 0.0

    player = body(0, 10, vx=8)
    new = touch(ball(0.5, 10, vx=5), player, Vec2(1, 0), NoError(), CONFIG)  # type: ignore[arg-type]
    assert new is not None
    assert new.vel.x == pytest.approx(8 * 1.3)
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
        strengths.append(new.vel.length() / (8 * 1.3) - 1)
    assert np.mean(angles) == pytest.approx(0, abs=0.1)
    assert np.std(angles) == pytest.approx(3, abs=0.1)
    assert np.mean(strengths) == pytest.approx(0, abs=0.003)
    assert np.std(strengths) == pytest.approx(0.08, abs=0.003)


# --- Dribbling through step() ------------------------------------------------------------


def test_attacker_keeps_the_ball_at_full_speed_for_10_s() -> None:
    """6 s straight across the pitch at full speed, then 4 s in a wide curve upfield."""
    state = dribbling_state()
    rng = np.random.default_rng(1)
    top_speed = 0.0
    for i in range(10 * STEPS_PER_SECOND):
        seconds = i / STEPS_PER_SECOND
        turn = max(0.0, seconds - 6) * 0.6  # radians: 0 for 6 s, then turning left
        wish = Vec2(math.cos(turn), math.sin(turn))
        state, _ = step(state, attacker_wants(wish), rng, CONFIG)
        top_speed = max(top_speed, state.attacker.vel.length())
        assert state.possession == "attacker", f"lost the ball after {seconds:.2f} s"
    assert top_speed == pytest.approx(CONFIG.player_max_speed)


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
    remaining = obstacles(attacker, defender, posts, CONFIG, ignore="attacker")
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
