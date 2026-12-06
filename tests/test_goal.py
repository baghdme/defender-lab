"""Tests for goal detection and the first event (P2, task T2.4).

A goal is the ball's path crossing the line `y = −ball radius` (the whole ball over the
goal line) going into the goal, between the posts' inner edges. It is never "the ball
overlaps the goal", so it fires exactly once and a ball coming from behind never counts.
"""

import numpy as np
import pytest

from sim.config import Config
from sim.events import Goal
from sim.goal import crossed_goal_line
from sim.state import Body, Intent, Intents, State
from sim.step import step
from sim.vec2 import Vec2

CONFIG = Config()
R = CONFIG.player_radius
STILL = Intents(attacker=Intent(), defender=Intent())


def ball_state(pos: Vec2, vel: Vec2) -> State:
    """A ball at `pos` moving at `vel`; both players far away."""
    return State(
        tick=100,
        ball=Body(pos=pos, vel=vel, radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(-20, 30), vel=Vec2(0, 0), radius=R),
        defender=Body(pos=Vec2(20, 30), vel=Vec2(0, 0), radius=R),
    )


def events_over(state: State, steps: int) -> list[tuple[int, object]]:
    """Step `steps` times; return (new tick, event) for every event that happened."""
    rng = np.random.default_rng(0)
    found = []
    for _ in range(steps):
        state, events = step(state, STILL, rng, CONFIG)
        found.extend((state.tick, e) for e in events)
    return found


# --- The crossing check on one path --------------------------------------------------------


def test_path_crossing_between_the_posts_is_a_goal() -> None:
    """From (3.0, 0.2) to (3.4, −0.4): crosses y = −0.11 at x ≈ 3.21, inside 3.60."""
    assert crossed_goal_line((Vec2(3.0, 0.2), Vec2(3.4, -0.4)), CONFIG)


def test_path_crossing_outside_the_inner_edge_is_not_a_goal() -> None:
    """From (3.4, 0.2) to (4.0, −0.4): crosses at x ≈ 3.71, past the post's inner edge."""
    assert not crossed_goal_line((Vec2(3.4, 0.2), Vec2(4.0, -0.4)), CONFIG)


def test_ball_on_the_line_but_not_wholly_over_is_not_yet_a_goal() -> None:
    """The centre at y = −0.05 still leaves part of the ball on the line."""
    assert not crossed_goal_line((Vec2(0, 0.5), Vec2(0, -0.05)), CONFIG)


def test_any_piece_of_a_bent_path_can_score() -> None:
    """A path with a bounce: only its second piece crosses the line."""
    path = (Vec2(-1, 1), Vec2(0, 0.3), Vec2(0.2, -0.5))
    assert crossed_goal_line(path, CONFIG)


# --- Through step() ------------------------------------------------------------------------


def test_shot_between_the_posts_gives_exactly_one_goal() -> None:
    """A 15 m/s shot straight in: one Goal event, carrying the tick it happened on."""
    found = events_over(ball_state(Vec2(0, 5), Vec2(0, -15)), steps=60)
    assert len(found) == 1
    tick, event = found[0]
    assert event == Goal(tick=tick)


def test_40_m_s_shot_still_gives_exactly_one_goal() -> None:
    """A fast shot crosses in one jump, and is still counted once."""
    found = events_over(ball_state(Vec2(1, 3), Vec2(0, -40)), steps=30)
    assert [type(e) for _, e in found] == [Goal]


def test_ball_crossing_wide_is_not_a_goal() -> None:
    """Over the goal line at x = 6, outside the posts: no goal (since P4, an Out event)."""
    found = events_over(ball_state(Vec2(6, 5), Vec2(0, -15)), steps=60)
    assert not any(isinstance(e, Goal) for _, e in found)


def test_ball_leaving_the_goal_from_behind_is_not_a_goal() -> None:
    """A ball inside the goal moving out across the line is going the wrong way."""
    assert events_over(ball_state(Vec2(0, -1.5), Vec2(0, 5)), steps=60) == []


def test_ball_rolling_in_from_behind_the_goal_is_not_a_goal() -> None:
    """Behind the goal line, rolling sideways into the goal: it never crosses the line."""
    assert events_over(ball_state(Vec2(8, -1), Vec2(-15, 0)), steps=60) == []


def test_goal_event_is_frozen_and_compares_by_value() -> None:
    """Two goals on the same tick are equal; a goal cannot be changed."""
    assert Goal(tick=5) == Goal(tick=5)
    with pytest.raises(AttributeError):
        Goal(tick=5).tick = 6  # type: ignore[misc]
