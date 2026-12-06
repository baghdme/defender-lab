"""Tests for the play log: one readable line per thing that happened during an update."""

from app.playlog import describe
from sim.config import Config
from sim.events import Goal, Out, Shot, Tackle
from sim.state import Body, State
from sim.vec2 import Vec2

CONFIG = Config()


def state(tick: int, possession: str | None, ball_vel: Vec2 = Vec2(0, 0)) -> State:
    """A state with the attacker 17 m out and the ball at his feet."""
    return State(
        tick=tick,
        ball=Body(pos=Vec2(0, 16.5), vel=ball_vel, radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(0, 17), vel=Vec2(0, 0), radius=CONFIG.player_radius),
        defender=Body(pos=Vec2(3, 12), vel=Vec2(0, 0), radius=CONFIG.player_radius),
        possession=possession,
    )


def test_a_shot_says_how_far_out_and_how_fast() -> None:
    """The shot line gives the time, the distance from goal and the ball's speed."""
    before = state(119, "attacker")
    after = state(120, None, ball_vel=Vec2(0, -29.8))
    lines = describe(before, after, (Shot(tick=120),), CONFIG)
    assert lines == [
        "t=2.00 s  SHOT from 17.0 m out, ball 29.8 m/s, uncontested",
        "t=2.00 s  ball: attacker -> loose, 0.5 m from the attacker",
    ]


def test_tackle_goal_and_possession_changes_each_get_a_line() -> None:
    """A tackle line with its chances, a goal, and who has the ball when it changes."""
    before = state(59, "attacker")
    after = state(60, None)
    tackle = Tackle(tick=60, outcome="loose", win_chance=0.44, loose_chance=0.24)
    lines = describe(before, after, (tackle, Goal(tick=60)), CONFIG)
    assert lines == [
        "t=1.00 s  TACKLE loose (44% win, 24% loose)",
        "t=1.00 s  GOAL",
        "t=1.00 s  ball: attacker -> loose, 0.5 m from the attacker",
    ]


def test_nothing_happening_gives_no_lines() -> None:
    """No events and no change of possession: nothing to write."""
    assert describe(state(1, "attacker"), state(2, "attacker"), (), CONFIG) == []


def test_a_sudden_change_near_the_other_player_is_logged_as_a_deflection() -> None:
    """The ball jumps from 8 to 15 m/s next to the defender while the attacker has it."""
    before = state(10, "attacker", ball_vel=Vec2(0, -8))
    defender_on_ball = Body(pos=Vec2(0, 16.0), vel=Vec2(0, 5), radius=CONFIG.player_radius)
    after = State(
        tick=11,
        ball=Body(pos=Vec2(0, 16.6), vel=Vec2(0, 15), radius=CONFIG.ball_radius),
        attacker=before.attacker,
        defender=defender_on_ball,
        possession="attacker",
    )
    assert describe(before, after, (), CONFIG) == [
        "t=0.18 s  ball deflected off the defender, 8.0 -> 15.0 m/s"
    ]


def test_a_dribble_touch_is_not_a_deflection() -> None:
    """A touch by the player who has the ball, with nobody else near, writes nothing."""
    before = state(10, "attacker", ball_vel=Vec2(0, -4))
    after = State(
        tick=11,
        ball=Body(pos=Vec2(0, 16.4), vel=Vec2(0, -9.2), radius=CONFIG.ball_radius),
        attacker=before.attacker,
        defender=before.defender,
        possession="attacker",
    )
    assert describe(before, after, (), CONFIG) == []


def test_out_says_which_line_and_who_touched_it_last() -> None:
    """An Out event gets its own line."""
    before, after = state(299, None), state(300, None)
    lines = describe(before, after, (Out(300, "touchline", "attacker"),), CONFIG)
    assert lines == ["t=5.00 s  OUT over the touchline, last touch attacker"]
