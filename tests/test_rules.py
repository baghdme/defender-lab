"""Tests for the P4 rules: last touch, out, ball won, time limit, run-off, and who wins.

An attack ends on the first decisive event. The rules are plain code over the events, so
a person and the RL defender are judged by exactly the same rules.
"""

import numpy as np
import pytest

from sim.config import Config
from sim.events import BallWon, Goal, Out, Shot, Timeout
from sim.goal import crossed_line
from sim.rules import Outcome, attack_outcome
from sim.shoot import contested
from sim.state import Body, Intent, Intents, Shoot, State
from sim.step import step
from sim.vec2 import Vec2

CONFIG = Config()
R = CONFIG.player_radius
STILL = Intents(attacker=Intent(), defender=Intent())


def body(x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> Body:
    """A player at (x, y) moving at (vx, vy)."""
    return Body(pos=Vec2(x, y), vel=Vec2(vx, vy), radius=R)


def ball(x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> Body:
    """The ball at (x, y) moving at (vx, vy)."""
    return Body(pos=Vec2(x, y), vel=Vec2(vx, vy), radius=CONFIG.ball_radius)


def run(state: State, steps: int, intents: Intents = STILL, seed: int = 0) -> list:
    """Step `steps` times; return (state, events) after each."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(steps):
        state, events = step(state, intents, rng, CONFIG)
        out.append((state, events))
    return out


def all_events(results: list) -> list:
    """Every event from a run, in order."""
    return [e for _, events in results for e in events]


# --- Last touch ----------------------------------------------------------------------------


def test_last_touch_follows_dribble_shot_and_control() -> None:
    """A dribble touch and a shot are the attacker's; gaining control is the gainer's."""
    state = State(0, ball(0.5, 20), body(0, 20, vx=5), body(20, 33), possession="attacker")
    (new, _), *_ = run(state, 1, Intents(Intent(move=Vec2(1, 0)), Intent()))
    assert new.last_touch == "attacker"

    shooter = State(0, ball(0, 15.5), body(0, 16), body(20, 33), possession="attacker")
    shoot = Intents(Intent(shoot=Shoot(Vec2(2, 0), 1.0)), Intent())
    (after_shot, events), *_ = run(shooter, 1, shoot)
    assert [type(e) for e in events] == [Shot] and after_shot.last_touch == "attacker"

    loose = State(0, ball(0.75, 10, vx=-5), body(20, 33), body(0, 10), last_touch="attacker")
    (collected, _), *_ = run(loose, 1)
    assert collected.possession == "defender" and collected.last_touch == "defender"


def test_a_bounce_off_a_player_counts_as_their_touch() -> None:
    """A fast ball (too fast to control) bouncing off the defender: last touch defender."""
    state = State(0, ball(0, 10.7, vy=-20), body(20, 33), body(0, 10), last_touch="attacker")
    results = run(state, 3)
    assert results[-1][0].last_touch == "defender"


# --- Out -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ((Vec2(33.9, 20), Vec2(34.1, 20)), "touchline"),
        ((Vec2(-33.9, 20), Vec2(-34.1, 20)), "touchline"),
        ((Vec2(5, 34.9), Vec2(5, 35.1)), "far edge"),
        ((Vec2(10, 0.1), Vec2(10, -0.1)), "goal line"),
        ((Vec2(0, 0.1), Vec2(0, -0.1)), None),  # in the goal mouth: a goal, not out
        ((Vec2(5, 10), Vec2(6, 11)), None),
    ],
    ids=["right", "left", "far edge", "goal line wide", "goal mouth", "inside"],
)
def test_which_line_a_path_crosses(path: tuple[Vec2, Vec2], line: str | None) -> None:
    """The ball's centre crossing a line of the area; the goal mouth is not out."""
    assert crossed_line(path, CONFIG) == line


def test_out_fires_once_with_the_line_and_the_last_touch() -> None:
    """Rolled over the touchline off the attacker: one Out event."""
    state = State(0, ball(33, 20, vx=8), body(0, 10), body(-20, 33), last_touch="attacker")
    outs = [e for e in all_events(run(state, 60)) if isinstance(e, Out)]
    assert len(outs) == 1
    assert (outs[0].line, outs[0].last_touch) == ("touchline", "attacker")


def test_a_fast_ball_cannot_skip_the_out() -> None:
    """At 35 m/s the ball jumps 0.58 m per step; the line is still caught."""
    state = State(0, ball(33.8, 20, vx=35), body(0, 10), body(-20, 33), last_touch="attacker")
    (_, events), *_ = run(state, 1)
    assert [type(e) for e in events] == [Out]


# --- Ball won and time ---------------------------------------------------------------------


def test_ball_won_fires_when_the_defender_gains_possession() -> None:
    """A slow ball rolling to the defender: one BallWon event."""
    state = State(0, ball(0.75, 10, vx=-5), body(20, 33), body(0, 10), last_touch="attacker")
    (new, events), *_ = run(state, 1)
    assert new.possession == "defender"
    assert events == (BallWon(tick=new.tick),)


def test_time_limit_comes_from_the_config() -> None:
    """Timeout fires exactly once, on the update that reaches the limit."""
    limit_ticks = round(CONFIG.attack_time_limit / CONFIG.dt)
    state = State(limit_ticks - 2, ball(0, 20), body(0, 25), body(0, 10))
    results = run(state, 4)
    timeouts = [(s.tick, e) for s, events in results for e in events if isinstance(e, Timeout)]
    assert timeouts == [(limit_ticks, Timeout(tick=limit_ticks))]


def test_default_time_limit_is_20_s() -> None:
    """20 s for playing; training uses its own config with 12 s (P6)."""
    assert CONFIG.attack_time_limit == 20.0


# --- Run-off -------------------------------------------------------------------------------


def test_players_can_go_2_m_past_a_line_but_no_further() -> None:
    """Running out over the touchline for 3 s: the body stops 2 m past the line."""
    state = State(0, ball(0, 20), body(30, 20), body(-20, 10))
    run_out = Intents(Intent(move=Vec2(1, 0)), Intent())
    xs = [s.attacker.pos.x for s, _ in run(state, 180, run_out)]
    edge = CONFIG.pitch_width / 2 + CONFIG.run_off
    assert max(xs) + R == pytest.approx(edge, abs=1e-6)
    assert max(xs) > CONFIG.pitch_width / 2  # really past the line


# --- Who wins ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("events", "outcome"),
    [
        ((Goal(1),), Outcome("attacker", "goal")),
        ((BallWon(1),), Outcome("defender", "ball won")),
        ((Out(1, "goal line", "attacker"),), Outcome("defender", "wide")),
        ((Out(1, "touchline", "attacker"),), Outcome("defender", "out")),
        ((Out(1, "far edge", "defender"),), Outcome("defender", "out")),
        ((Out(1, "goal line", "defender"),), Outcome("defender", "out")),
        ((Out(1, "touchline", None),), Outcome("defender", "out")),
        ((Timeout(1),), Outcome("defender", "time")),
        ((Shot(1),), None),
        ((), None),
        ((Timeout(1), Goal(1)), Outcome("attacker", "goal")),
    ],
    ids=[
        "goal",
        "ball won",
        "wide off attacker",
        "out off attacker",
        "out off defender",
        "goal line off defender",
        "out, nobody touched",
        "time",
        "a shot alone",
        "nothing",
        "goal beats time",
    ],
)
def test_who_wins(events: tuple, outcome: Outcome | None) -> None:
    """The rules table from the spec; a goal wins over anything in the same update."""
    assert attack_outcome(events) == outcome


# --- Missed chances (added after Mohamad's session: beaten, then a wide shot) -------------


@pytest.mark.parametrize(
    ("defender", "expected"),
    [
        (Vec2(1.5, 16), True),  # within 2 m of the shooter: pressure
        (Vec2(0.5, 9), True),  # in the line between ball and goal: in the way
        (Vec2(0, 22), False),  # behind the shooter: beaten
        (Vec2(8, 12), False),  # far off to the side
    ],
    ids=["pressure", "in the way", "beaten, behind", "far to the side"],
)
def test_whether_a_shot_is_contested(defender: Vec2, expected: bool) -> None:
    """Contested: the defender within 2 m of the shooter, or within 2 m of the line from
    the ball to the middle of the goal and between them."""
    shooter, shot_ball = body(0, 16), ball(0, 15.5)
    assert contested(shot_ball, shooter, body(defender.x, defender.y), CONFIG) is expected


def test_the_shot_event_says_whether_it_was_contested() -> None:
    """Through step(): a shot with the defender far behind is not contested."""
    state = State(0, ball(0, 15.5), body(0, 16), body(0, 25), possession="attacker")
    shoot = Intents(Intent(shoot=Shoot(Vec2(2, 0), 1.0)), Intent())
    (_, events), *_ = run(state, 1, shoot)
    (shot,) = [e for e in events if isinstance(e, Shot)]
    assert shot.contested is False


@pytest.mark.parametrize(
    ("history", "outcome"),
    [
        (
            (Shot(1, contested=False), Out(9, "goal line", "attacker", from_shot=True)),
            Outcome("nobody", "missed"),
        ),
        (
            (Shot(1, contested=True), Out(9, "goal line", "attacker", from_shot=True)),
            Outcome("defender", "wide"),
        ),
        ((Out(9, "goal line", "attacker"),), Outcome("defender", "wide")),
        ((Shot(1, contested=False), Out(9, "touchline", "defender")), Outcome("defender", "out")),
    ],
    ids=["beaten, missed", "contested, wide", "dribbled over the line", "blocked out"],
)
def test_a_wide_shot_counts_only_if_the_defender_contested_it(
    history: tuple, outcome: Outcome
) -> None:
    """Over the goal line off the attacker after an uncontested shot: nobody wins."""
    assert attack_outcome(history) == outcome


@pytest.mark.parametrize(
    ("history", "outcome"),
    [
        (
            (Shot(1, contested=False), Out(150, "touchline", "attacker", from_shot=True)),
            Outcome("nobody", "missed"),
        ),
        (
            (Shot(1, contested=False), Out(60, "far edge", "attacker", from_shot=True)),
            Outcome("nobody", "missed"),
        ),
        (
            (Shot(1, contested=False), Out(200, "touchline", "attacker", from_shot=False)),
            Outcome("defender", "out"),
        ),
        (
            (Shot(1, contested=True), Out(60, "touchline", "attacker", from_shot=True)),
            Outcome("defender", "out"),
        ),
    ],
    ids=["off the post, over the touchline", "over the far edge", "played since", "contested"],
)
def test_an_uncontested_shot_going_out_before_anyone_plays_it_is_a_missed_chance(
    history: tuple, outcome: Outcome
) -> None:
    """Found by Mohamad, twice: beaten, the shot hit a post and rolled out over a
    touchline (once after 2.5 s). However long it rolls, while nobody has played the ball
    since the shot, an uncontested shot going out is a missed chance. If it was played
    since (touched, controlled, tackled, or off a player), the normal out rule applies."""
    assert attack_outcome(history) == outcome


def test_the_shot_flight_survives_a_post_but_ends_on_a_player() -> None:
    """Off a post the ball is still the shot; off the defender's body it has been played."""
    off_post = State(0, ball(3.66, 1.0, vy=-20), body(-20, 30), body(-20, 10), shot_in_flight=True)
    after_post = run(off_post, 6)[-1][0]
    assert after_post.ball.vel.y > 0  # bounced back off the post
    assert after_post.shot_in_flight

    at_player = State(0, ball(0, 10.7, vy=-20), body(20, 33), body(0, 10), shot_in_flight=True)
    after_player = run(at_player, 3)[-1][0]
    assert not after_player.shot_in_flight


def test_a_shot_starts_the_flight() -> None:
    """Through step(): right after a shot, the ball is in the shot's flight."""
    state = State(0, ball(0, 15.5), body(0, 16), body(0, 25), possession="attacker")
    shoot = Intents(Intent(shoot=Shoot(Vec2(2, 0), 1.0)), Intent())
    (after, _), *_ = run(state, 1, shoot)
    assert after.shot_in_flight


# --- Own goals (added after Mohamad's session: a poke bounced off him into his own goal) ---


def test_a_goal_records_who_touched_it_last() -> None:
    """A ball rolling into the goal after bouncing off the defender: Goal says so."""
    state = State(0, ball(0, 2, vy=-10), body(10, 20), body(8, 10), last_touch="defender")
    goals = [e for e in all_events(run(state, 30)) if isinstance(e, Goal)]
    assert goals == [Goal(tick=goals[0].tick, last_touch="defender")]


def test_an_own_goal_is_still_a_goal_for_the_attacker() -> None:
    """Conceded either way, but labelled as an own goal."""
    assert attack_outcome((Goal(1, last_touch="defender"),)) == Outcome("attacker", "own goal")
    assert attack_outcome((Goal(1, last_touch="attacker"),)) == Outcome("attacker", "goal")
