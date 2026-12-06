"""Tests for the animated players (TV.1): the animation memory and that drawing works.

How the players look is judged by eye; these check the logic and that frames draw.
"""

import math

import pytest

pygame = pytest.importorskip("pygame")

from app.render import ATTACKER_COLOUR, BALL_COLOUR, draw_frame  # noqa: E402
from app.sprites import SLIDE_TIME, STRIDE, Animator, slide_reach, slide_stretch  # noqa: E402
from app.view import View  # noqa: E402
from sim.config import Config  # noqa: E402
from sim.events import Tackle  # noqa: E402
from sim.state import Body, State  # noqa: E402
from sim.vec2 import Vec2  # noqa: E402

CONFIG = Config()
VIEW = View.for_config(CONFIG, width_px=1280, height_px=720)
R = CONFIG.player_radius


def state(attacker_vel: Vec2 = Vec2(0, 0), defender_vel: Vec2 = Vec2(0, 0)) -> State:
    """Attacker at (-10, 25), defender at (-10, 10), ball in open grass."""
    return State(
        tick=0,
        ball=Body(pos=Vec2(10, 20), vel=Vec2(0, 0), radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(-10, 25), vel=attacker_vel, radius=R),
        defender=Body(pos=Vec2(-10, 10), vel=defender_vel, radius=R),
    )


def test_legs_swing_with_distance_run_and_stop_when_standing() -> None:
    """At 8 m/s for 0.1 s the leg cycle moves 0.8 m / stride; standing still it does not."""
    animator = Animator()
    animator.update(state(attacker_vel=Vec2(8, 0)), seconds=0.1)
    assert animator.phase("attacker") == pytest.approx(2 * math.pi * 0.8 / STRIDE)
    assert animator.phase("defender") == 0
    before = animator.phase("attacker")
    animator.update(state(), seconds=0.5)
    assert animator.phase("attacker") == before


def test_players_face_where_they_run_and_keep_facing_when_they_stop() -> None:
    """Facing follows the velocity; standing still keeps the last facing."""
    animator = Animator()
    animator.update(state(defender_vel=Vec2(0, 3)), seconds=0.1)
    assert animator.facing("defender") == Vec2(0, 1)
    animator.update(state(), seconds=0.1)
    assert animator.facing("defender") == Vec2(0, 1)


def test_a_tackle_starts_a_slide_that_lasts_0_3_s() -> None:
    """The slide pose points at the ball as it was, with the tackle's outcome."""
    animator = Animator()
    before = state()
    animator.on_events(before, (Tackle(tick=1, outcome="loose", win_chance=0.4, loose_chance=0.2),))
    assert animator.sliding
    assert animator.slide_outcome == "loose"
    assert animator.slide_toward == before.ball.pos - before.defender.pos
    animator.update(before, seconds=SLIDE_TIME - 0.01)
    assert animator.sliding
    animator.update(before, seconds=0.02)
    assert not animator.sliding


def test_a_frame_with_animated_players_draws() -> None:
    """With an animator the players are drawn as footballers: kit colour near the
    attacker, and the ball is still drawn where it is."""
    pygame.font.init()
    surface = pygame.Surface((1280, 720))
    animator = Animator()
    s = state(attacker_vel=Vec2(6, 0))
    animator.update(s, seconds=0.2)
    draw_frame(surface, VIEW, CONFIG, s, pygame.font.Font(None, 22), None, animator=animator)
    x, y = VIEW.world_to_screen(s.attacker.pos)
    near = {
        surface.get_at((round(x) + dx, round(y) + dy))[:3]
        for dx in range(-8, 9)
        for dy in range(-8, 9)
    }
    assert ATTACKER_COLOUR in near
    bx, by = VIEW.world_to_screen(s.ball.pos)
    assert surface.get_at((round(bx), round(by)))[:3] == BALL_COLOUR


def test_the_sliding_leg_shoots_out_holds_and_pulls_back() -> None:
    """Tucked at the start, full stretch in the middle, tucked again at the end."""
    assert slide_stretch(0.0) == 0
    assert slide_stretch(0.2) == pytest.approx(0.2 / 0.35)
    assert slide_stretch(0.5) == 1
    assert slide_stretch(0.85) == pytest.approx(0.5)
    assert slide_stretch(1.0) == 0


def test_a_slide_plays_on_while_play_is_stopped_but_the_legs_do_not_run() -> None:
    """A won tackle ends the attack at once: the result screen still plays the slide out
    (and the wobble's clock), while the players stand still."""
    animator = Animator()
    moving = state(attacker_vel=Vec2(8, 0), defender_vel=Vec2(0, 5))
    animator.on_events(moving, (Tackle(tick=1, outcome="won", win_chance=0.8, loose_chance=0.1),))
    animator.pose(seconds=SLIDE_TIME / 2)
    assert animator.sliding
    assert animator.slide_left == pytest.approx(SLIDE_TIME / 2)
    assert animator.phase("attacker") == 0
    assert animator.phase("defender") == 0
    assert animator.time == pytest.approx(SLIDE_TIME / 2)
    animator.pose(seconds=SLIDE_TIME)
    assert not animator.sliding


def test_the_sliding_leg_always_reaches_out_far_enough_to_see() -> None:
    """Even with the ball right at the feet the leg reaches 0.7 m; far balls cap at 1 m."""
    assert slide_reach(0.2) == pytest.approx(0.7)
    assert slide_reach(0.6) == pytest.approx(0.7)
    assert slide_reach(1.2) == pytest.approx(0.9)
    assert slide_reach(5.0) == pytest.approx(1.0)
