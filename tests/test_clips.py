"""Tests for the M1 clip tools: the filming bot, highlight labels, and clip rendering."""

from pathlib import Path

import pytest

from sim.bots import BOTS, blends, jockeys, presses
from sim.config import Config
from sim.events import BallWon, Goal, Out, Shot, Tackle
from sim.state import Body, State
from sim.vec2 import Vec2
from tools.highlights import labels_for

CONFIG = Config()
R = CONFIG.player_radius


def state(defender: Vec2, ball: Vec2 = Vec2(0, 20), ball_vel: Vec2 = Vec2(0, 0)) -> State:
    """The attacker at (0, 20.5) with the ball, the defender at `defender`."""
    return State(
        tick=0,
        ball=Body(pos=ball, vel=ball_vel, radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(0, 20.5), vel=Vec2(0, 0), radius=R),
        defender=Body(pos=defender, vel=Vec2(0, 0), radius=R),
        possession="attacker",
    )


# --- The filming bot -----------------------------------------------------------------------


def test_blends_jockeys_when_far_and_presses_when_close() -> None:
    """More than 3 m from the ball it heads goal-side like jockeys; within 3 m it presses."""
    assert "blends" in BOTS
    far = state(Vec2(6, 15))
    assert blends(far, CONFIG).move.normalized() == jockeys(far, CONFIG).move.normalized()
    assert not blends(far, CONFIG).tackle
    near = state(Vec2(0, 19.5))
    assert blends(near, CONFIG) == presses(near, CONFIG)


# --- Highlight labels ----------------------------------------------------------------------


def moment(tick: int, ball: Vec2 = Vec2(0, 20), ball_vel: Vec2 = Vec2(0, 0)) -> State:
    """A state at `tick` with the ball somewhere."""
    s = state(Vec2(5, 5), ball=ball, ball_vel=ball_vel)
    return State(s.tick + tick, s.ball, s.attacker, s.defender, s.possession)


def test_a_won_slide_is_labelled() -> None:
    """A won tackle that ends in ball won: "slide wins it", keyed on the tackle."""
    timeline = [
        (moment(10), ()),
        (moment(11), (Tackle(11, "won", 0.7, 0.1),)),
        (moment(12), (BallWon(12),)),
    ]
    labels, key = labels_for("straight", timeline)
    assert "slide wins it" in labels
    assert key == 11


def test_a_goal_is_labelled_with_the_move() -> None:
    """A shot then a goal, on a cut inside: "cut inside, goal", keyed on the shot."""
    timeline = [(moment(40), (Shot(40, contested=True),)), (moment(70), (Goal(70),))]
    labels, key = labels_for("cut inside", timeline)
    assert "cut inside, goal" in labels
    assert key == 40


def test_a_ball_coming_back_off_a_post_is_labelled() -> None:
    """The ball right at a post with its direction reversing: "off the post"."""
    post = Vec2(CONFIG.goal_width / 2, 0)
    timeline = [
        (moment(50), (Shot(50, contested=False),)),
        (moment(60, ball=post + Vec2(-0.2, 0.1), ball_vel=Vec2(10, -20)), ()),
        (moment(61, ball=post + Vec2(-0.2, 0.3), ball_vel=Vec2(-12, 8)), ()),
        (moment(100), (Out(100, "touchline", "attacker", from_shot=True),)),
    ]
    labels, key = labels_for("go wide", timeline)
    assert "off the post" in labels
    assert key == 61


def test_a_plain_attack_has_no_labels() -> None:
    """Nothing notable: no labels."""
    labels, _ = labels_for("straight", [(moment(1), ()), (moment(2), ())])
    assert labels == []


# --- Rendering ---------------------------------------------------------------------------


def test_clip_frames_and_files(tmp_path: Path) -> None:
    """A rendered attack gives frames of the asked size; GIF and MP4 files are written."""
    pytest.importorskip("pygame")
    pytest.importorskip("PIL")
    pytest.importorskip("imageio_ffmpeg")
    from tools.clip import render_frames, write_gif, write_mp4
    from tools.highlights import record_attacks

    recording = record_attacks(seed=0, numbers=[1], bot="blends", config=CONFIG)
    frames = list(render_frames(recording, [1], CONFIG, size=(320, 180), captions={1: "test"}))
    steps = sum(count for count, _, _ in recording.attacks[0].steps)
    assert len(frames) >= steps // 2
    assert frames[0].size == (320, 180)
    write_gif(frames[:20], tmp_path / "a.gif", fps=30)
    write_mp4(frames[:20], tmp_path / "a.mp4", fps=30)
    assert (tmp_path / "a.gif").stat().st_size > 0
    assert (tmp_path / "a.mp4").stat().st_size > 0


def test_the_camera_zooms_in_for_the_key_moment() -> None:
    """Around the key moment the camera frames the same action closer."""
    pytest.importorskip("pygame")
    from tools.clip import CANVAS, Camera
    from app.view import View

    view = View.for_config(CONFIG, *CANVAS)
    s = state(Vec2(0, 19.5))
    _, _, wide = Camera.aim(view, s)
    _, _, close = Camera.aim(view, s, close=True)
    assert close < wide
