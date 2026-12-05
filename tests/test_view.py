"""Tests for the view: converting metres on the pitch to pixels on the screen."""

import pytest

from app.view import View
from sim.config import Config
from sim.vec2 import Vec2

CONFIG = Config()
VIEW = View.for_config(CONFIG, width_px=1280, height_px=720)
HALF_WIDTH = CONFIG.pitch_width / 2


def test_goal_line_centre_is_horizontally_centred() -> None:
    """(0, 0), the middle of the goal line, sits in the middle of the window's width."""
    x, _ = VIEW.world_to_screen(Vec2(0, 0))
    assert x == pytest.approx(1280 / 2)


def test_far_corners_are_level_and_symmetric() -> None:
    """The two far corners share a screen height and mirror each other around the centre."""
    left_x, left_y = VIEW.world_to_screen(Vec2(-HALF_WIDTH, CONFIG.pitch_depth))
    right_x, right_y = VIEW.world_to_screen(Vec2(HALF_WIDTH, CONFIG.pitch_depth))
    assert left_y == pytest.approx(right_y)
    assert left_x + right_x == pytest.approx(1280)
    assert left_x < right_x


def test_up_the_pitch_is_up_the_screen() -> None:
    """Moving up the pitch (bigger y) moves up the screen (smaller pixel y)."""
    _, near_y = VIEW.world_to_screen(Vec2(0, 0))
    _, far_y = VIEW.world_to_screen(Vec2(0, CONFIG.pitch_depth))
    assert far_y < near_y


def test_whole_area_and_goal_fit_inside_the_margin() -> None:
    """Every corner of the area, and the back of the goal, stays inside the margin."""
    points = [
        Vec2(-HALF_WIDTH, 0),
        Vec2(HALF_WIDTH, 0),
        Vec2(-HALF_WIDTH, CONFIG.pitch_depth),
        Vec2(HALF_WIDTH, CONFIG.pitch_depth),
        Vec2(0, -VIEW.below_goal_line_m),
    ]
    for point in points:
        x, y = VIEW.world_to_screen(point)
        assert VIEW.margin_px - 1e-9 <= x <= 1280 - VIEW.margin_px + 1e-9
        assert VIEW.margin_px - 1e-9 <= y <= 720 - VIEW.margin_px + 1e-9


def test_one_metre_is_scale_pixels_in_both_directions() -> None:
    """1 m across or up the pitch is the same number of pixels: the picture is not stretched."""
    x0, y0 = VIEW.world_to_screen(Vec2(0, 0))
    x1, _ = VIEW.world_to_screen(Vec2(1, 0))
    _, y1 = VIEW.world_to_screen(Vec2(0, 1))
    assert x1 - x0 == pytest.approx(VIEW.scale)
    assert y0 - y1 == pytest.approx(VIEW.scale)
    assert VIEW.length_to_pixels(2) == pytest.approx(2 * VIEW.scale)


def test_scale_uses_the_tighter_direction() -> None:
    """The scale is the largest that fits both the width and the height."""
    usable_w = 1280 - 2 * VIEW.margin_px
    usable_h = 720 - 2 * VIEW.margin_px
    depth_shown = CONFIG.pitch_depth + VIEW.below_goal_line_m
    assert VIEW.scale == pytest.approx(min(usable_w / CONFIG.pitch_width, usable_h / depth_shown))
