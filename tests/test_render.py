"""Tests for drawing a frame. They draw onto an off-screen canvas, so no window is needed.

These only check that drawing works and lands in the right places. Whether the pitch
looks right is checked by eye.
"""

import pytest

pygame = pytest.importorskip("pygame")

from app.render import BALL_COLOUR, LINE_COLOUR, draw_frame  # noqa: E402
from app.view import View  # noqa: E402
from sim.config import Config  # noqa: E402
from sim.state import Body, State  # noqa: E402
from sim.vec2 import Vec2  # noqa: E402

CONFIG = Config()
VIEW = View.for_config(CONFIG, width_px=1280, height_px=720)


def make_state() -> State:
    """Ball in open grass, players elsewhere."""
    return State(
        tick=42,
        ball=Body(pos=Vec2(25, 25), vel=Vec2(0, 0), radius=CONFIG.ball_radius),
        attacker=Body(pos=Vec2(-10, 28), vel=Vec2(0, 0), radius=CONFIG.player_radius),
        defender=Body(pos=Vec2(-10, 8), vel=Vec2(0, 0), radius=CONFIG.player_radius),
    )


@pytest.fixture(scope="module")
def font() -> "pygame.font.Font":
    """A default font, available without opening a window."""
    pygame.font.init()
    return pygame.font.Font(None, 22)


def pixel(surface: "pygame.Surface", pos: Vec2) -> tuple[int, int, int]:
    """Colour of the screen pixel at a pitch position."""
    x, y = VIEW.world_to_screen(pos)
    r, g, b, _ = surface.get_at((round(x), round(y)))
    return r, g, b


def test_frame_draws_without_overlay(font: "pygame.font.Font") -> None:
    """A full frame draws; the goal line and the ball appear where they should."""
    surface = pygame.Surface((1280, 720))
    draw_frame(surface, VIEW, CONFIG, make_state(), font, overlay_lines=None)
    assert pixel(surface, Vec2(-25, 0)) == LINE_COLOUR
    assert pixel(surface, Vec2(25, 25)) == BALL_COLOUR


def test_frame_draws_with_overlay(font: "pygame.font.Font") -> None:
    """The F3 overlay draws on top without errors."""
    surface = pygame.Surface((1280, 720))
    lines = ["tick 42", "fps 60.0", "hash 0123456789abcdef"]
    draw_frame(surface, VIEW, CONFIG, make_state(), font, overlay_lines=lines)
