"""Drawing one frame: the pitch, the goal, the players, the ball and the F3 overlay.

Drawing only reads the state; it never changes it. Everything is drawn back to front,
so later shapes cover earlier ones.
"""

import math
from typing import TYPE_CHECKING

import pygame

from app.view import View
from sim.config import Config
from sim.state import Body, State
from sim.vec2 import Vec2

if TYPE_CHECKING:
    from app.sprites import Animator

Colour = tuple[int, int, int]

GRASS: Colour = (34, 120, 60)
GRASS_STRIPE: Colour = (38, 132, 66)
LINE_COLOUR: Colour = (240, 245, 240)
NET_COLOUR: Colour = (200, 205, 200)
NET_FILL: Colour = (30, 100, 52)
BALL_COLOUR: Colour = (255, 255, 255)
ATTACKER_COLOUR: Colour = (220, 60, 60)
DEFENDER_COLOUR: Colour = (60, 110, 220)
OUTLINE: Colour = (15, 26, 19)
OVERLAY_BG = (0, 0, 0, 160)
OVERLAY_TEXT: Colour = (255, 255, 255)

LINE_WIDTH_PX = 3

# Real pitch markings, in metres. Only drawing uses them for now; if a game rule needs
# one later, it moves into the config.
PENALTY_AREA_WIDTH = 40.32
PENALTY_AREA_DEPTH = 16.5
GOAL_AREA_WIDTH = 18.32
GOAL_AREA_DEPTH = 5.5
PENALTY_SPOT_DISTANCE = 11.0
PENALTY_ARC_RADIUS = 9.15
GOAL_DEPTH = 2.0
STRIPE_DEPTH = 5.0

MIN_BALL_RADIUS_PX = 4


def _px(view: View, pos: Vec2) -> tuple[int, int]:
    """Pitch position to a whole pixel."""
    x, y = view.world_to_screen(pos)
    return round(x), round(y)


def _rect(view: View, left: float, bottom: float, right: float, top: float) -> pygame.Rect:
    """Screen rectangle for a pitch rectangle given by its edges in metres."""
    x1, y1 = _px(view, Vec2(left, top))
    x2, y2 = _px(view, Vec2(right, bottom))
    return pygame.Rect(x1, y1, x2 - x1, y2 - y1)


def _line(surface: pygame.Surface, view: View, a: Vec2, b: Vec2) -> None:
    """Draw a pitch line between two positions."""
    pygame.draw.line(surface, LINE_COLOUR, _px(view, a), _px(view, b), LINE_WIDTH_PX)


def _box(surface: pygame.Surface, view: View, width: float, depth: float) -> None:
    """Draw a box standing on the goal line, centred on the goal (penalty or goal area)."""
    half = width / 2
    _line(surface, view, Vec2(-half, 0), Vec2(-half, depth))
    _line(surface, view, Vec2(-half, depth), Vec2(half, depth))
    _line(surface, view, Vec2(half, depth), Vec2(half, 0))


def draw_pitch(surface: pygame.Surface, view: View, config: Config) -> None:
    """Draw grass, markings and the goal."""
    surface.fill(GRASS)
    half_width = config.pitch_width / 2

    stripe = 0.0
    while stripe < config.pitch_depth:
        top = min(stripe + STRIPE_DEPTH, config.pitch_depth)
        if int(stripe // STRIPE_DEPTH) % 2 == 0:
            surface.fill(GRASS_STRIPE, _rect(view, -half_width, stripe, half_width, top))
        stripe += STRIPE_DEPTH

    corners = [
        Vec2(-half_width, 0),
        Vec2(-half_width, config.pitch_depth),
        Vec2(half_width, config.pitch_depth),
        Vec2(half_width, 0),
    ]
    pygame.draw.lines(surface, LINE_COLOUR, True, [_px(view, c) for c in corners], LINE_WIDTH_PX)

    _box(surface, view, PENALTY_AREA_WIDTH, PENALTY_AREA_DEPTH)
    _box(surface, view, GOAL_AREA_WIDTH, GOAL_AREA_DEPTH)

    spot = Vec2(0, PENALTY_SPOT_DISTANCE)
    pygame.draw.circle(surface, LINE_COLOUR, _px(view, spot), max(2, round(view.scale * 0.15)))

    # The arc is the part of a circle around the spot that lies outside the penalty area.
    rise = (PENALTY_AREA_DEPTH - PENALTY_SPOT_DISTANCE) / PENALTY_ARC_RADIUS
    start = math.asin(rise)
    steps = 32
    arc = [
        _px(view, spot + Vec2(math.cos(a), math.sin(a)) * PENALTY_ARC_RADIUS)
        for a in (start + (math.pi - 2 * start) * i / steps for i in range(steps + 1))
    ]
    pygame.draw.lines(surface, LINE_COLOUR, False, arc, LINE_WIDTH_PX)

    _draw_goal(surface, view, config)


def _draw_goal(surface: pygame.Surface, view: View, config: Config) -> None:
    """Draw the net behind the goal line and the two posts on it."""
    half = config.goal_width / 2
    net = _rect(view, -half, -GOAL_DEPTH, half, 0)
    surface.fill(NET_FILL, net)
    mesh = 0.5
    x = -half
    while x <= half + 1e-9:
        pygame.draw.line(
            surface, NET_COLOUR, _px(view, Vec2(x, 0)), _px(view, Vec2(x, -GOAL_DEPTH)), 1
        )
        x += mesh
    y = 0.0
    while y >= -GOAL_DEPTH - 1e-9:
        pygame.draw.line(
            surface, NET_COLOUR, _px(view, Vec2(-half, y)), _px(view, Vec2(half, y)), 1
        )
        y -= mesh
    pygame.draw.rect(surface, LINE_COLOUR, net, 2)
    post_px = max(3, round(view.length_to_pixels(config.post_radius)))
    for x in (-half, half):
        pygame.draw.circle(surface, LINE_COLOUR, _px(view, Vec2(x, 0)), post_px)


def draw_body(
    surface: pygame.Surface, view: View, body: Body, colour: Colour, min_radius_px: int = 0
) -> None:
    """Draw a body as a filled circle with a thin dark outline."""
    radius = max(min_radius_px, round(view.length_to_pixels(body.radius)))
    centre = _px(view, body.pos)
    pygame.draw.circle(surface, colour, centre, radius)
    pygame.draw.circle(surface, OUTLINE, centre, radius, 1)


def draw_overlay(surface: pygame.Surface, font: pygame.font.Font, lines: list[str]) -> None:
    """Draw the F3 debug overlay: a dark box in the top-left corner with one line each."""
    rendered = [font.render(text, True, OVERLAY_TEXT) for text in lines]
    pad = 8
    width = max(r.get_width() for r in rendered) + 2 * pad
    height = sum(r.get_height() for r in rendered) + 2 * pad
    box = pygame.Surface((width, height), pygame.SRCALPHA)
    box.fill(OVERLAY_BG)
    surface.blit(box, (pad, pad))
    y = 2 * pad
    for r in rendered:
        surface.blit(r, (2 * pad, y))
        y += r.get_height()


def draw_frame(
    surface: pygame.Surface,
    view: View,
    config: Config,
    state: State,
    font: pygame.font.Font,
    overlay_lines: list[str] | None,
    animator: "Animator | None" = None,
) -> None:
    """Draw a whole frame: pitch, players, ball, then the overlay if given.

    With an `animator` the players are drawn as animated footballers (app/sprites.py);
    without one, as plain circles.
    """
    draw_pitch(surface, view, config)
    if animator is None:
        draw_body(surface, view, state.attacker, ATTACKER_COLOUR)
        draw_body(surface, view, state.defender, DEFENDER_COLOUR)
    else:
        from app.sprites import draw_players  # imported here: sprites uses this module's view

        draw_players(surface, view, state, animator, ATTACKER_COLOUR, DEFENDER_COLOUR)
    draw_body(surface, view, state.ball, BALL_COLOUR, MIN_BALL_RADIUS_PX)
    if overlay_lines:
        draw_overlay(surface, font, overlay_lines)
