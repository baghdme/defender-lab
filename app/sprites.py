"""Animated players: little top-down footballers instead of dots. Drawing only.

The simulation does not change: everything here is worked out from the states and
events the game already has. An `Animator` remembers, between frames, how far each
player's legs have swung and which way he faces, and runs the slide pose for a moment
after a tackle. `draw_players` then draws each player:

- a shadow, two legs that swing with the distance run, arms that swing the other way,
  a torso turned the way he runs in the kit colour, and a head;
- the defender, just after a tackle, sliding at the ball: one leg shot out toward it
  in the tackle's colour (green won, yellow poked loose, red missed) and a puff of dust;
- the defender, while off balance after a missed tackle, wobbling, in a darker kit.
"""

import math

import pygame

from app.view import View
from sim.events import Events, Tackle
from sim.state import Body, State
from sim.vec2 import Vec2

Colour = tuple[int, int, int]

STRIDE = 1.6
"""Metres run per full cycle of the legs (left forward, then right forward)."""
FACING_MIN_SPEED = 0.3
"""Below this speed, in metres per second, a player keeps facing the way he last ran."""
SLIDE_TIME = 0.3
"""How long the slide pose shows after a tackle, in seconds."""
SLIDE_LEAN = 0.3
"""How far the body leans toward the ball at the full stretch of a slide, in metres."""
SLIDE_REACH = 1.0
"""Longest the sliding leg reaches from the hip, in metres."""
SLIDE_MIN_REACH = 0.7
"""Shortest it reaches, so a slide shows even with the ball right at the feet."""


def slide_reach(distance: float) -> float:
    """How far the sliding leg reaches, in metres, for a ball `distance` metres away:
    to the ball (past the body's lean), at least 0.7 m and at most 1 m."""
    return min(SLIDE_REACH, max(SLIDE_MIN_REACH, distance - SLIDE_LEAN))


def slide_stretch(progress: float) -> float:
    """How far out the sliding leg is (0 tucked, 1 full) at `progress` through the slide
    (0 start, 1 end): it shoots out over the first 35%, holds, then pulls back over the
    last 30%."""
    if progress < 0.35:
        return progress / 0.35
    if progress < 0.7:
        return 1.0
    return max(0.0, (1.0 - progress) / 0.3)


SLIDE_COLOURS: dict[str, Colour] = {
    "won": (60, 220, 90),
    "loose": (245, 200, 40),
    "missed": (235, 70, 60),
}
SKIN: Colour = (224, 172, 128)
HAIR: Colour = (45, 32, 24)
SHADOW: Colour = (24, 92, 40)
DUST: Colour = (196, 186, 140)
OUTLINE: Colour = (15, 26, 19)
SOCKS: Colour = (236, 236, 228)
"""Light socks, so the swinging legs show against the grass."""

PLAYERS = ("attacker", "defender")


class Animator:
    """Remembers each player's leg swing and facing, and the slide pose after a tackle."""

    def __init__(self) -> None:
        self._phase = {name: 0.0 for name in PLAYERS}
        self._facing = {name: Vec2(0.0, -1.0) for name in PLAYERS}
        self.slide_left = 0.0
        self.slide_toward = Vec2(0.0, 1.0)
        self.slide_outcome = "missed"
        self._time = 0.0

    def phase(self, name: str) -> float:
        """How far `name`'s legs are through their cycle, in radians (grows as he runs)."""
        return self._phase[name]

    def facing(self, name: str) -> Vec2:
        """The direction `name` faces: the way he runs, or last ran."""
        return self._facing[name]

    @property
    def sliding(self) -> bool:
        """True while the defender's slide pose is showing."""
        return self.slide_left > 0

    @property
    def time(self) -> float:
        """Seconds of animation so far, for small wobbles."""
        return self._time

    def update(self, state: State, seconds: float) -> None:
        """Move the animation on by `seconds` of shown time, for the players in `state`."""
        for name in PLAYERS:
            body: Body = getattr(state, name)
            speed = body.vel.length()
            self._phase[name] += 2 * math.pi * speed * seconds / STRIDE
            if speed >= FACING_MIN_SPEED:
                self._facing[name] = body.vel.normalized()
        self.pose(seconds)

    def pose(self, seconds: float) -> None:
        """Move only the slide and the wobble on by `seconds`, while play is stopped (the
        result screen): a won tackle ends the attack at once, and its slide still plays
        out, while the players stand still."""
        self._time += seconds
        self.slide_left = max(0.0, self.slide_left - seconds)

    def on_events(self, before: State, events: Events) -> None:
        """Start the slide pose for a tackle in `events`; `before` is the state before it."""
        for event in events:
            if isinstance(event, Tackle):
                self.slide_left = SLIDE_TIME
                self.slide_toward = before.ball.pos - before.defender.pos
                self.slide_outcome = event.outcome


def _shade(colour: Colour, factor: float) -> Colour:
    """A darker (factor below 1) or lighter (above 1) version of a colour."""
    return tuple(max(0, min(255, round(c * factor))) for c in colour)  # type: ignore[return-value]


def _point(view: View, pos: Vec2) -> tuple[int, int]:
    """Pitch position to a whole pixel."""
    x, y = view.world_to_screen(pos)
    return round(x), round(y)


def _ellipse(
    view: View, centre: Vec2, along: Vec2, half_across: float, half_along: float
) -> list[tuple[int, int]]:
    """Corner points of an ellipse on the pitch: `half_along` in direction `along`,
    `half_across` sideways to it."""
    side = along.rotated(math.pi / 2)
    points = []
    for i in range(16):
        a = 2 * math.pi * i / 16
        offset = along * (math.cos(a) * half_along) + side * (math.sin(a) * half_across)
        points.append(_point(view, centre + offset))
    return points


def _width(view: View, metres: float, least: int) -> int:
    """A line width in pixels for a thickness in metres, at least `least`."""
    return max(least, round(view.length_to_pixels(metres)))


def draw_player(
    surface: pygame.Surface,
    view: View,
    body: Body,
    kit: Colour,
    phase: float,
    facing: Vec2,
    slide: tuple[Vec2, Colour, float] | None = None,
    wobble: float = 0.0,
) -> None:
    """Draw one top-down footballer.

    Args:
        surface: Where to draw.
        view: Metres to pixels.
        body: The player's body (its position is the centre).
        kit: Shirt colour.
        phase: Leg cycle, in radians.
        facing: The direction he faces.
        slide: For a slide: direction to the ball, the leg's colour, and how far the
            slide is through (1 just started, 0 over). None when not sliding.
        wobble: Angle in radians to tilt the body by (a stumble).
    """
    facing = facing.rotated(wobble)
    side = facing.rotated(math.pi / 2)
    centre = body.pos
    stretch = 0.0
    if slide is not None:
        stretch = slide_stretch(1 - slide[2])
        centre = centre + slide[0].normalized() * (SLIDE_LEAN * stretch)
    socks = SOCKS
    swing = math.sin(phase)

    shadow_centre = centre + Vec2(0.12, -0.12)
    pygame.draw.polygon(surface, SHADOW, _ellipse(view, shadow_centre, facing, 0.42, 0.3))

    leg_width = _width(view, 0.12, 3)
    if slide is None:
        for sign in (1, -1):
            hip = centre + side * (0.14 * sign)
            foot = hip + facing * (0.46 * swing * sign)
            pygame.draw.line(surface, socks, _point(view, hip), _point(view, foot), leg_width)
        for sign in (1, -1):
            hand = centre + side * (0.4 * sign) - facing * (0.16 * swing * sign)
            pygame.draw.circle(surface, SKIN, _point(view, hand), _width(view, 0.07, 2))
    else:
        toward, boot_colour, left = slide
        direction = toward.normalized()
        reach = slide_reach(toward.length())
        hip = centre + side * 0.12
        foot = hip + direction * (0.2 + (reach - 0.2) * stretch)
        if stretch > 0.6:  # dust first, so the leg and boot are drawn over it
            puff = _width(view, 0.1 + 0.2 * (1 - left), 2)
            for k, offset in enumerate((-0.2, 0.0, 0.2)):
                spot = foot + direction.rotated(math.pi / 2) * offset - direction * (0.15 + 0.1 * k)
                pygame.draw.circle(surface, DUST, _point(view, spot), puff, 1)
        back_hip = centre - side * 0.12
        back_foot = back_hip - facing * (0.15 + 0.2 * stretch)
        pygame.draw.line(surface, socks, _point(view, back_hip), _point(view, back_foot), leg_width)
        pygame.draw.line(surface, socks, _point(view, hip), _point(view, foot), leg_width + 1)
        boot = _width(view, 0.13, 4)
        pygame.draw.circle(surface, boot_colour, _point(view, foot), boot)
        pygame.draw.circle(surface, OUTLINE, _point(view, foot), boot, 1)

    torso = _ellipse(view, centre, facing, 0.34, 0.19)
    pygame.draw.polygon(surface, kit, torso)
    pygame.draw.polygon(surface, OUTLINE, torso, 1)
    head = _point(view, centre + facing * 0.04)
    pygame.draw.circle(surface, HAIR, head, _width(view, 0.11, 3))


def draw_players(
    surface: pygame.Surface,
    view: View,
    state: State,
    animator: Animator,
    attacker_kit: Colour,
    defender_kit: Colour,
) -> None:
    """Draw both players as animated footballers."""
    draw_player(
        surface,
        view,
        state.attacker,
        attacker_kit,
        animator.phase("attacker"),
        animator.facing("attacker"),
    )
    slide = None
    if animator.sliding:
        colour = SLIDE_COLOURS.get(animator.slide_outcome, SLIDE_COLOURS["missed"])
        slide = (animator.slide_toward, colour, animator.slide_left / SLIDE_TIME)
    recovering = state.recovery > 0
    wobble = 0.35 * math.sin(animator.time * 18) if recovering else 0.0
    kit = _shade(defender_kit, 0.65) if recovering else defender_kit
    facing = animator.facing("defender")
    if slide and animator.slide_toward.length() > 0:
        facing = animator.slide_toward.normalized()
    elif slide:
        slide = (facing, slide[1], slide[2])
    draw_player(
        surface, view, state.defender, kit, animator.phase("defender"), facing, slide, wobble
    )
