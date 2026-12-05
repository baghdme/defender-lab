"""Collision detection: who overlaps whom, how deep, and in which direction.

Every body and post is a circle. Two circles overlap when the distance between their
centres is less than their radii added together; exactly touching does not count.

This module only finds contacts. Pushing bodies apart and bouncing them is collision
response (T2.3), and checking the ball's whole path within a step is T2.4.
"""

from dataclasses import dataclass

from sim.config import Config
from sim.state import Body, State
from sim.vec2 import Vec2

SAME_CENTRE_NORMAL = Vec2(0.0, 1.0)
"""Direction used when two centres are exactly on top of each other, so there is no
direction between them. Fixed, so the result is always the same."""


@dataclass(frozen=True, slots=True)
class Contact:
    """Two things overlapping at one moment.

    Attributes:
        a: Name of the first thing, such as "attacker", "ball", "left post" or
            "right edge".
        b: Name of the second thing.
        normal: Direction of length 1 pointing from `a` towards `b`. Pushing `b` along
            it, or `a` against it, separates them.
        depth: How far they overlap, in metres. Always more than zero.
    """

    a: str
    b: str
    normal: Vec2
    depth: float


def circle_contact(
    a: str, pos_a: Vec2, radius_a: float, b: str, pos_b: Vec2, radius_b: float
) -> Contact | None:
    """The contact between two circles, or None if they do not overlap.

    Args:
        a: Name of the first circle.
        pos_a: Centre of the first circle.
        radius_a: Radius of the first circle.
        b: Name of the second circle.
        pos_b: Centre of the second circle.
        radius_b: Radius of the second circle.
    """
    offset = pos_b - pos_a
    distance = offset.length()
    depth = radius_a + radius_b - distance
    if depth <= 0:
        return None
    normal = offset * (1 / distance) if distance > 0 else SAME_CENTRE_NORMAL
    return Contact(a=a, b=b, normal=normal, depth=depth)


def post_positions(config: Config) -> tuple[Vec2, Vec2]:
    """Centres of the left and right posts, on the goal line."""
    half = config.goal_width / 2
    return Vec2(-half, 0.0), Vec2(half, 0.0)


def edge_contacts(name: str, body: Body, config: Config) -> tuple[Contact, ...]:
    """Contacts between a player's body and the edges of the area it pokes past.

    The edge is `a` and the player is `b`, so each normal points back into the area.
    A player in a corner can touch two edges at once.

    Args:
        name: The player's name, used as `b` in each contact.
        body: The player's body.
        config: Gives the size of the area.
    """
    half_width = config.pitch_width / 2
    x, y, r = body.pos.x, body.pos.y, body.radius
    edges = (
        ("left edge", -half_width - (x - r), Vec2(1.0, 0.0)),
        ("right edge", (x + r) - half_width, Vec2(-1.0, 0.0)),
        ("goal line", 0.0 - (y - r), Vec2(0.0, 1.0)),
        ("far edge", (y + r) - config.pitch_depth, Vec2(0.0, -1.0)),
    )
    return tuple(
        Contact(a=edge, b=name, normal=normal, depth=depth)
        for edge, depth, normal in edges
        if depth > 0
    )


def find_contacts(state: State, config: Config) -> tuple[Contact, ...]:
    """Every contact in the state, gathered before any is resolved.

    Pairs are checked in a fixed order, so the same state always gives the same
    contacts in the same order:

    1. attacker and defender
    2. each player and each post
    3. the ball and each player
    4. the ball and each post
    5. each player and the edges of the area

    The ball never touches an edge: it is allowed to leave the area.
    """
    players = (("attacker", state.attacker), ("defender", state.defender))
    left, right = post_positions(config)
    posts = (("left post", left), ("right post", right))
    ball = state.ball

    found: list[Contact | None] = []
    found.append(
        circle_contact(
            "attacker",
            state.attacker.pos,
            state.attacker.radius,
            "defender",
            state.defender.pos,
            state.defender.radius,
        )
    )
    for name, player in players:
        for post_name, post_pos in posts:
            found.append(
                circle_contact(
                    name, player.pos, player.radius, post_name, post_pos, config.post_radius
                )
            )
    for name, player in players:
        found.append(circle_contact("ball", ball.pos, ball.radius, name, player.pos, player.radius))
    for post_name, post_pos in posts:
        found.append(
            circle_contact("ball", ball.pos, ball.radius, post_name, post_pos, config.post_radius)
        )

    contacts = tuple(c for c in found if c is not None)
    edges = tuple(c for name, player in players for c in edge_contacts(name, player, config))
    return contacts + edges
