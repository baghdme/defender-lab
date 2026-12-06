"""Collisions: finding who overlaps whom, then pushing them apart and bouncing them.

Every body and post is a circle. Two circles overlap when the distance between their
centres is less than their radii added together; exactly touching does not count.

Detection (`find_contacts`) gathers every contact first; response (`resolve_contacts`)
then handles them one by one in the same fixed order. The ball's whole-path check,
so a fast ball cannot pass through anything, is in `sim/sweep.py`.
"""

import dataclasses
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

    The edges are the lines of the area pushed out by the run-off strip
    (`config.run_off`), so players can go that far past a line before being stopped.
    The edge is `a` and the player is `b`, so each normal points back into the area.
    A player in a corner can touch two edges at once.

    Args:
        name: The player's name, used as `b` in each contact.
        body: The player's body.
        config: Gives the size of the area.
    """
    half_width = config.pitch_width / 2 + config.run_off
    x, y, r = body.pos.x, body.pos.y, body.radius
    edges = (
        ("left edge", -half_width - (x - r), Vec2(1.0, 0.0)),
        ("right edge", (x + r) - half_width, Vec2(-1.0, 0.0)),
        ("goal line", -config.run_off - (y - r), Vec2(0.0, 1.0)),
        ("far edge", (y + r) - (config.pitch_depth + config.run_off), Vec2(0.0, -1.0)),
    )
    return tuple(
        Contact(a=edge, b=name, normal=normal, depth=depth)
        for edge, depth, normal in edges
        if depth > 0
    )


def find_contacts(
    state: State, config: Config, ball_ignores: tuple[str, ...] | None = None
) -> tuple[Contact, ...]:
    """Every contact in the state, gathered before any is resolved.

    Pairs are checked in a fixed order, so the same state always gives the same
    contacts in the same order:

    1. attacker and defender
    2. each player and each post
    3. the ball and each player
    4. the ball and each post
    5. each player and the edges of the area

    The ball never touches an edge: it is allowed to leave the area. It never touches
    the players named in `ball_ignores` either (by default the player in possession,
    whose dribble touches replace the bounce).
    """
    if ball_ignores is None:
        ball_ignores = (state.possession,) if state.possession else ()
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
        if name in ball_ignores:
            continue
        found.append(circle_contact("ball", ball.pos, ball.radius, name, player.pos, player.radius))
    for post_name, post_pos in posts:
        found.append(
            circle_contact("ball", ball.pos, ball.radius, post_name, post_pos, config.post_radius)
        )

    contacts = tuple(c for c in found if c is not None)
    edges = tuple(c for name, player in players for c in edge_contacts(name, player, config))
    return contacts + edges


BALL = "ball"
PLAYERS = ("attacker", "defender")


def _kind(name: str) -> str:
    """Return "ball", "player", or "fixed" (a post or an edge, which never moves)."""
    if name == BALL:
        return "ball"
    if name in PLAYERS:
        return "player"
    return "fixed"


def _shares(kind_a: str, kind_b: str) -> tuple[float, float]:
    """How much of each correction each side takes, from how heavy they are.

    Two players weigh the same, so each takes half. A player weighs about 170 times
    more than the ball, so the ball takes it all. Posts and edges never move.
    """
    if kind_a == kind_b == "player":
        return 0.5, 0.5
    if kind_a == "ball":
        return 1.0, 0.0
    if kind_b == "ball":
        return 0.0, 1.0
    if kind_a == "fixed":
        return 0.0, 1.0
    return 1.0, 0.0


def _bounciness(kind_a: str, kind_b: str, config: Config) -> float:
    """The bounciness for a pair: 0 = no bounce, 1 = perfect bounce.

    Edges use 0: a player at an edge just stops moving out.
    """
    kinds = {kind_a, kind_b}
    if kinds == {"player"}:
        return config.bounce_player_player
    if kinds == {"ball", "player"}:
        return config.bounce_ball_player
    if kinds == {"ball", "fixed"}:
        return config.bounce_ball_post
    return config.bounce_player_post


def _body(state: State, name: str) -> Body | None:
    """The body with this name, or None for a post or an edge."""
    return getattr(state, name) if _kind(name) != "fixed" else None


def resolve_contacts(state: State, contacts: tuple[Contact, ...], config: Config) -> State:
    """Push every contact apart and fix the velocities, in the order given.

    For each contact:

    1. Push apart along the contact's normal by its depth, split by `_shares`.
    2. If the two are still moving into each other along the normal, reverse that part
       of their relative speed and scale it by the pair's bounciness. Bodies already
       separating keep their velocities.

    Each contact uses the bodies as earlier contacts left them, but its depth and normal
    come from detection. A body squeezed between two others can keep a small overlap
    for one step; the next step fixes it.

    Args:
        state: The world after every body has moved this step.
        contacts: The contacts found in `state`, from `find_contacts`.
        config: Gives the bounciness of each pair.

    Returns:
        A new state with the contacts resolved. The given state is not changed.
    """
    for contact in contacts:
        kind_a, kind_b = _kind(contact.a), _kind(contact.b)
        share_a, share_b = _shares(kind_a, kind_b)
        a, b = _body(state, contact.a), _body(state, contact.b)
        n = contact.normal

        vel_a = a.vel if a is not None else Vec2(0.0, 0.0)
        vel_b = b.vel if b is not None else Vec2(0.0, 0.0)
        approach = (vel_b - vel_a).dot(n)  # below zero: moving into each other
        push = 0.0
        if approach < 0:
            push = -(1 + _bounciness(kind_a, kind_b, config)) * approach

        if a is not None and share_a > 0:
            a = dataclasses.replace(
                a,
                pos=a.pos - n * (contact.depth * share_a),
                vel=a.vel - n * (push * share_a),
            )
            state = dataclasses.replace(state, **{contact.a: a})
        if b is not None and share_b > 0:
            b = dataclasses.replace(
                b,
                pos=b.pos + n * (contact.depth * share_b),
                vel=b.vel + n * (push * share_b),
            )
            state = dataclasses.replace(state, **{contact.b: b})
    return state
