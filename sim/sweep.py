"""The ball's whole-path check: a fast ball can never pass through a post or a player.

Within one step the ball travels a straight line. Instead of only checking where it
ends up, `sweep_ball` finds the first moment along that line where it would touch a post
or a player, puts it there, bounces it, and lets it travel the rest of the step in its
new direction. Players move during the step too, so each player is checked using the
ball's motion relative to them.
"""

import math
from dataclasses import dataclass

from sim.config import Config
from sim.state import Body
from sim.vec2 import Vec2

MAX_BOUNCES = 4
"""Most bounces handled in one step. After that the ball travels the rest of the step
in a straight line; the overlap check in `step()` still catches anything left."""


@dataclass(frozen=True, slots=True)
class Obstacle:
    """Something the ball can hit, as it moves during one step.

    Attributes:
        pos: Centre at the start of the step, in metres.
        vel: Velocity during the step, in metres per second. Zero for a post.
        radius: Radius, in metres.
        bounciness: How bouncy the ball is off it (0 = no bounce, 1 = perfect).
        name: "attacker", "defender", "left post" or "right post".
    """

    pos: Vec2
    vel: Vec2
    radius: float
    bounciness: float
    name: str = ""


@dataclass(frozen=True, slots=True)
class Swept:
    """Where the ball's step took it.

    Attributes:
        ball: The ball at the end of the step.
        path: Every corner of its path in order: the start, each bounce point, and the
            end. Each pair of neighbours is one straight piece.
        hits: Names of what it bounced off, in order.
    """

    ball: Body
    path: tuple[Vec2, ...]
    hits: tuple[str, ...] = ()


def time_of_impact(offset: Vec2, rel_vel: Vec2, touch: float, t_max: float) -> float | None:
    """The first moment, from now, at which two moving circles touch.

    Seen from the second circle, the first starts at `offset` and moves in a straight
    line at `rel_vel`. They touch when the distance between centres equals `touch` (the
    radii added together). Solving `|offset + rel_vel × t| = touch` for t is a quadratic
    equation; its smaller answer is the moment of first touch.

    Args:
        offset: Position of the first centre minus the second, now.
        rel_vel: Velocity of the first minus the second.
        touch: The radii added together.
        t_max: Latest moment that counts, in seconds.

    Returns:
        The time in seconds, from 0 to `t_max`, or None if they do not touch by then or
        are not moving closer. If they already overlap and are moving closer, 0.
    """
    closing = offset.dot(rel_vel)
    if closing >= 0:
        return None  # moving apart, or sideways: the gap is not shrinking
    a = rel_vel.dot(rel_vel)
    c = offset.dot(offset) - touch * touch
    if c <= 0:
        return 0.0  # already touching and still moving closer
    discriminant = closing * closing - a * c
    if discriminant < 0:
        return None  # the line passes wide
    t = (-closing - math.sqrt(discriminant)) / a
    return t if t <= t_max else None


def obstacles(
    attacker: Body,
    defender: Body,
    posts: tuple[Vec2, Vec2],
    config: Config,
    ignore: tuple[str, ...] = (),
) -> tuple[Obstacle, ...]:
    """The posts and both players as obstacles for the ball, in a fixed order.

    Args:
        attacker: The attacker at the start of the step, with this step's velocity.
        defender: The defender at the start of the step, with this step's velocity.
        posts: Centres of the left and right posts.
        config: Gives the radii and the bounciness.
        ignore: Names of players to leave out: the player in possession, whose touches
            replace the bounce, and any player who can control the loose ball, who
            collects it instead of bouncing it.
    """
    still = Vec2(0.0, 0.0)
    players = (("attacker", attacker), ("defender", defender))
    return tuple(
        Obstacle(player.pos, player.vel, player.radius, config.bounce_ball_player, name)
        for name, player in players
        if name not in ignore
    ) + (
        Obstacle(posts[0], still, config.post_radius, config.bounce_ball_post, "left post"),
        Obstacle(posts[1], still, config.post_radius, config.bounce_ball_post, "right post"),
    )


def sweep_ball(ball: Body, things: tuple[Obstacle, ...], dt: float) -> Swept:
    """Move the ball for one step along its path, bouncing off the first thing it touches.

    Repeats for the rest of the step after each bounce, up to `MAX_BOUNCES` times. A
    bounce works like collision response: the part of the relative velocity moving into
    the obstacle is reversed and scaled by its bounciness.

    Args:
        ball: The ball at the start of the step, with this step's velocity.
        things: What it can hit, from `obstacles`.
        dt: Length of the step, in seconds.

    Returns:
        The ball at the end of the step and the corners of its path.
    """
    pos, vel = ball.pos, ball.vel
    elapsed, left = 0.0, dt
    path = [pos]
    hits: list[str] = []

    for _ in range(MAX_BOUNCES):
        first: tuple[float, Obstacle] | None = None
        for thing in things:
            thing_pos = thing.pos + thing.vel * elapsed
            t = time_of_impact(pos - thing_pos, vel - thing.vel, ball.radius + thing.radius, left)
            if t is not None and (first is None or t < first[0]):
                first = (t, thing)
        if first is None:
            break

        t, thing = first
        pos = pos + vel * t
        elapsed += t
        left -= t
        path.append(pos)
        hits.append(thing.name)

        normal = (thing.pos + thing.vel * elapsed - pos).normalized()  # ball → obstacle
        approach = (thing.vel - vel).dot(normal)  # below zero: moving into each other
        if approach < 0:
            vel = vel + normal * ((1 + thing.bounciness) * approach)

    pos = pos + vel * left
    path.append(pos)
    return Swept(
        ball=Body(pos=pos, vel=vel, radius=ball.radius), path=tuple(path), hits=tuple(hits)
    )
