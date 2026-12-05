"""Dribble touches: how the player in possession keeps the ball while running.

The ball rolls free. Whenever it comes back within reach, the player gives it a touch:
a push in the direction they wish to go, 15% faster than they are running, turned and
scaled by small random errors from the episode's seeded generator. Between touches the
player's body runs to the ball by itself (dribble assist, in `step()`).
"""

import math

import numpy as np

from sim.config import Config
from sim.state import Body
from sim.vec2 import Vec2


def moving_away(ball: Body, player: Body) -> bool:
    """True if the ball is moving away from the player along the line between them."""
    offset = ball.pos - player.pos
    return (ball.vel - player.vel).dot(offset.normalized()) > 0


def touch(
    ball: Body, player: Body, wish: Vec2, rng: np.random.Generator, config: Config
) -> Body | None:
    """The ball after a dribble touch, or None if no touch happens this update.

    A touch happens when all of these hold:

    - the ball is within reach of the player's centre;
    - the player wishes to move (a standing player leaves the ball at their feet);
    - the ball is not moving away from them along the line from player to ball.

    Two numbers are drawn from the bell curve, always in this order: first the
    direction error, then the strength error.

    Args:
        ball: The ball now.
        player: The player in possession, with this update's velocity.
        wish: The player's intent to move.
        rng: The episode's seeded random generator.
        config: Gives the reach, the touch speed factor and the typical errors.
    """
    offset = ball.pos - player.pos
    if offset.length() > config.reach:
        return None
    direction = wish.clamped(1.0).normalized()
    if direction.length() == 0:
        return None
    if moving_away(ball, player):
        return None

    turn = math.radians(rng.normal() * config.touch_direction_error)
    strength = 1 + rng.normal() * config.touch_strength_error
    speed = player.vel.length() * config.touch_speed_factor * strength
    return Body(pos=ball.pos, vel=direction.rotated(turn) * speed, radius=ball.radius)
