"""Dribble touches: how the player in possession keeps the ball while running.

The ball rolls free. Whenever it comes back within reach, the player gives it a touch:
a push toward the direction they wish to go, planned 15% faster than they are running,
turned and scaled by small random errors from the episode's seeded generator. A touch
is a push of limited strength: it changes the ball's velocity by at most 4 m/s away from
the player's own, so a sharp turn at speed takes several touches, except for a small
chance of a heavy touch that does it all at once. Between touches the player's body runs
to the ball by itself (dribble assist, in `step()`).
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

    The planned velocity is the wish direction × 1.15 × the player's speed, or the
    wished speed (wish length × max speed) if that is lower, with the two errors. The
    ball gets the player's velocity plus the difference to the planned velocity, capped
    at `touch_max_change`. If the difference is bigger than that, one even number decides
    whether the touch is heavy (`heavy_touch_chance`): then nothing is capped.

    Numbers drawn, always in this order: the direction error and the strength error
    (bell curve), then, only when the cap would apply, the heavy-touch roll.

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
    wish = wish.clamped(1.0)
    direction = wish.normalized()
    if direction.length() == 0:
        return None
    if moving_away(ball, player):
        return None

    turn = math.radians(rng.normal() * config.touch_direction_error)
    strength = 1 + rng.normal() * config.touch_strength_error
    run = min(player.vel.length(), wish.length() * config.player_max_speed)
    planned = direction.rotated(turn) * (run * config.touch_speed_factor * strength)
    push = planned - player.vel
    if push.length() > config.touch_max_change and rng.random() >= config.heavy_touch_chance:
        push = push.clamped(config.touch_max_change)
    return Body(pos=ball.pos, vel=player.vel + push, radius=ball.radius)
