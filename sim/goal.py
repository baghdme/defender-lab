"""Goal detection: did the ball's path cross the goal line, going in, between the posts?

The whole ball is over the line once its centre is past `y = −ball radius`. Checking
the path, not where the ball ends up, means a goal fires exactly once, a fast ball
cannot skip it, and a ball coming in from behind the goal never counts.
"""

from sim.config import Config
from sim.vec2 import Vec2


def crossed_goal_line(path: tuple[Vec2, ...], config: Config) -> bool:
    """True if any straight piece of the ball's path crosses into the goal.

    A piece crosses into the goal when it starts in front of the line `y = −ball radius`
    and ends behind it, at a point between the posts' inner edges
    (|x| < goal width / 2 − post radius).

    Args:
        path: Corners of the ball's path in one step, in order (from `sweep_ball`).
        config: Gives the goal width and the ball and post radii.
    """
    line_y = -config.ball_radius
    inner_edge = config.goal_width / 2 - config.post_radius
    for start, end in zip(path, path[1:]):
        if start.y >= line_y > end.y:
            share = (start.y - line_y) / (start.y - end.y)
            x = start.x + (end.x - start.x) * share
            if abs(x) < inner_edge:
                return True
    return False
