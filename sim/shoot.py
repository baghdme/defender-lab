"""The shot: how fast the ball leaves, and how far off target it goes.

The ball leaves toward the target at `15 + 15 × power` m/s, turned by a bell-curve
random error. The error's typical size grows with power (hitting it harder is less
precise) and with pressure (a defender close to the shooter rattles them).
"""

import math

import numpy as np

from sim.config import Config
from sim.state import Body, Shoot
from sim.vec2 import Vec2


def shot_error(attacker: Body, defender: Body, power: float, config: Config) -> float:
    """Typical (standard deviation) direction error of a shot, in degrees.

    `base + power error × power + pressure`, where pressure is the full pressure error
    with the defender's centre on the attacker's, fading linearly to 0 at the pressure
    range.
    """
    distance = (defender.pos - attacker.pos).length()
    closeness = max(0.0, 1 - distance / config.pressure_range)
    return (
        config.shot_error_base
        + config.shot_error_power * power
        + config.shot_error_pressure * closeness
    )


def _distance_to_segment(point: Vec2, start: Vec2, end: Vec2) -> tuple[float, float]:
    """Distance from `point` to the piece from `start` to `end`, and how far along it the
    nearest point is (0 at `start`, 1 at `end`)."""
    along = end - start
    share = (point - start).dot(along) / along.dot(along)
    nearest = start + along * max(0.0, min(1.0, share))
    return (point - nearest).length(), share


def contested(ball: Body, attacker: Body, defender: Body, config: Config) -> bool:
    """Whether the defender contests a shot taken now.

    Contested means pressing the shooter (centres within `pressure_range`) or in the way:
    within `pressure_range` of the line from the ball to the middle of the goal, and
    between them. A defender beaten and left behind does neither.
    """
    if (defender.pos - attacker.pos).length() <= config.pressure_range:
        return True
    gap, share = _distance_to_segment(defender.pos, ball.pos, Vec2(0.0, 0.0))
    return gap <= config.pressure_range and 0.0 < share < 1.0


def shoot_ball(
    ball: Body,
    attacker: Body,
    defender: Body,
    shoot: Shoot,
    rng: np.random.Generator,
    config: Config,
) -> Body:
    """The ball just after a shot.

    One bell-curve number is drawn and scaled by `shot_error` to turn the aim.

    Args:
        ball: The ball at the attacker's feet.
        attacker: The shooter.
        defender: The defender, whose distance sets the pressure.
        shoot: Where to aim and how hard. Power is capped to 0 to 1.
        rng: The episode's seeded random generator.
        config: Gives the speeds and errors.
    """
    power = min(1.0, max(0.0, shoot.power))
    speed = config.shot_speed_min + (config.shot_speed_max - config.shot_speed_min) * power
    aim = (shoot.target - ball.pos).normalized()
    turn = math.radians(rng.normal() * shot_error(attacker, defender, power, config))
    return Body(pos=ball.pos, vel=aim.rotated(turn) * speed, radius=ball.radius)
