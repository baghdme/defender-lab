"""The shot: how fast the ball leaves, and how far off target it goes.

The ball leaves toward the target at `15 + 15 × power` m/s, turned by a bell-curve
random error. The error's typical size grows with power (hitting it harder is less
precise) and with pressure (a defender close to the shooter rattles them).
"""

import math

import numpy as np

from sim.config import Config
from sim.state import Body, Shoot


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
