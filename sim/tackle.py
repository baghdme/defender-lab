"""The tackle: the defender's chance to win the ball, and what success does to it.

Chance = best chance × distance factor × angle factor. The distance factor is 1 up to
the sure distance and falls linearly to 0 at the tackle reach (ball centre to defender
centre). The angle factor depends on where the defender is, seen from the attacker,
compared with the attacker's running direction: front, side or behind.
"""

import math

import numpy as np

from sim.config import Config
from sim.state import Body


def angle_factor(attacker: Body, defender: Body, config: Config) -> float:
    """The angle part of the chance: front, side or behind the attacker.

    The angle is between the attacker's running direction and the line from the
    attacker to the defender: within 45° is front, beyond 135° is behind, between is
    side. A standing attacker has no running direction and counts as front.
    """
    running = attacker.vel.normalized()
    if running.length() == 0:
        return config.tackle_front
    to_defender = (defender.pos - attacker.pos).normalized()
    cos_angle = max(-1.0, min(1.0, running.dot(to_defender)))
    angle = math.degrees(math.acos(cos_angle))
    if angle <= 45:
        return config.tackle_front
    if angle >= 135:
        return config.tackle_behind
    return config.tackle_side


def tackle_chance(ball: Body, attacker: Body, defender: Body, config: Config) -> float:
    """The chance, from 0 to 1, that a tackle right now wins the ball."""
    distance = (ball.pos - defender.pos).length()
    if distance >= config.tackle_reach:
        return 0.0
    span = config.tackle_reach - config.tackle_sure_distance
    distance_factor = min(1.0, (config.tackle_reach - distance) / span)
    return config.tackle_best_chance * distance_factor * angle_factor(attacker, defender, config)


def attempt_tackle(
    ball: Body, attacker: Body, defender: Body, rng: np.random.Generator, config: Config
) -> tuple[bool, Body]:
    """Try a tackle: whether it won the ball, and the ball afterwards.

    Beyond reach it is a miss and no random number is drawn. Otherwise one even random
    number from 0 to 1 is drawn; below the chance is a success, and the ball is poked
    from where it is straight toward the defender at the poke speed relative to the
    defender, so a defender running in still meets it slowly enough to collect it.

    Args:
        ball: The ball now.
        attacker: The attacker, with this update's velocity.
        defender: The defender, with this update's velocity.
        rng: The episode's seeded random generator.
        config: Gives the reach, chances and poke speed.
    """
    if (ball.pos - defender.pos).length() >= config.tackle_reach:
        return False, ball
    if rng.random() >= tackle_chance(ball, attacker, defender, config):
        return False, ball
    poke = defender.vel + (defender.pos - ball.pos).normalized() * config.poke_speed
    return True, Body(pos=ball.pos, vel=poke, radius=ball.radius)
