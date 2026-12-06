"""The tackle: one roll decides whether the defender wins the ball, pokes it loose, or misses.

Win chance = best chance × distance factor × angle factor. The distance factor is 1 up
to the sure distance and falls linearly to 0 at the tackle reach (ball centre to
defender centre). The angle factor depends on where the defender is, seen from the
attacker, compared with the attacker's running direction: front, side or behind.

Loose chance = loose share × (1 − win chance) × distance factor: of the tackles that do
not win the ball, the closer ones often still get a foot to it.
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


def distance_factor(ball: Body, defender: Body, config: Config) -> float:
    """1 up to the sure distance, falling linearly to 0 at the tackle reach."""
    distance = (ball.pos - defender.pos).length()
    if distance >= config.tackle_reach:
        return 0.0
    span = config.tackle_reach - config.tackle_sure_distance
    return min(1.0, (config.tackle_reach - distance) / span)


def tackle_chance(ball: Body, attacker: Body, defender: Body, config: Config) -> float:
    """The chance, from 0 to 1, that a tackle right now wins the ball."""
    near = distance_factor(ball, defender, config)
    return config.tackle_best_chance * near * angle_factor(attacker, defender, config)


def loose_chance(ball: Body, attacker: Body, defender: Body, config: Config) -> float:
    """The chance, from 0 to 1, that a tackle right now pokes the ball loose."""
    win = tackle_chance(ball, attacker, defender, config)
    return config.loose_share * (1 - win) * distance_factor(ball, defender, config)


def attempt_tackle(
    ball: Body, attacker: Body, defender: Body, rng: np.random.Generator, config: Config
) -> tuple[str, Body]:
    """Try a tackle: its outcome ("won", "loose" or "missed") and the ball afterwards.

    Beyond reach it is a miss and no random number is drawn. Otherwise one even random
    number from 0 to 1 is drawn:

    - below the win chance: won. The ball is poked from where it is straight toward the
      defender at the poke speed relative to the defender, so a defender running in
      still meets it slowly enough to collect it;
    - below win + loose chance: loose. Two more even numbers pick the side and the
      turn: the ball goes sideways to the line from attacker to defender, turned by up
      to the loose spread, at the loose speed;
    - otherwise: missed, and the ball is untouched.

    Args:
        ball: The ball now.
        attacker: The attacker, with this update's velocity.
        defender: The defender, with this update's velocity.
        rng: The episode's seeded random generator.
        config: Gives the reach, chances and poke speed.
    """
    if (ball.pos - defender.pos).length() >= config.tackle_reach:
        return "missed", ball
    roll = rng.random()
    win = tackle_chance(ball, attacker, defender, config)
    if roll < win:
        poke = defender.vel + (defender.pos - ball.pos).normalized() * config.poke_speed
        return "won", Body(pos=ball.pos, vel=poke, radius=ball.radius)
    if roll < win + loose_chance(ball, attacker, defender, config):
        side = 1.0 if rng.random() < 0.5 else -1.0
        turn = math.radians((rng.random() * 2 - 1) * config.loose_spread)
        across = (defender.pos - attacker.pos).normalized().rotated(side * math.pi / 2)
        squirt = across.rotated(turn) * config.loose_speed
        return "loose", Body(pos=ball.pos, vel=squirt, radius=ball.radius)
    return "missed", ball
