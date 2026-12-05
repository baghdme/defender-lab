"""`step()`: the only function that moves the world forward."""

import dataclasses

import numpy as np

from sim.collide import find_contacts, resolve_contacts
from sim.config import Config
from sim.state import Body, Intent, Intents, State
from sim.vec2 import Vec2

Events = tuple[object, ...]
"""What happened during one update. Still always empty; the first event type (a goal)
arrives later in P2."""


def _steer_player(vel: Vec2, intent: Intent, config: Config) -> Vec2:
    """A player's velocity after one update of moving toward what they wish.

    The target is the wish times max speed. The intent is capped at length 1, so no
    controller can ask for more than max speed (for example by holding two directions
    at once). The velocity moves toward the target by at most `rate × dt`, and never
    past it.

    The rate is braking when the target's part along the current velocity is smaller
    than the current speed (slowing down, stopping or turning back), and acceleration
    otherwise. In maths: `target · vel < vel · vel`. Standing still always accelerates.
    """
    target = intent.move.clamped(1.0) * config.player_max_speed
    braking = target.dot(vel) < vel.dot(vel)
    rate = config.player_braking if braking else config.player_acceleration
    change = (target - vel).clamped(rate * config.dt)
    return vel + change


def _slow_ball(vel: Vec2, config: Config) -> Vec2:
    """The ball's velocity after one update of grass friction and air drag.

    The speed drops by `(friction + drag × speed²) × dt` and the direction stays the
    same. If that drop is more than the speed left, the ball stops at exactly zero, so
    it can never roll backwards.
    """
    speed = vel.length()
    drop = (config.ball_friction + config.ball_drag * speed * speed) * config.dt
    if drop >= speed:
        return Vec2(0.0, 0.0)
    return vel.normalized() * (speed - drop)


def _drive_player(body: Body, intent: Intent, config: Config) -> Body:
    """Steer a player toward their intent, then move them by the new velocity × dt."""
    vel = _steer_player(body.vel, intent, config)
    return dataclasses.replace(body, vel=vel).moved(config.dt)


def _roll_ball(ball: Body, config: Config) -> Body:
    """Slow the ball down, then move it by the new velocity × dt."""
    return dataclasses.replace(ball, vel=_slow_ball(ball.vel, config)).moved(config.dt)


def step(
    state: State, intents: Intents, rng: np.random.Generator, config: Config
) -> tuple[State, Events]:
    """Advance the world by one update of `config.dt` seconds.

    Reads nothing but its inputs, so the same inputs always give the same result. The
    given state is never changed; a new one is returned.

    Order within one update (docs/SPEC.md, P2): players' velocities move toward their
    wishes, the ball slows down, every body moves by its new velocity × dt, then all
    contacts are gathered and resolved (pushed apart and bounced), which also keeps
    players inside the area.

    Args:
        state: The world now.
        intents: What each player wants this update.
        rng: The episode's seeded random generator. Not used yet.
        config: The fixed rules, including `dt`.

    Returns:
        The world one update later, and the events that happened during it.
    """
    moved = dataclasses.replace(
        state,
        tick=state.tick + 1,
        ball=_roll_ball(state.ball, config),
        attacker=_drive_player(state.attacker, intents.attacker, config),
        defender=_drive_player(state.defender, intents.defender, config),
    )
    new_state = resolve_contacts(moved, find_contacts(moved, config), config)
    return new_state, ()
