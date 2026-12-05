"""`step()`: the only function that moves the world forward."""

import dataclasses

import numpy as np

from sim.collide import find_contacts, post_positions, resolve_contacts
from sim.config import Config
from sim.events import Events, Goal
from sim.goal import crossed_goal_line
from sim.state import Body, Intent, Intents, State
from sim.sweep import obstacles, sweep_ball
from sim.vec2 import Vec2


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


def _steered(body: Body, intent: Intent, config: Config) -> Body:
    """A player with this step's velocity, not yet moved."""
    return dataclasses.replace(body, vel=_steer_player(body.vel, intent, config))


def step(
    state: State, intents: Intents, rng: np.random.Generator, config: Config
) -> tuple[State, Events]:
    """Advance the world by one update of `config.dt` seconds.

    Reads nothing but its inputs, so the same inputs always give the same result. The
    given state is never changed; a new one is returned.

    Order within one update (docs/SPEC.md, P2):

    1. Players' velocities move toward their wishes.
    2. The ball slows down.
    3. Players move by their new velocity × dt.
    4. The ball travels its whole path, bouncing off the first post or player it
       touches (`sweep_ball`), so a fast ball cannot pass through anything.
    5. All remaining contacts are gathered, then resolved (pushed apart and bounced),
       which also keeps players inside the area.
    6. If the ball's path crossed into the goal, a `Goal` event is returned.

    Args:
        state: The world now.
        intents: What each player wants this update.
        rng: The episode's seeded random generator. Not used yet.
        config: The fixed rules, including `dt`.

    Returns:
        The world one update later, and the events that happened during it.
    """
    attacker = _steered(state.attacker, intents.attacker, config)
    defender = _steered(state.defender, intents.defender, config)
    ball = dataclasses.replace(state.ball, vel=_slow_ball(state.ball.vel, config))

    things = obstacles(attacker, defender, post_positions(config), config)
    swept = sweep_ball(ball, things, config.dt)

    moved = dataclasses.replace(
        state,
        tick=state.tick + 1,
        ball=swept.ball,
        attacker=attacker.moved(config.dt),
        defender=defender.moved(config.dt),
    )
    new_state = resolve_contacts(moved, find_contacts(moved, config), config)
    events: Events = (Goal(tick=new_state.tick),) if crossed_goal_line(swept.path, config) else ()
    return new_state, events
