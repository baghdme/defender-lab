"""`step()`: the only function that moves the world forward."""

import dataclasses

import numpy as np

from sim.collide import find_contacts, post_positions, resolve_contacts
from sim.config import Config
from sim.dribble import moving_away, touch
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


def _steered(body: Body, intent: Intent, config: Config, ball: Body | None = None) -> Body:
    """A player with this step's velocity, not yet moved.

    Pass `ball` for the player in possession: dribble assist makes them run toward the
    ball, as fast as their wish says, while their wish's direction is kept for touches.
    """
    if ball is not None:
        to_ball = (ball.pos - body.pos).normalized()
        intent = dataclasses.replace(intent, move=to_ball * intent.move.clamped(1.0).length())
    return dataclasses.replace(body, vel=_steer_player(body.vel, intent, config))


def _ball_in_area(ball: Body, config: Config) -> bool:
    """True while the ball's centre is inside the playing area."""
    x, y = ball.pos.x, ball.pos.y
    return abs(x) <= config.pitch_width / 2 and 0 <= y <= config.pitch_depth


def _can_control(ball: Body, player: Body, config: Config) -> bool:
    """True if a loose ball is within reach, slow enough and not moving away."""
    within_reach = (ball.pos - player.pos).length() <= config.reach
    slow_enough = (ball.vel - player.vel).length() < config.control_speed_limit
    return within_reach and slow_enough and not moving_away(ball, player)


def _update_possession(state: State, rng: np.random.Generator, config: Config) -> State:
    """Whose ball it is after this update.

    The owner loses it if it is beyond keep range or has left the area. A loose ball goes
    to a player who can control it; if both can, the closer one gets it, and an exact
    tie is settled by one even random number. A defender who gains the ball stops it at
    their feet.
    """
    if state.possession is not None:
        owner = getattr(state, state.possession)
        too_far = (state.ball.pos - owner.pos).length() > config.keep_range
        if too_far or not _ball_in_area(state.ball, config):
            return dataclasses.replace(state, possession=None)
        return state

    candidates = [
        (name, (state.ball.pos - getattr(state, name).pos).length())
        for name in ("attacker", "defender")
        if _can_control(state.ball, getattr(state, name), config)
    ]
    if not candidates:
        return state
    if len(candidates) == 2 and candidates[0][1] == candidates[1][1]:
        winner = "attacker" if rng.random() < 0.5 else "defender"
    else:
        winner = min(candidates, key=lambda c: c[1])[0]
    if winner == "defender":
        stopped = dataclasses.replace(state.ball, vel=state.defender.vel)
        return dataclasses.replace(state, ball=stopped, possession=winner)
    return dataclasses.replace(state, possession=winner)


def step(
    state: State, intents: Intents, rng: np.random.Generator, config: Config
) -> tuple[State, Events]:
    """Advance the world by one update of `config.dt` seconds.

    Reads nothing but its inputs, so the same inputs always give the same result. The
    given state is never changed; a new one is returned.

    Order within one update (docs/SPEC.md, P2 and P3):

    1. Players' velocities move toward their wishes. The player in possession runs to
       the ball instead (dribble assist).
    2. The player in possession gives the ball a dribble touch if it is back within
       reach (`touch`). This is where the random generator is read.
    3. The ball slows down.
    4. Players move by their new velocity × dt.
    5. The ball travels its whole path, bouncing off the first post or player it
       touches (`sweep_ball`), so a fast ball cannot pass through anything. The player
       in possession is not an obstacle: their touches replace the bounce.
    6. All remaining contacts are gathered, then resolved (pushed apart and bounced),
       which also keeps players inside the area.
    7. Possession: the owner loses the ball beyond keep range or out of the area; a
       loose ball goes to a player who can control it, the closer one first.
    8. If the ball's path crossed into the goal, a `Goal` event is returned.

    Args:
        state: The world now.
        intents: What each player wants this update.
        rng: The episode's seeded random generator, read in the fixed order above.
        config: The fixed rules, including `dt`.

    Returns:
        The world one update later, and the events that happened during it.
    """
    owns = state.possession
    attacker = _steered(
        state.attacker, intents.attacker, config, state.ball if owns == "attacker" else None
    )
    defender = _steered(
        state.defender, intents.defender, config, state.ball if owns == "defender" else None
    )
    ball = state.ball
    if state.possession is not None:
        owner = attacker if state.possession == "attacker" else defender
        wish = getattr(intents, state.possession).move
        ball = touch(ball, owner, wish, rng, config) or ball
    ball = dataclasses.replace(ball, vel=_slow_ball(ball.vel, config))

    posts = post_positions(config)
    things = obstacles(attacker, defender, posts, config, ignore=state.possession)
    swept = sweep_ball(ball, things, config.dt)

    moved = dataclasses.replace(
        state,
        tick=state.tick + 1,
        ball=swept.ball,
        attacker=attacker.moved(config.dt),
        defender=defender.moved(config.dt),
    )
    new_state = resolve_contacts(moved, find_contacts(moved, config), config)
    new_state = _update_possession(new_state, rng, config)
    events: Events = (Goal(tick=new_state.tick),) if crossed_goal_line(swept.path, config) else ()
    return new_state, events
