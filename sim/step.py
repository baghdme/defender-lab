"""`step()`: the only function that moves the world forward."""

import dataclasses

import numpy as np

from sim.collide import find_contacts, post_positions, resolve_contacts
from sim.config import Config
from sim.dribble import moving_away, touch
from sim.events import BallWon, Event, Events, Goal, Out, Shot, Tackle, Timeout
from sim.goal import crossed_goal_line, crossed_line
from sim.shoot import contested, shoot_ball
from sim.state import Body, Intent, Intents, State
from sim.sweep import obstacles, sweep_ball
from sim.tackle import attempt_tackle, loose_chance, tackle_chance
from sim.vec2 import Vec2


def _steer_player(vel: Vec2, intent: Intent, config: Config, max_speed: float) -> Vec2:
    """A player's velocity after one update of moving toward what they wish.

    The target is the wish times max speed. The intent is capped at length 1, so no
    controller can ask for more than max speed (for example by holding two directions
    at once). The velocity moves toward the target by at most `rate × dt`, and never
    past it.

    The rate is braking when the target's part along the current velocity is smaller
    than the current speed (slowing down, stopping or turning back), and acceleration
    otherwise. In maths: `target · vel < vel · vel`. Standing still always accelerates.

    `max_speed` is normally the config's max speed; a recovering defender gets less.
    """
    target = intent.move.clamped(1.0) * max_speed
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


def _steered(
    body: Body,
    intent: Intent,
    config: Config,
    ball: Body | None = None,
    speed_factor: float = 1.0,
) -> Body:
    """A player with this step's velocity, not yet moved.

    Pass `ball` for the player in possession: dribble assist makes them run toward the
    ball, at full speed while it is beyond reach and as fast as their wish says once it
    is within reach. Their wish's direction and length are kept for touches.
    `speed_factor` scales max speed (below 1 while recovering from a missed tackle).
    """
    if ball is not None:
        offset = ball.pos - body.pos
        chasing = offset.length() > config.reach
        length = 1.0 if chasing else intent.move.clamped(1.0).length()
        intent = dataclasses.replace(intent, move=offset.normalized() * length)
    max_speed = config.player_max_speed * speed_factor
    return dataclasses.replace(body, vel=_steer_player(body.vel, intent, config, max_speed))


def _ball_in_area(ball: Body, config: Config) -> bool:
    """True while the ball's centre is inside the playing area."""
    x, y = ball.pos.x, ball.pos.y
    return abs(x) <= config.pitch_width / 2 and 0 <= y <= config.pitch_depth


def _can_control(ball: Body, player: Body, config: Config, scramble: int = 0) -> bool:
    """True if a loose ball is within reach, slow enough and not moving away.

    Never while `scramble` is above 0: a ball just poked loose cannot be trapped yet.
    """
    if scramble > 0:
        return False
    within_reach = (ball.pos - player.pos).length() <= config.reach
    slow_enough = (ball.vel - player.vel).length() < config.control_speed_limit
    return within_reach and slow_enough and not moving_away(ball, player)


def _update_possession(state: State, rng: np.random.Generator, config: Config) -> State:
    """Whose ball it is after this update.

    The owner loses it if it is beyond keep range or has left the area. A loose ball goes
    to a player who can control it; if both can, the closer one gets it, and an exact
    tie is settled by one even random number. Whoever gains the ball stops it at their
    feet: it takes their velocity.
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
        if _can_control(state.ball, getattr(state, name), config, state.scramble)
    ]
    if not candidates:
        return state
    if len(candidates) == 2 and candidates[0][1] == candidates[1][1]:
        winner = "attacker" if rng.random() < 0.5 else "defender"
    else:
        winner = min(candidates, key=lambda c: c[1])[0]
    stopped = dataclasses.replace(state.ball, vel=getattr(state, winner).vel)
    return dataclasses.replace(state, ball=stopped, possession=winner)


def step(
    state: State, intents: Intents, rng: np.random.Generator, config: Config
) -> tuple[State, Events]:
    """Advance the world by one update of `config.dt` seconds.

    Reads nothing but its inputs, so the same inputs always give the same result. The
    given state is never changed; a new one is returned.

    Order within one update (docs/SPEC.md, P2 and P3):

    1. Players' velocities move toward their wishes. The player in possession runs to
       the ball instead (dribble assist): flat out while it is beyond reach, at the wished
       speed once it is within reach. A recovering defender is limited to 30% speed.
    2. Tackle: if the defender wishes to, is not recovering and the attacker has the
       ball, one roll decides it (`attempt_tackle`): won (the ball is poked to the
       defender), poked loose (it squirts sideways and nobody can trap it for 0.3 s),
       or missed (the recovery starts). A `Tackle` event is returned.
    3. Shot: if the attacker wishes to shoot and has the ball within reach, it leaves
       toward the target with a random error (`shoot_ball`), becomes loose, and a
       `Shot` event is returned. Otherwise the player in possession gives the ball a
       dribble touch if it is back within reach (`touch`).
    4. The ball slows down.
    5. Players move by their new velocity × dt.
    6. The ball travels its whole path, bouncing off the first post or player it
       touches (`sweep_ball`), so a fast ball cannot pass through anything. The player
       in possession, and any player who can control the loose ball, is not an
       obstacle: touches and collecting replace the bounce.
    7. All remaining contacts are gathered, then resolved (pushed apart and bounced),
       which also keeps players inside the area.
    8. Possession: the owner loses the ball beyond keep range or out of the area; a
       loose ball goes to a player who can control it, the closer one first.
    9. If the ball's path crossed into the goal, a `Goal` event is returned.
    10. The defender's recovery counts down.
    11. Rules events (P4): `Out` when the ball's path crosses a line of the area,
        `BallWon` when the defender gains possession, `Timeout` on the update that
        reaches the time limit. `last_touch` follows touches, shots, tackles that reach
        the ball, gaining control, and bounces off players.

    The random generator is read only in steps 2, 3 and 8, in that order.

    Args:
        state: The world now.
        intents: What each player wants this update.
        rng: The episode's seeded random generator, read in the fixed order above.
        config: The fixed rules, including `dt`.

    Returns:
        The world one update later, and the events that happened during it.
    """
    tick = state.tick + 1
    recovering = state.recovery > 0
    owns = state.possession
    attacker = _steered(
        state.attacker, intents.attacker, config, state.ball if owns == "attacker" else None
    )
    defender = _steered(
        state.defender,
        intents.defender,
        config,
        state.ball if owns == "defender" else None,
        config.recovery_speed_factor if recovering else 1.0,
    )
    ball = state.ball
    events: list[Event] = []
    recovery = max(0, state.recovery - 1)
    scramble = state.scramble
    last_touch = state.last_touch
    in_flight = state.shot_in_flight

    if intents.defender.tackle and not recovering and owns == "attacker":
        chances = (
            tackle_chance(ball, attacker, defender, config),
            loose_chance(ball, attacker, defender, config),
        )
        outcome, ball = attempt_tackle(ball, attacker, defender, rng, config)
        events.append(Tackle(tick, outcome, *chances))
        if outcome != "missed":
            last_touch, in_flight = "defender", False
        if outcome == "missed":
            recovery = round(config.recovery_time / config.dt)
        else:
            owns = None
        if outcome == "loose":
            scramble = round(config.scramble_time / config.dt)

    shoot = intents.attacker.shoot
    at_feet = (ball.pos - attacker.pos).length() <= config.reach
    if shoot is not None and owns == "attacker" and at_feet:
        was_contested = contested(ball, attacker, defender, config)
        ball = shoot_ball(ball, attacker, defender, shoot, rng, config)
        owns = None
        last_touch, in_flight = "attacker", True
        events.append(Shot(tick=tick, contested=was_contested))

    if owns is not None:
        owner = attacker if owns == "attacker" else defender
        touched = touch(ball, owner, getattr(intents, owns).move, rng, config)
        if touched is not None:
            ball, last_touch, in_flight = touched, owns, False
    ball = dataclasses.replace(ball, vel=_slow_ball(ball.vel, config))

    players = (("attacker", attacker), ("defender", defender))
    if owns is not None:
        passes_through: tuple[str, ...] = (owns,)
    else:
        passes_through = tuple(
            name for name, p in players if _can_control(ball, p, config, scramble)
        )
    things = obstacles(attacker, defender, post_positions(config), config, passes_through)
    swept = sweep_ball(ball, things, config.dt)
    for hit in swept.hits:
        if hit in ("attacker", "defender"):
            last_touch, in_flight = hit, False

    moved = dataclasses.replace(
        state,
        tick=tick,
        ball=swept.ball,
        attacker=attacker.moved(config.dt),
        defender=defender.moved(config.dt),
        possession=owns,
        recovery=recovery,
        scramble=max(0, scramble - 1),
    )
    contacts = find_contacts(moved, config, ball_ignores=passes_through)
    for contact in contacts:
        if contact.a == "ball" and contact.b in ("attacker", "defender"):
            last_touch, in_flight = contact.b, False
    new_state = resolve_contacts(moved, contacts, config)
    new_state = _update_possession(new_state, rng, config)
    gained = new_state.possession is not None and new_state.possession != owns
    if gained:
        last_touch, in_flight = new_state.possession, False
    new_state = dataclasses.replace(new_state, last_touch=last_touch, shot_in_flight=in_flight)

    if crossed_goal_line(swept.path, config):
        events.append(Goal(tick=tick, last_touch=last_touch))
    line = crossed_line(swept.path, config)
    if line is not None:
        events.append(Out(tick=tick, line=line, last_touch=last_touch, from_shot=in_flight))
    if gained and new_state.possession == "defender":
        events.append(BallWon(tick=tick))
    if tick == round(config.attack_time_limit / config.dt):
        events.append(Timeout(tick=tick))
    return new_state, tuple(events)
