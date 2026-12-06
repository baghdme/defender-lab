"""The scripted attacker: how an attack starts, which move it tries, and its wishes.

No pygame, so training can use it. It only produces an `Intent`, like every other
controller; dribble assist and touches carry the ball.

Each attack has its own seeded generator. `start_attack` uses it for the opening
positions and `plan_attack` for the plan, so the same seed always gives the same attack.
`attacker_intent` then plays the plan as a pure function: the plan, a small frozen
memory of which phase the move is in, and the state go in; a wish and the next memory
come out.
"""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from sim.config import Config
from sim.state import Body, Intent, Shoot, State
from sim.vec2 import Vec2

MOVES = ("straight", "cut inside", "go wide", "stop and turn")
"""The four moves, picked with equal chance."""

GOAL_CENTRE = Vec2(0.0, 0.0)
FINISH_TARGET = Vec2(0.0, 6.0)
"""Where "at goal" heads: 6 m in front of the middle of the goal. Aiming at the goal line
itself let the ball, a metre or so ahead at a sprint, roll over the line before a shot.
The shooting rule always fires by 10 m, before this point is reached."""
CUT_SPEED = 0.6
"""Share of top speed during a cut or a turn back: a sharp change of direction at a full
sprint makes heavy touches that lose the ball, so it slows down to turn, as players do."""
CUT_LANE_Y = 8.0
"""How far out the cut-inside lane point is, in metres."""
CORNER_X = 2.8
"""Shots aim at this far from the middle of the goal, on the side away from the defender."""
SHOOT_RANGE = 18.0
"""Within this distance of the middle of the goal the attacker may shoot, in metres."""
ALWAYS_SHOOT = 10.0
"""Within this distance it always shoots."""
PRESSURE_DISTANCE = 1.5
"""A defender this close (centre to centre) makes it shoot even through a blocked line."""
CLEAR_LINE = 1.0
"""The line to the target is clear when the defender's centre is further than this from it."""
CHASE_SPEED_LIMIT = 10.0
"""It runs after a loose ball slower than this; faster (its own shot) it lets go."""
CUT_TIME = 1.0
WIDE_TIME = 1.0
STOP_TIME = 0.3
TURN_TIME = 0.7
"""How long each part of a move's action lasts, in seconds."""
WIDE_RUN = Vec2(1.0, 0.0)
"""Direction of the run round the outside, for the right side (mirrored for the left):
across the pitch, never toward the goal line."""
TURN_BACK = math.radians(70)
"""Stop and turn goes back up the pitch turned this far toward its side: mostly sideways,
so a turn near the far edge does not carry the ball over it."""
WIDE_LIMIT = 26.0
"""The run round the outside ends once the attacker is this far from the middle, in
metres, so it never carries the ball over the touchline."""
WIDE_TARGET_Y = 14.0
"""How far up the pitch the go-wide target point is, in metres."""
ARRIVED = 2.0
"""Within this distance of its approach target with no trigger, it goes at goal."""
MIN_SHOT_ANGLE = 15.0
"""It only shoots when the goal looks at least this wide from the ball (the angle
between the lines to the two posts), in degrees; from a tighter angle, even within
`ALWAYS_SHOOT`, it dribbles toward the middle first."""
SETTLE_TIME = 1.0
"""After winning the ball back, it dribbles this long before the shooting rule applies
(except within `ALWAYS_SHOOT`), instead of shooting in a panic, in seconds."""


@dataclass(frozen=True, slots=True)
class AttackPlan:
    """What the attacker will try this attack.

    Attributes:
        move: One of `MOVES`.
        side: +1 for the right (positive x), -1 for the left.
        trigger: The defender's distance that sets off the move's action, in metres.
        cut_angle: For cut inside: how sharply it cuts away from the line to goal, in
            degrees.
        wide_x: For go wide: how far out to the side it heads, in metres.
        lane: For cut inside: how far to its side of the middle it first aims, in metres.
    """

    move: str
    side: float
    trigger: float
    cut_angle: float
    wide_x: float
    lane: float


@dataclass(frozen=True, slots=True)
class AttackerMemory:
    """Where the attacker is in its move.

    Attributes:
        phase: "approach" (before the trigger), "action" (doing the move) or "finish"
            (going at goal).
        ticks: Updates spent in the current phase.
        had_ball: Whether it had the ball on the last update. It starts the attack with
            the ball, so this starts True.
        settle: Updates left before it may shoot after winning the ball back.
    """

    phase: str = "approach"
    ticks: int = 0
    had_ball: bool = True
    settle: int = 0


def start_attack(rng: np.random.Generator, config: Config) -> State:
    """The opening positions of an attack: a fair 1v1.

    The attacker stands with the ball at their feet, 28 to 32 m out and anywhere from
    x = -20 to +20 m. The defender stands goal-side: 8 to 12 m from the attacker along
    the line to the middle of the goal, then up to 3 m to the side. Four numbers are
    drawn, in this order: attacker x, attacker y, distance, sideways shift.
    """
    attacker_pos = Vec2(rng.uniform(-20, 20), rng.uniform(28, 32))
    to_goal = (GOAL_CENTRE - attacker_pos).normalized()
    distance = rng.uniform(8, 12)
    shift = rng.uniform(-3, 3)
    defender_pos = attacker_pos + to_goal * distance + to_goal.rotated(math.pi / 2) * shift
    still = Vec2(0.0, 0.0)
    return State(
        tick=0,
        ball=Body(pos=attacker_pos + to_goal * 0.6, vel=still, radius=config.ball_radius),
        attacker=Body(pos=attacker_pos, vel=still, radius=config.player_radius),
        defender=Body(pos=defender_pos, vel=still, radius=config.player_radius),
        possession="attacker",
    )


def plan_attack(rng: np.random.Generator) -> AttackPlan:
    """Roll this attack's plan. Six numbers are drawn, in the order of the fields."""
    return AttackPlan(
        move=MOVES[int(rng.integers(len(MOVES)))],
        side=1.0 if rng.random() < 0.5 else -1.0,
        trigger=rng.uniform(2.5, 4.0),
        cut_angle=rng.uniform(50, 80),
        wide_x=rng.uniform(12, 18),
        lane=rng.uniform(2, 5),
    )


def _distance_to_segment(point: Vec2, start: Vec2, end: Vec2) -> float:
    """Shortest distance from `point` to the straight piece from `start` to `end`."""
    along = end - start
    share = max(0.0, min(1.0, (point - start).dot(along) / along.dot(along)))
    return (point - (start + along * share)).length()


def goal_angle(point: Vec2, config: Config) -> float:
    """How wide the goal looks from `point`: the angle between the lines to the posts, in
    degrees."""
    half = config.goal_width / 2
    left = (Vec2(-half, 0.0) - point).normalized()
    right = (Vec2(half, 0.0) - point).normalized()
    return math.degrees(math.acos(max(-1.0, min(1.0, left.dot(right)))))


def _shot(state: State, config: Config, settled: bool = True) -> Shoot | None:
    """The shot to take now, if the shooting rule says so.

    Within `SHOOT_RANGE` it shoots when the line from the ball to the target corner is
    clear of the defender, or the defender is within `PRESSURE_DISTANCE`; within
    `ALWAYS_SHOOT` it always shoots. It aims at the corner further from the defender's
    path, at full power. While not `settled`, it only shoots within `ALWAYS_SHOOT`. It
    never shoots when the goal looks narrower than `MIN_SHOT_ANGLE` from the ball.
    """
    distance = (GOAL_CENTRE - state.attacker.pos).length()
    if distance > SHOOT_RANGE or goal_angle(state.ball.pos, config) < MIN_SHOT_ANGLE:
        return None
    corners = (Vec2(CORNER_X, 0.0), Vec2(-CORNER_X, 0.0))
    gaps = [_distance_to_segment(state.defender.pos, state.ball.pos, c) for c in corners]
    target, gap = max(zip(corners, gaps), key=lambda pair: pair[1])
    pressed = (state.defender.pos - state.attacker.pos).length() <= PRESSURE_DISTANCE
    if distance <= ALWAYS_SHOOT or (settled and (gap > CLEAR_LINE or pressed)):
        return Shoot(target=target, power=1.0)
    return None


def _approach_target(plan: AttackPlan) -> Vec2:
    """Where the move heads before its trigger."""
    if plan.move == "cut inside":
        return Vec2(plan.side * plan.lane, CUT_LANE_Y)
    if plan.move == "go wide":
        return Vec2(plan.side * plan.wide_x, WIDE_TARGET_Y)
    return FINISH_TARGET


def _action_wish(plan: AttackPlan, ticks: int, attacker: Body, config: Config) -> Vec2 | None:
    """The wish during the move's action, or None once the action is over."""
    seconds = ticks * config.dt
    to_goal = (FINISH_TARGET - attacker.pos).normalized()
    if plan.move == "cut inside":
        if seconds >= CUT_TIME:
            return None
        return to_goal.rotated(-plan.side * math.radians(plan.cut_angle)) * CUT_SPEED
    if plan.move == "go wide":
        if seconds >= WIDE_TIME or abs(attacker.pos.x) >= WIDE_LIMIT:
            return None
        return Vec2(WIDE_RUN.x * plan.side, WIDE_RUN.y).normalized()
    if plan.move == "stop and turn":
        if seconds < STOP_TIME:
            return Vec2(0.0, 0.0)
        if seconds < STOP_TIME + TURN_TIME:
            return (to_goal * -1.0).rotated(-plan.side * TURN_BACK) * CUT_SPEED
        return None
    return None


def attacker_intent(
    plan: AttackPlan, memory: AttackerMemory, state: State, config: Config
) -> tuple[Intent, AttackerMemory]:
    """The attacker's wish for this update, and its memory for the next one.

    With the ball it plays the plan: it heads for the move's target until the defender
    comes within the trigger distance, then does the move's action for its set time,
    then goes at goal; reaching its target untriggered, it goes at goal from there.
    Throughout, it shoots when the shooting rule says so, but for 1 s after winning the
    ball back only within 10 m. Without the ball it runs at a slow loose ball and
    otherwise stands still.
    """
    if state.possession != "attacker":
        lost = dataclasses.replace(memory, had_ball=False)
        loose_and_slow = state.possession is None and state.ball.vel.length() < CHASE_SPEED_LIMIT
        if loose_and_slow:
            return Intent(move=(state.ball.pos - state.attacker.pos).normalized()), lost
        return Intent(), lost

    settle = memory.settle if memory.had_ball else round(SETTLE_TIME / config.dt)

    near = (state.defender.pos - state.attacker.pos).length() <= plan.trigger
    if memory.phase == "approach" and near and plan.move != "straight":
        memory = dataclasses.replace(memory, phase="action", ticks=0)
    arrived = (_approach_target(plan) - state.attacker.pos).length() <= ARRIVED
    if memory.phase == "approach" and arrived:
        memory = dataclasses.replace(memory, phase="finish", ticks=0)

    wish: Vec2 | None = None
    if memory.phase == "action":
        wish = _action_wish(plan, memory.ticks, state.attacker, config)
        if wish is None:
            memory = dataclasses.replace(memory, phase="finish", ticks=0)
    if wish is None:
        target = _approach_target(plan) if memory.phase == "approach" else FINISH_TARGET
        wish = (target - state.attacker.pos).normalized()

    next_memory = AttackerMemory(
        phase=memory.phase, ticks=memory.ticks + 1, had_ball=True, settle=max(0, settle - 1)
    )
    return Intent(move=wish, shoot=_shot(state, config, settled=settle == 0)), next_memory
