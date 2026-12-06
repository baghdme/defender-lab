"""Tests for the scripted attacker and how an attack starts (P4, task T4.2).

Each attack starts from a seeded, fair position and the attacker rolls one plan: a move
(straight, cut inside, go wide, stop and turn), a side, a trigger distance and the
move's details. It plays the plan through a pure function with a small memory, so the
same seed and the same situation always give the same wishes.
"""

import math

import numpy as np
import pytest

from sim.attacker import (
    FINISH_TARGET,
    MOVES,
    AttackerMemory,
    AttackPlan,
    attacker_intent,
    goal_angle,
    plan_attack,
    start_attack,
)
from sim.config import Config
from sim.state import Body, Intent, Intents, State, state_hash
from sim.step import step
from sim.vec2 import Vec2

CONFIG = Config()
R = CONFIG.player_radius
GOAL = Vec2(0, 0)


def body(x: float, y: float) -> Body:
    """A still player at (x, y)."""
    return Body(pos=Vec2(x, y), vel=Vec2(0, 0), radius=R)


def with_ball(attacker: Body, defender: Body, possession: str | None = "attacker") -> State:
    """A state with the ball just in front of the attacker, toward goal."""
    ahead = (GOAL - attacker.pos).normalized() * 0.5
    ball = Body(pos=attacker.pos + ahead, vel=Vec2(0, 0), radius=CONFIG.ball_radius)
    return State(0, ball, attacker, defender, possession=possession)


def plan(move: str, side: float = 1.0) -> AttackPlan:
    """A plan with middle-of-the-range details."""
    return AttackPlan(move=move, side=side, trigger=3.0, cut_angle=65.0, wide_x=15.0, lane=3.5)


def angle_between(a: Vec2, b: Vec2) -> float:
    """Angle between two directions, in degrees."""
    cos = max(-1.0, min(1.0, a.normalized().dot(b.normalized())))
    return math.degrees(math.acos(cos))


# --- Starts ------------------------------------------------------------------------------


def test_1000_starts_are_fair() -> None:
    """Attacker in range with the ball at the feet; defender goal-side, 8-12 m, ±3 m."""
    for seed in range(1000):
        state = start_attack(np.random.default_rng(seed), CONFIG)
        a, d = state.attacker.pos, state.defender.pos
        assert -20 <= a.x <= 20 and 28 <= a.y <= 32
        to_goal = (GOAL - a).normalized()
        along = (d - a).dot(to_goal)
        across = abs((d - a).dot(to_goal.rotated(math.pi / 2)))
        assert 8 <= along <= 12 and across <= 3
        assert state.possession == "attacker"
        assert (state.ball.pos - a).length() <= CONFIG.reach
        assert state.attacker.vel.length() == state.defender.vel.length() == 0
        assert state.tick == 0


def test_same_seed_same_start_and_plan() -> None:
    """The attacker's own generator makes every attack replayable."""

    def attack(seed: int) -> tuple[str, AttackPlan]:
        rng = np.random.default_rng(seed)
        return state_hash(start_attack(rng, CONFIG)), plan_attack(rng)

    assert attack(3) == attack(3)
    assert attack(3) != attack(4)


# --- Plans -------------------------------------------------------------------------------


def test_1000_plans_use_every_move_and_side_with_details_in_range() -> None:
    """Each move about a quarter of the time, both sides, details inside their ranges."""
    plans = [plan_attack(np.random.default_rng(seed)) for seed in range(1000)]
    for move in MOVES:
        assert sum(p.move == move for p in plans) / 1000 == pytest.approx(0.25, abs=0.05)
    assert {p.side for p in plans} == {-1.0, 1.0}
    assert all(2.5 <= p.trigger <= 4 for p in plans)
    assert all(50 <= p.cut_angle <= 80 for p in plans)
    assert all(12 <= p.wide_x <= 18 for p in plans)
    assert all(2 <= p.lane <= 5 for p in plans)


# --- Playing a plan ----------------------------------------------------------------------

FAR = body(0, 40)  # a defender too far away to trigger anything (and off the shot line)


def test_before_the_trigger_each_move_heads_for_its_target() -> None:
    """Straight and stop-and-turn head 6 m in front of goal; cut inside for its lane point
    8 m out; go wide out wide."""
    attacker = body(0, 30)
    state = with_ball(attacker, FAR)
    targets = {
        "straight": FINISH_TARGET,
        "stop and turn": FINISH_TARGET,
        "cut inside": Vec2(3.5, 8),
        "go wide": Vec2(15, 14),
    }
    for move, target in targets.items():
        intent, memory = attacker_intent(plan(move), AttackerMemory(), state, CONFIG)
        assert angle_between(intent.move, target - attacker.pos) == pytest.approx(0, abs=1e-6)
        assert memory.phase == "approach"


def test_key_action_waits_for_the_trigger_distance() -> None:
    """A defender 3.5 m away does not trigger a 3 m plan; 2.5 m away does."""
    attacker = body(0, 25)
    for distance, phase in [(3.5, "approach"), (2.5, "action")]:
        state = with_ball(attacker, body(0.5, 25 - distance))
        _, memory = attacker_intent(plan("cut inside"), AttackerMemory(), state, CONFIG)
        assert memory.phase == phase


def test_cut_inside_turns_toward_the_middle() -> None:
    """From the right side (x > 0) the cut heads more to the left than the goal line."""
    attacker = body(6, 25)
    state = with_ball(attacker, body(6.5, 22.5))
    intent, memory = attacker_intent(plan("cut inside", side=1.0), AttackerMemory(), state, CONFIG)
    to_goal = FINISH_TARGET - attacker.pos
    assert memory.phase == "action"
    assert angle_between(intent.move, to_goal) == pytest.approx(65, abs=1e-6)
    assert intent.move.normalized().x < to_goal.normalized().x  # turned toward the middle
    assert intent.move.length() == pytest.approx(0.6)  # slowed down to cut


def test_go_wide_keeps_going_round_the_outside() -> None:
    """On the trigger the wish points out to its side, away from the middle."""
    state = with_ball(body(10, 20), body(10.5, 17.5))
    intent, memory = attacker_intent(plan("go wide", side=1.0), AttackerMemory(), state, CONFIG)
    assert memory.phase == "action"
    assert intent.move.x > 0.8


def test_stop_and_turn_stops_then_turns_back() -> None:
    """On the trigger it stops for 0.3 s, then wishes back up the pitch, toward its side."""
    state = with_ball(body(0, 25), body(0.5, 22.5))
    memory = AttackerMemory()
    stop_steps = round(0.3 / CONFIG.dt)
    wishes = []
    for _ in range(stop_steps + 5):
        intent, memory = attacker_intent(plan("stop and turn"), memory, state, CONFIG)
        wishes.append(intent.move)
    assert all(w.length() == 0 for w in wishes[:stop_steps])
    turn = wishes[-1].normalized()
    assert turn.y > 0.25  # a little back up the pitch, away from goal
    assert turn.x > 0.9  # mostly toward its side (the right)
    assert wishes[-1].length() == pytest.approx(0.6)  # slowed down to turn


def test_after_the_action_it_goes_at_goal() -> None:
    """Once the move's action time is over, the phase is finish and it heads at goal."""
    attacker = body(6, 25)
    state = with_ball(attacker, body(6.5, 22.5))
    memory = AttackerMemory()
    for _ in range(round(1.5 / CONFIG.dt)):
        intent, memory = attacker_intent(plan("cut inside"), memory, state, CONFIG)
    assert memory.phase == "finish"
    assert angle_between(intent.move, FINISH_TARGET - attacker.pos) == pytest.approx(0, abs=1e-6)


# --- Shooting ----------------------------------------------------------------------------


def shoots(attacker: Body, defender: Body) -> bool:
    """Whether the attacker, with the ball at the feet, wishes to shoot right now."""
    state = with_ball(attacker, defender)
    intent, _ = attacker_intent(plan("straight"), AttackerMemory(), state, CONFIG)
    return intent.shoot is not None


def test_shooting_rule() -> None:
    """Never beyond 18 m; within 18 m if the line is clear or under pressure; always by 10 m."""
    assert not shoots(body(0, 19), FAR)  # too far, even with a clear line
    assert shoots(body(0, 15), FAR)  # clear line
    assert not shoots(body(0, 15), body(0, 11))  # blocked line, defender 4 m away
    assert shoots(body(0, 15), body(0, 13.8))  # blocked, but defender within 1.5 m
    assert shoots(body(0, 9), body(0, 5))  # inside 10 m: always


def test_aims_at_the_corner_further_from_the_defender() -> None:
    """Defender on the left of the line to goal: aim at the right-hand corner."""
    state = with_ball(body(0, 15), body(-1.2, 13.9))
    intent, _ = attacker_intent(plan("straight"), AttackerMemory(), state, CONFIG)
    assert intent.shoot is not None
    assert intent.shoot.target.x > 0
    assert intent.shoot.power == 1.0


# --- Without the ball ----------------------------------------------------------------------


def test_chases_a_slow_loose_ball_and_waits_otherwise() -> None:
    """Loose and slow: run at it. Loose and fast (a shot), or the defender's: stand still."""
    attacker, defender = body(0, 25), FAR
    slow = State(0, Body(Vec2(3, 25), Vec2(2, 0), CONFIG.ball_radius), attacker, defender)
    intent, _ = attacker_intent(plan("straight"), AttackerMemory(), slow, CONFIG)
    assert angle_between(intent.move, Vec2(1, 0)) == pytest.approx(0, abs=1e-6)

    fast = State(0, Body(Vec2(3, 25), Vec2(20, 0), CONFIG.ball_radius), attacker, defender)
    assert attacker_intent(plan("straight"), AttackerMemory(), fast, CONFIG)[0] == Intent()
    theirs = with_ball(attacker, defender, possession="defender")
    assert attacker_intent(plan("straight"), AttackerMemory(), theirs, CONFIG)[0] == Intent()


# --- A whole attack ----------------------------------------------------------------------


def test_same_seed_same_attack_step_by_step() -> None:
    """With the defender standing still, a seed replays to the same states every step."""

    def play(seed: int) -> list[str]:
        attack_rng = np.random.default_rng(seed)
        state, the_plan = start_attack(attack_rng, CONFIG), plan_attack(attack_rng)
        memory, rng, hashes = AttackerMemory(), np.random.default_rng(seed), []
        for _ in range(240):
            intent, memory = attacker_intent(the_plan, memory, state, CONFIG)
            state, _ = step(state, Intents(attacker=intent, defender=Intent()), rng, CONFIG)
            hashes.append(state_hash(state))
        return hashes

    assert play(7) == play(7)


def test_reaching_the_approach_target_without_a_trigger_goes_at_goal() -> None:
    """Found in a headless run: go wide stalled at its wide point when nobody came close."""
    attacker = body(15, 15)  # within 2 m of the go-wide target (15, 14)
    state = with_ball(attacker, FAR)
    intent, memory = attacker_intent(plan("go wide"), AttackerMemory(), state, CONFIG)
    assert memory.phase == "finish"
    assert angle_between(intent.move, FINISH_TARGET - attacker.pos) == pytest.approx(0, abs=1e-6)


def test_wide_run_stops_short_of_the_touchline() -> None:
    """Found in a headless run: from a wide start the run carried the ball over the line."""
    state = with_ball(body(26.5, 20), body(26.5, 17.5))
    intent, memory = attacker_intent(plan("go wide"), AttackerMemory(), state, CONFIG)
    assert memory.phase == "finish"
    assert intent.move.x < 0  # heading back in, toward goal


def test_settles_for_1_s_after_winning_the_ball_back() -> None:
    """Found by Mohamad: after a poke he always shot at once. Now, having just got the ball
    back, he keeps dribbling for 1 s before the shooting rule applies (unless within 10 m).
    """
    pressed = with_ball(body(0, 15), body(0, 13.8))  # 15 m out, defender within 1.5 m
    loose = State(0, pressed.ball, pressed.attacker, pressed.defender, possession=None)

    _, memory = attacker_intent(plan("straight"), AttackerMemory(), loose, CONFIG)
    settle_steps = round(1.0 / CONFIG.dt)
    for _ in range(settle_steps):
        intent, memory = attacker_intent(plan("straight"), memory, pressed, CONFIG)
        assert intent.shoot is None
        assert intent.move.length() > 0  # still dribbling
    intent, memory = attacker_intent(plan("straight"), memory, pressed, CONFIG)
    assert intent.shoot is not None


def test_inside_10_m_he_shoots_even_while_settling() -> None:
    """Close to goal there is no settling: within 10 m he always shoots."""
    close = with_ball(body(0, 9), body(0, 7.8))
    loose = State(0, close.ball, close.attacker, close.defender, possession=None)
    _, memory = attacker_intent(plan("straight"), AttackerMemory(), loose, CONFIG)
    intent, _ = attacker_intent(plan("straight"), memory, close, CONFIG)
    assert intent.shoot is not None


def test_no_settling_at_the_start_of_an_attack() -> None:
    """He starts the attack with the ball; that is not winning it back."""
    state = with_ball(body(0, 15), body(0, 13.8))
    intent, _ = attacker_intent(plan("straight"), AttackerMemory(), state, CONFIG)
    assert intent.shoot is not None


def test_goal_angle_examples() -> None:
    """How wide the goal looks from a point: the angle between the lines to the posts."""
    assert goal_angle(Vec2(0, 18), CONFIG) == pytest.approx(23.0, abs=0.2)
    assert goal_angle(Vec2(10, 12), CONFIG) == pytest.approx(20.8, abs=0.2)
    assert goal_angle(Vec2(15, 8), CONFIG) == pytest.approx(12.0, abs=0.2)


def test_no_shot_from_a_tight_angle_it_cuts_in_instead() -> None:
    """Found by Mohamad: from out wide near the goal line he shot at a goal that looked
    tiny. Under 15° he dribbles toward the middle instead, even within 10 m.
    """
    for where in [(15, 8), (9, 2)]:
        state = with_ball(body(*where), FAR)
        intent, _ = attacker_intent(plan("straight"), AttackerMemory(), state, CONFIG)
        assert intent.shoot is None, where
        assert intent.move.x < 0  # heading in toward the middle
