"""Real-time window: the fixed timestep, drawing and the physics so far, working together.

Four scenes play in turn:

1. The ball rolled along the defender's line; the defender may control it.
2. A shot into the goal ("GOAL" appears).
3. A hard shot at the left post: it bounces off instead of passing through.
4. The attacker dribbles at goal from the left, chasing the ball if a heavy touch leaves
   it loose, and shoots at the far corner from about 16 m. Every other time the
   defender starts in the way, runs at the ball and tackles within 0.6 m: some tackles
   win it, some miss and leave the defender slowed for 0.6 s. Otherwise the defender
   starts far away and the shot is clean: some score, some go wide.

A scene ends 1 s after the ball stops or leaves the area. The moment the defender wins
the ball, the picture holds for 1 s with "BALL WON", as the rules will end an attack
there (P4). Outside scene 4 the defender runs right, then left, switching every 2 s.

Press F3 for the debug overlay: tick, steps this frame, alpha, fps, game time against
real time, the state hash, current contacts, possession, the last tackle, recovery and
the last goal. Esc or closing the window quits.

With --keys you play the defender (blue) against the scripted attacker. Every attack
starts from a new seeded position and the attacker picks a move (straight, cut inside,
go wide, stop and turn), shown in F3. Arrows or WASD to move, Shift held to jockey at
half speed, Space to tackle. A tackle shows as a short lunge line: green if it won the
ball, yellow if it poked it loose, red if it missed. F3 also shows the chances the last
tackle had, and the last shot's distance and speed. Every shot, tackle, goal and change
of possession is also written to logs/play.txt, so an odd moment can be read back.

Run:
    python -m app.play          the demo scenes
    python -m app.play --keys   you defend with the keyboard
    python -m app.play --slow   adds 50 ms to every frame, imitating a weak computer
"""

import argparse
import dataclasses
import time

import numpy as np
import pygame

from app.controls import PressLatch, move_from_keys
from app.interpolate import interpolate
from app.playlog import PlayLog, describe
from app.render import draw_frame
from app.timestep import Advance, advance
from app.view import View
from sim.attacker import AttackerMemory, AttackPlan, attacker_intent, plan_attack, start_attack
from sim.collide import find_contacts
from sim.config import Config
from sim.events import Goal, Shot, Tackle
from sim.state import Body, Intent, Intents, Shoot, State, state_hash
from sim.step import step
from sim.vec2 import Vec2

WINDOW_SIZE = (1280, 720)
FRAME_CAP = 240
"""Most frames drawn per second, so the window does not keep a CPU core busy."""
SLOW_FRAME_DELAY = 0.05
"""Extra seconds added to every frame with --slow."""


def _aimed(start: Vec2, target: Vec2, speed: float) -> tuple[Vec2, Vec2]:
    """A launch from `start` straight at `target` at `speed` metres per second."""
    return start, (target - start).normalized() * speed


STANDING_ATTACKER = Vec2(12, 10)
DRIBBLE_START = Vec2(-20, 25)
LAUNCHES: tuple[tuple[Vec2, Vec2], ...] = (
    (Vec2(-25, 10), Vec2(15, 0)),  # rolled along the defender's line
    _aimed(Vec2(-20, 25), Vec2(-1, 0), 20.0),  # shot into the goal
    _aimed(Vec2(-10, 12), Vec2(-3.66, 0), 35.0),  # hard shot at the left post
    (DRIBBLE_START + Vec2(0.6, 0), Vec2(0, 0)),  # at the attacker's feet: the dribble
)
"""Demo scenes, used in turn: the ball's start position and velocity. Every start is
inside the area, so a restart is visibly a jump and never looks like a bounce off the
edge. The last scene is the attacker dribbling at goal."""
DRIBBLE_SCENE = len(LAUNCHES) - 1
GOAL_BANNER_TICKS = 60
"""How long "GOAL" stays on screen after a goal, in updates (1 s)."""
GOAL_GOLD = (255, 200, 40)
GOAL_BANNER_Y = 28.0
"""Height up the pitch, in metres, where the banner is centred: clear of every line."""
RESTART_DELAY_TICKS = 60
"""Updates to wait (1 s) after the ball stops or leaves before a new one appears."""
TURN_EVERY_TICKS = 120
"""The demo defender switches direction every this many updates (2 s)."""
BALL_WON_FREEZE_TICKS = 60
"""When the defender wins the ball the demo holds the picture this long (1 s), then
moves on, as the rules will end an attack there (P4)."""
SHOOTING_DISTANCE = 16.0
"""In the dribble scene the attacker shoots once this close to the middle of the goal,
in metres (about the edge of the penalty area)."""
FAR_CORNER_X = 2.8
"""The attacker aims at the far side of the goal, this far from the middle, in metres."""
CHASE_SPEED_LIMIT = 10.0
"""The demo attacker only runs after a loose ball slower than this (not their own shot)."""
DEMO_TACKLE_DISTANCE = 0.6
"""In the dribble scene the defender tackles once the ball is this close, in metres."""
DRIBBLE_DEFENDER_START = Vec2(-8, 14)
"""Where the defender starts a challenged dribble: in the attacker's path to goal."""
DRIBBLE_DEFENDER_AWAY = Vec2(25, 30)
"""Where the defender starts an unchallenged dribble: far away, so the shot is clean."""


def launch_ball(index: int, config: Config) -> Body:
    """The ball for launch number `index`, cycling through `LAUNCHES`."""
    pos, vel = LAUNCHES[index % len(LAUNCHES)]
    return Body(pos=pos, vel=vel, radius=config.ball_radius)


def start_scene(state: State, scene: int, config: Config, challenged: bool = True) -> State:
    """`state` with the ball, the players and possession set up for `scene`.

    In the dribble scene the defender starts in the attacker's path when `challenged`,
    and far away otherwise; in the other scenes they carry on where they are.
    """
    dribble = scene == DRIBBLE_SCENE
    attacker = Body(
        pos=DRIBBLE_START if dribble else STANDING_ATTACKER,
        vel=Vec2(0, 0),
        radius=config.player_radius,
    )
    defender = state.defender
    if dribble:
        start = DRIBBLE_DEFENDER_START if challenged else DRIBBLE_DEFENDER_AWAY
        defender = Body(pos=start, vel=Vec2(0, 0), radius=config.player_radius)
    return dataclasses.replace(
        state,
        ball=launch_ball(scene, config),
        attacker=attacker,
        defender=defender,
        possession="attacker" if dribble else None,
        recovery=0,
    )


def next_scene(scene: int, round_number: int) -> tuple[int, int]:
    """The scene after `scene`, and the round number, which goes up after each full cycle.

    The dribble scene is challenged by the defender in even rounds and not in odd ones.
    """
    following = (scene + 1) % len(LAUNCHES)
    return following, round_number + (1 if following == 0 else 0)


def start_state(config: Config) -> State:
    """The demo's starting state: the first scene, with the defender at (0, 10)."""
    still = Body(pos=Vec2(0, 10), vel=Vec2(0, 0), radius=config.player_radius)
    blank = State(tick=0, ball=launch_ball(0, config), attacker=still, defender=still)
    return start_scene(blank, 0, config)


def ball_is_done(state: State, config: Config) -> bool:
    """True once the ball has stopped, left the area on any side, or the defender has it.

    Only the demo restarts on this; it is not a game rule.
    """
    x, y = state.ball.pos.x, state.ball.pos.y
    outside = abs(x) > config.pitch_width / 2 or not 0 <= y <= config.pitch_depth
    return state.ball.vel.length() == 0 or outside or state.possession == "defender"


def demo_intents(state: State, scene: int) -> Intents:
    """What the demo players want this update.

    In the dribble scene the attacker heads for the middle of the goal with the ball and
    shoots at the far corner from 16 m, runs at a slow loose ball, and stands still
    while a shot is in flight or the defender has the ball; the defender runs at the
    ball, tackles once it is within 0.6 m, and stands on the ball once it is won. In
    the other scenes the attacker stands still and the defender runs right, then left,
    switching every 2 s.
    """
    if scene != DRIBBLE_SCENE:
        direction = 1.0 if (state.tick // TURN_EVERY_TICKS) % 2 == 0 else -1.0
        return Intents(attacker=Intent(), defender=Intent(move=Vec2(direction, 0)))
    to_ball = state.ball.pos - state.defender.pos
    if state.possession == "defender":
        defender = Intent()  # ball won: stand on it until the scene restarts
    else:
        defender = Intent(
            move=to_ball.normalized(),
            tackle=state.possession == "attacker" and to_ball.length() <= DEMO_TACKLE_DISTANCE,
        )
    if state.possession == "attacker":
        to_goal = Vec2(0, 0) - state.attacker.pos
        if to_goal.length() <= SHOOTING_DISTANCE:
            far_corner = Vec2(FAR_CORNER_X if state.attacker.pos.x < 0 else -FAR_CORNER_X, 0)
            # Keep running at goal; the shot fires once the ball is back at the feet.
            attacker = Intent(move=to_goal.normalized(), shoot=Shoot(target=far_corner, power=1.0))
        else:
            attacker = Intent(move=to_goal.normalized())
    elif state.possession is None and state.ball.vel.length() < CHASE_SPEED_LIMIT:
        attacker = Intent(move=(state.ball.pos - state.attacker.pos).normalized())
    else:
        attacker = Intent()  # a shot in flight, or the defender's ball: stand still
    return Intents(attacker=attacker, defender=defender)


def overlay_lines(
    curr: State,
    frame: Advance,
    fps: float,
    total_steps: int,
    real_time: float,
    config: Config,
    last_goal: Goal | None,
    last_tackle: Tackle | None,
) -> list[str]:
    """The F3 overlay text, one item per line."""
    return [
        f"tick {curr.tick}   steps this frame {frame.steps}   alpha {frame.alpha:.2f}",
        f"fps {fps:5.1f}",
        f"game time {total_steps * config.dt:7.2f} s   real time {real_time:7.2f} s",
        f"state hash {state_hash(curr)}",
        "contacts " + contacts_text(curr, config),
        f"possession {curr.possession or 'loose'}",
        "last tackle "
        + (
            f"{last_tackle.outcome} at tick {last_tackle.tick} "
            f"({last_tackle.win_chance:.0%} win, {last_tackle.loose_chance:.0%} loose)"
            if last_tackle
            else "none"
        ),
        f"recovery {curr.recovery * config.dt:.2f} s",
        "last goal " + (f"at tick {last_goal.tick}" if last_goal else "none"),
    ]


def contacts_text(state: State, config: Config) -> str:
    """Current contacts for the overlay, such as "attacker-defender 0.10 m", or "none"."""
    contacts = find_contacts(state, config)
    if not contacts:
        return "none"
    return ", ".join(f"{c.a}-{c.b} {c.depth:.2f} m" for c in contacts)


def draw_banner(screen: pygame.Surface, view: View, font: pygame.font.Font, words: str) -> None:
    """Write `words` in gold on a dark, see-through box in the upper middle of the pitch."""
    text = font.render(words, True, GOAL_GOLD)
    centre = view.world_to_screen(Vec2(0, GOAL_BANNER_Y))
    box = text.get_rect(center=(round(centre[0]), round(centre[1]))).inflate(48, 16)
    backing = pygame.Surface(box.size, pygame.SRCALPHA)
    pygame.draw.rect(backing, (0, 0, 0, 170), backing.get_rect(), border_radius=12)
    screen.blit(backing, box)
    screen.blit(text, text.get_rect(center=box.center))


LUNGE_TICKS = 12
"""How long a tackle's lunge line stays on screen, in updates (0.2 s)."""
LUNGE_COLOURS = {
    "won": (60, 220, 90),
    "loose": (245, 200, 40),
    "missed": (235, 70, 60),
}
"""Lunge line colour by tackle outcome: green won, yellow poked loose, red missed."""
LUNGE_WIDTH_PX = 6


def keyboard_move(pressed: pygame.key.ScancodeWrapper) -> Vec2:
    """The defender's wish to move from the keys held right now."""
    return move_from_keys(
        up=pressed[pygame.K_UP] or pressed[pygame.K_w],
        down=pressed[pygame.K_DOWN] or pressed[pygame.K_s],
        left=pressed[pygame.K_LEFT] or pressed[pygame.K_a],
        right=pressed[pygame.K_RIGHT] or pressed[pygame.K_d],
        jockey=pressed[pygame.K_LSHIFT] or pressed[pygame.K_RSHIFT],
    )


def draw_lunge(
    screen: pygame.Surface, view: View, state: State, toward: Vec2, outcome: str, config: Config
) -> None:
    """A short thick line from the defender toward where the ball was when they tackled."""
    reach = min(toward.length(), config.tackle_reach)
    start = state.defender.pos
    end = start + toward.normalized() * reach
    colour = LUNGE_COLOURS[outcome]
    a, b = view.world_to_screen(start), view.world_to_screen(end)
    pygame.draw.line(
        screen, colour, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])), LUNGE_WIDTH_PX
    )


def new_attack(number: int, config: Config) -> tuple[State, AttackPlan]:
    """Attack number `number`: its opening positions and the attacker's plan.

    The attack's own generator is seeded with its number, so attack 7 is always the same.
    """
    attack_rng = np.random.default_rng(number)
    return start_attack(attack_rng, config), plan_attack(attack_rng)


def plan_text(number: int, plan: AttackPlan) -> str:
    """The attacker's plan for the F3 overlay, such as "attack 3: cut inside, left"."""
    side = "right" if plan.side > 0 else "left"
    return f"attack {number}: {plan.move}, {side}, trigger {plan.trigger:.1f} m"


def run(slow: bool, keys: bool) -> None:
    """Open the window and run the fixed-timestep loop until the window is closed.

    Args:
        slow: Add a delay to every frame, imitating a weak computer.
        keys: The person controls the defender with the keyboard, against the scripted
            attacker; otherwise the demo scenes play by themselves.
    """
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("Defender Lab" + (" (slow)" if slow else ""))
    pygame.key.set_repeat()  # a held key sends one key-down, never repeats
    font = pygame.font.SysFont("consolas", 18)
    banner_font = pygame.font.SysFont("arial", 64, bold=True)
    frame_limiter = pygame.time.Clock()

    config = Config()
    view = View.for_config(config, *WINDOW_SIZE)
    rng = np.random.default_rng(0)

    scene = 0
    prev = curr = start_state(config)
    attack_number = 0
    plan: AttackPlan | None = None
    log = PlayLog() if keys else None
    last_shot = "none"
    memory = AttackerMemory()
    if keys:
        prev = curr = (attack := new_attack(attack_number, config))[0]
        plan = attack[1]
        if log is not None:
            log.write([f"--- {plan_text(attack_number, plan)}"])
    tackle_button = PressLatch()
    lunge_until = 0
    lunge_toward = Vec2(0, 0)
    lunge_outcome = "missed"
    last_goal: Goal | None = None
    last_tackle: Tackle | None = None
    banner_until = 0
    frozen_ticks = 0
    round_number = 0
    ticks_since_done = 0
    accumulator = 0.0
    total_steps = 0
    show_overlay = False
    started = last = time.perf_counter()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F3:
                show_overlay = not show_overlay
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                tackle_button.press()
        held_move = keyboard_move(pygame.key.get_pressed()) if keys else Vec2(0, 0)

        now = time.perf_counter()
        frame = advance(accumulator, now - last, config.dt)
        last = now
        accumulator = frame.accumulator

        for _ in range(frame.steps):
            prev = curr
            if frozen_ticks > 0:
                # The defender has won the ball: hold the picture, then the next scene.
                frozen_ticks -= 1
                if frozen_ticks == 0:
                    if keys:
                        attack_number += 1
                        curr, plan = new_attack(attack_number, config)
                        prev, memory = curr, AttackerMemory()
                        if log is not None:
                            log.write([f"--- {plan_text(attack_number, plan)}"])
                    else:
                        scene, round_number = next_scene(scene, round_number)
                        prev = curr = start_scene(curr, scene, config, round_number % 2 == 0)
                continue
            if keys and plan is not None:
                attacker, memory = attacker_intent(plan, memory, curr, config)
                player = Intent(move=held_move, tackle=tackle_button.take())
                intents = Intents(attacker=attacker, defender=player)
            else:
                intents = demo_intents(curr, scene)
            curr, events = step(curr, intents, rng, config)
            if log is not None:
                log.write(describe(prev, curr, events, config))
            if any(isinstance(e, Shot) for e in events):
                out, speed = prev.attacker.pos.length(), curr.ball.vel.length()
                last_shot = f"{out:.1f} m out, {speed:.1f} m/s"
            total_steps += 1
            for event in events:
                if isinstance(event, Goal):
                    last_goal = event
                    banner_until = total_steps + GOAL_BANNER_TICKS
                elif isinstance(event, Tackle):
                    last_tackle = event
                    lunge_until = total_steps + LUNGE_TICKS
                    lunge_toward = prev.ball.pos - prev.defender.pos
                    lunge_outcome = event.outcome
            if curr.possession == "defender":
                frozen_ticks = BALL_WON_FREEZE_TICKS
                continue
            ticks_since_done = ticks_since_done + 1 if ball_is_done(curr, config) else 0
            if ticks_since_done >= RESTART_DELAY_TICKS:
                # Restart only the ball, without sliding it back across the screen.
                if keys:
                    attack_number += 1
                    curr, plan = new_attack(attack_number, config)
                    prev, memory = curr, AttackerMemory()
                    if log is not None:
                        log.write([f"--- {plan_text(attack_number, plan)}"])
                else:
                    scene, round_number = next_scene(scene, round_number)
                    prev = curr = start_scene(curr, scene, config, round_number % 2 == 0)
                ticks_since_done = 0

        lines = None
        if show_overlay:
            fps = frame_limiter.get_fps()
            lines = overlay_lines(
                curr, frame, fps, total_steps, now - started, config, last_goal, last_tackle
            )
            if plan is not None:
                lines.append(plan_text(attack_number, plan))
                lines.append(f"last shot {last_shot}")
        shown = interpolate(prev, curr, frame.alpha)
        draw_frame(screen, view, config, shown, font, lines)
        if total_steps < lunge_until:
            draw_lunge(screen, view, shown, lunge_toward, lunge_outcome, config)
        if frozen_ticks > 0:
            draw_banner(screen, view, banner_font, "BALL WON")
        elif total_steps < banner_until:
            draw_banner(screen, view, banner_font, "GOAL")
        pygame.display.flip()

        if slow:
            time.sleep(SLOW_FRAME_DELAY)
        frame_limiter.tick(FRAME_CAP)

    if log is not None:
        log.close()
    pygame.quit()


def main() -> None:
    """Parse the command line and run the demo."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--slow", action="store_true", help="add 50 ms to every frame to imitate a weak computer"
    )
    parser.add_argument(
        "--keys",
        action="store_true",
        help="defend with the keyboard against the dribbling attacker",
    )
    args = parser.parse_args()
    run(args.slow, args.keys)


if __name__ == "__main__":
    main()
