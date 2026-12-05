"""Real-time window: the fixed timestep, drawing and the physics so far, working together.

Four scenes play in turn:

1. The ball rolled along the defender's line; the defender may control it.
2. A shot into the goal ("GOAL" appears).
3. A hard shot at the left post: it bounces off instead of passing through.
4. The attacker dribbles at goal from the left, chasing the ball if a heavy touch leaves
   it loose, while the defender runs at the ball and tackles within 0.6 m. Some tackles
   win it, some miss and leave the defender slowed for 0.6 s.

A scene ends 1 s after the ball stops or leaves the area. The moment the defender wins
the ball, the picture holds for 1 s with "BALL WON", as the rules will end an attack
there (P4). Outside scene 4 the defender runs right, then left, switching every 2 s.

Press F3 for the debug overlay: tick, steps this frame, alpha, fps, game time against
real time, the state hash, current contacts, possession, the last tackle, recovery and
the last goal. Esc or closing the window quits.

Run:
    python -m app.play          normal speed
    python -m app.play --slow   adds 50 ms to every frame, imitating a weak computer
"""

import argparse
import dataclasses
import time

import numpy as np
import pygame

from app.interpolate import interpolate
from app.render import draw_frame
from app.timestep import Advance, advance
from app.view import View
from sim.collide import find_contacts
from sim.config import Config
from sim.events import Goal, Tackle
from sim.state import Body, Intent, Intents, State, state_hash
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
    (DRIBBLE_START + Vec2(0.5, 0), Vec2(0, 0)),  # at the attacker's feet: the dribble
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
DEMO_TACKLE_DISTANCE = 0.6
"""In the dribble scene the defender tackles once the ball is this close, in metres."""
DRIBBLE_DEFENDER_START = Vec2(-8, 14)
"""Where the defender starts the dribble scene: in the attacker's path to goal."""


def launch_ball(index: int, config: Config) -> Body:
    """The ball for launch number `index`, cycling through `LAUNCHES`."""
    pos, vel = LAUNCHES[index % len(LAUNCHES)]
    return Body(pos=pos, vel=vel, radius=config.ball_radius)


def start_scene(state: State, scene: int, config: Config) -> State:
    """`state` with the ball, the players and possession set up for `scene`.

    In the dribble scene the defender starts in the attacker's path; in the others they
    carry on where they are.
    """
    dribble = scene == DRIBBLE_SCENE
    attacker = Body(
        pos=DRIBBLE_START if dribble else STANDING_ATTACKER,
        vel=Vec2(0, 0),
        radius=config.player_radius,
    )
    defender = state.defender
    if dribble:
        defender = Body(pos=DRIBBLE_DEFENDER_START, vel=Vec2(0, 0), radius=config.player_radius)
    return dataclasses.replace(
        state,
        ball=launch_ball(scene, config),
        attacker=attacker,
        defender=defender,
        possession="attacker" if dribble else None,
        recovery=0,
    )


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

    In the dribble scene the attacker heads for the middle of the goal with the ball,
    runs at it when it is loose, and stops once the defender has it; the defender runs at the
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
        attacker = Intent(move=(Vec2(0, 0) - state.attacker.pos).normalized())
    elif state.possession is None:
        attacker = Intent(move=(state.ball.pos - state.attacker.pos).normalized())
    else:
        attacker = Intent()  # the defender has it: no running into their ball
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
            f"{'won' if last_tackle.success else 'missed'} at tick {last_tackle.tick}"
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


def run(slow: bool) -> None:
    """Open the window and run the fixed-timestep loop until the window is closed."""
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("Defender Lab" + (" (slow)" if slow else ""))
    font = pygame.font.SysFont("consolas", 18)
    banner_font = pygame.font.SysFont("arial", 64, bold=True)
    frame_limiter = pygame.time.Clock()

    config = Config()
    view = View.for_config(config, *WINDOW_SIZE)
    rng = np.random.default_rng(0)

    prev = curr = start_state(config)
    scene = 0
    last_goal: Goal | None = None
    last_tackle: Tackle | None = None
    banner_until = 0
    frozen_ticks = 0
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
                    scene = (scene + 1) % len(LAUNCHES)
                    prev = curr = start_scene(curr, scene, config)
                continue
            curr, events = step(curr, demo_intents(curr, scene), rng, config)
            total_steps += 1
            for event in events:
                if isinstance(event, Goal):
                    last_goal = event
                    banner_until = total_steps + GOAL_BANNER_TICKS
                elif isinstance(event, Tackle):
                    last_tackle = event
            if curr.possession == "defender":
                frozen_ticks = BALL_WON_FREEZE_TICKS
                continue
            ticks_since_done = ticks_since_done + 1 if ball_is_done(curr, config) else 0
            if ticks_since_done >= RESTART_DELAY_TICKS:
                # Restart only the ball, without sliding it back across the screen.
                scene = (scene + 1) % len(LAUNCHES)
                prev = curr = start_scene(curr, scene, config)
                ticks_since_done = 0

        lines = None
        if show_overlay:
            fps = frame_limiter.get_fps()
            lines = overlay_lines(
                curr, frame, fps, total_steps, now - started, config, last_goal, last_tackle
            )
        draw_frame(screen, view, config, interpolate(prev, curr, frame.alpha), font, lines)
        if frozen_ticks > 0:
            draw_banner(screen, view, banner_font, "BALL WON")
        elif total_steps < banner_until:
            draw_banner(screen, view, banner_font, "GOAL")
        pygame.display.flip()

        if slow:
            time.sleep(SLOW_FRAME_DELAY)
        frame_limiter.tick(FRAME_CAP)

    pygame.quit()


def main() -> None:
    """Parse the command line and run the demo."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--slow", action="store_true", help="add 50 ms to every frame to imitate a weak computer"
    )
    run(parser.parse_args().slow)


if __name__ == "__main__":
    main()
