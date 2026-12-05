"""Real-time window: the fixed timestep, drawing and the physics so far, working together.

The ball is rolled from the left side along the defender's line, slows down on the
grass, bounces off the players, and starts over 1 s after it stops or leaves the area. The
defender runs right, then left, switching every 2 s, and shoves the attacker, who stands
in its path.

Press F3 for the debug overlay: tick, steps this frame, alpha, fps, game time against
real time, the state hash and current contacts. Esc or closing the window quits.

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
from sim.state import Body, Intent, Intents, State, state_hash
from sim.step import step
from sim.vec2 import Vec2

WINDOW_SIZE = (1280, 720)
FRAME_CAP = 240
"""Most frames drawn per second, so the window does not keep a CPU core busy."""
SLOW_FRAME_DELAY = 0.05
"""Extra seconds added to every frame with --slow."""
BALL_START_SPEED = 15.0
"""Speed the demo ball is rolled at, in metres per second. It rolls about 49 m."""
BALL_START_X = -25.0
"""Where the demo ball starts, in metres. Inside the area, so a restart is visibly a
jump and never looks like a bounce off the edge."""
RESTART_DELAY_TICKS = 60
"""Updates to wait (1 s) after the ball stops or leaves before a new one appears."""
TURN_EVERY_TICKS = 120
"""The demo defender switches direction every this many updates (2 s)."""


def start_state(config: Config) -> State:
    """The demo's starting state: ball on the left rolling right along y = 10,
    the defender in its path, and the attacker standing further along the same line."""
    ball_vel = Vec2(BALL_START_SPEED, 0)
    return State(
        tick=0,
        ball=Body(pos=Vec2(BALL_START_X, 10), vel=ball_vel, radius=config.ball_radius),
        attacker=Body(pos=Vec2(12, 10), vel=Vec2(0, 0), radius=config.player_radius),
        defender=Body(pos=Vec2(0, 10), vel=Vec2(0, 0), radius=config.player_radius),
    )


def ball_is_done(state: State, config: Config) -> bool:
    """True once the ball has stopped or left the area on any side.

    Only the demo restarts on this; it is not a game rule.
    """
    x, y = state.ball.pos.x, state.ball.pos.y
    outside = abs(x) > config.pitch_width / 2 or not 0 <= y <= config.pitch_depth
    return state.ball.vel.length() == 0 or outside


def demo_intents(tick: int) -> Intents:
    """The attacker stands still; the defender runs right, then left, every 2 s."""
    direction = 1.0 if (tick // TURN_EVERY_TICKS) % 2 == 0 else -1.0
    return Intents(attacker=Intent(), defender=Intent(move=Vec2(direction, 0)))


def overlay_lines(
    curr: State, frame: Advance, fps: float, total_steps: int, real_time: float, config: Config
) -> list[str]:
    """The F3 overlay text, one item per line."""
    return [
        f"tick {curr.tick}   steps this frame {frame.steps}   alpha {frame.alpha:.2f}",
        f"fps {fps:5.1f}",
        f"game time {total_steps * config.dt:7.2f} s   real time {real_time:7.2f} s",
        f"state hash {state_hash(curr)}",
        "contacts " + contacts_text(curr, config),
    ]


def contacts_text(state: State, config: Config) -> str:
    """Current contacts for the overlay, such as "attacker-defender 0.10 m", or "none"."""
    contacts = find_contacts(state, config)
    if not contacts:
        return "none"
    return ", ".join(f"{c.a}-{c.b} {c.depth:.2f} m" for c in contacts)


def run(slow: bool) -> None:
    """Open the window and run the fixed-timestep loop until the window is closed."""
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("Defender Lab" + (" (slow)" if slow else ""))
    font = pygame.font.SysFont("consolas", 18)
    frame_limiter = pygame.time.Clock()

    config = Config()
    view = View.for_config(config, *WINDOW_SIZE)
    rng = np.random.default_rng(0)

    prev = curr = start_state(config)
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
            curr, _events = step(curr, demo_intents(curr.tick), rng, config)
            total_steps += 1
            ticks_since_done = ticks_since_done + 1 if ball_is_done(curr, config) else 0
            if ticks_since_done >= RESTART_DELAY_TICKS:
                # Restart only the ball, without sliding it back across the screen.
                ball = start_state(config).ball
                prev = curr = dataclasses.replace(curr, ball=ball)
                ticks_since_done = 0

        lines = None
        if show_overlay:
            fps = frame_limiter.get_fps()
            lines = overlay_lines(curr, frame, fps, total_steps, now - started, config)
        draw_frame(screen, view, config, interpolate(prev, curr, frame.alpha), font, lines)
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
