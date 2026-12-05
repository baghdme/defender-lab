"""Real-time window for P1: the fixed timestep, interpolation and pitch drawing working.

The ball rolls across the playing area and starts over when it leaves. Both players
stand still. Press F3 for the debug overlay: tick, steps this frame, alpha, fps, game
time against real time, and the state hash. Esc or closing the window quits.

Run:
    python -m app.play          normal speed
    python -m app.play --slow   adds 50 ms to every frame, imitating a weak computer
"""

import argparse
import time

import numpy as np
import pygame

from app.interpolate import interpolate
from app.render import draw_frame
from app.timestep import Advance, advance
from app.view import View
from sim.config import Config
from sim.state import Body, Intent, Intents, State, state_hash
from sim.step import step
from sim.vec2 import Vec2

WINDOW_SIZE = (1280, 720)
FRAME_CAP = 240
"""Most frames drawn per second, so the window does not keep a CPU core busy."""
SLOW_FRAME_DELAY = 0.05
"""Extra seconds added to every frame with --slow."""


def start_state(config: Config) -> State:
    """The demo's starting state: ball at the left touchline rolling right at 8 m/s."""
    half_width = config.pitch_width / 2
    return State(
        tick=0,
        ball=Body(pos=Vec2(-half_width, 17.5), vel=Vec2(8, 0), radius=config.ball_radius),
        attacker=Body(pos=Vec2(0, 25), vel=Vec2(0, 0), radius=config.player_radius),
        defender=Body(pos=Vec2(0, 10), vel=Vec2(0, 0), radius=config.player_radius),
    )


def ball_has_left(state: State, config: Config) -> bool:
    """True once the ball is past the right touchline (demo restart, not a game rule)."""
    return state.ball.pos.x > config.pitch_width / 2


def overlay_lines(
    curr: State, frame: Advance, fps: float, total_steps: int, real_time: float, config: Config
) -> list[str]:
    """The F3 overlay text, one item per line."""
    return [
        f"tick {curr.tick}   steps this frame {frame.steps}   alpha {frame.alpha:.2f}",
        f"fps {fps:5.1f}",
        f"game time {total_steps * config.dt:7.2f} s   real time {real_time:7.2f} s",
        f"state hash {state_hash(curr)}",
    ]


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
    stand_still = Intents(attacker=Intent(), defender=Intent())

    prev = curr = start_state(config)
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
            curr, _events = step(curr, stand_still, rng, config)
            total_steps += 1
            if ball_has_left(curr, config):
                # Restart without sliding the ball back across the screen.
                prev = curr = start_state(config)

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
