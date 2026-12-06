"""Render clips from recorded attacks: a GIF for the README and an MP4 video.

    python -m tools.clip --numbers 12,40,7 --gif docs/media/hero.gif --size 640x360
    python -m tools.clip --numbers 12,40,7,3,25 --mp4 docs/media/demo.mp4 --size 1280x720

The attacks come from clips/picks.json (written by tools.highlights): its seed, bot and
captions. They are played again with the same bot, which is deterministic, and drawn
with the game's own drawing code off-screen at double resolution, then a camera window
is cut out and scaled to the clip's size. The camera frames the ball and both players:
as close as about 23 x 13 m, zooming out smoothly when they spread apart, and keeping
them below the caption. Then: 30 frames per second, half speed for a second around each key
moment (the tackle, the shot, the post), a caption at the top for each attack, replaced by
its result at the end.

Needs the `clips` extra: pip install -e ".[clips]".
"""

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402

from app.game import RESULT_WORDS  # noqa: E402
from app.render import draw_frame  # noqa: E402
from app.sprites import SLIDE_TIME, Animator  # noqa: E402
from app.view import View  # noqa: E402
from sim.attack import attack_setup  # noqa: E402
from sim.config import Config  # noqa: E402
from sim.replay import Recording, replay_steps  # noqa: E402
from tools.highlights import CLIPS_DIR, record_attacks  # noqa: E402

CANVAS = (2560, 1440)
"""Frames are drawn at twice the game's size (about 34 pixels per metre)..."""
CAMERA_MIN = 800
"""...then a window at least this many canvas pixels wide (16:9) is cut out around the action."""
CAMERA_MIN_CLOSE = 400
"""...or this wide (about 12 m) around the key moment, in slow motion, to see the tackle."""
CAMERA_MARGIN = 140
"""Canvas pixels kept around the ball and the players (about 4 m)..."""
CAMERA_MARGIN_CLOSE = 80
"""...or about 2.4 m around the key moment."""
CAPTION_ROOM = 0.2
"""Share of the window's height at the top kept clear of the action, for the caption.
(The top is the far side of the pitch; the goal is at the bottom edge of the canvas.)"""
CAMERA_EASE = 0.12
"""Share of the way the camera moves toward its target each frame (smooth following)."""
SLOW_WINDOW = 30
"""Updates either side of a key moment shown at half speed (0.5 s of game time)."""
HOLD_FRAMES = 30
"""Frames the result stays on screen after each attack (1 s at 30 fps)."""
CAPTION_COLOUR = (240, 245, 240)
BANNER_COLOUR = (255, 200, 40)
MP4_QUALITY = 5
"""imageio's H.264 quality (0 to 10): 5 looks the same as 8 for these flat colours at a
ninth of the size (60 s at 720p: about 2 MB instead of 17.5 MB)."""


class Camera:
    """Frames the ball and both players, smoothly: moves and zooms toward its target."""

    def __init__(self) -> None:
        self.target: tuple[float, float, float] | None = None  # centre x, centre y, width

    @staticmethod
    def aim(view: View, state, close: bool = False) -> tuple[float, float, float]:
        """Centre and width of the 16:9 window that frames the action below the caption;
        `close` for the key moment, which allows a closer shot."""
        points = [view.world_to_screen(b.pos) for b in (state.ball, state.attacker, state.defender)]
        margin = CAMERA_MARGIN_CLOSE if close else CAMERA_MARGIN
        left = min(x for x, _ in points) - margin
        right = max(x for x, _ in points) + margin
        top = min(y for _, y in points) - margin
        bottom = max(y for _, y in points) + margin
        tall = (bottom - top) / (1 - CAPTION_ROOM)
        least = CAMERA_MIN_CLOSE if close else CAMERA_MIN
        width = min(CANVAS[0], max(least, right - left, tall * 16 / 9))
        height = width * 9 / 16
        return (left + right) / 2, (top + bottom) / 2 - CAPTION_ROOM * height / 2, width

    def window(self, view: View, state, close: bool = False) -> pygame.Rect:
        """The canvas rectangle to cut out for this frame."""
        aim = self.aim(view, state, close)
        if self.target is None:
            self.target = aim
        self.target = tuple(t + (a - t) * CAMERA_EASE for t, a in zip(self.target, aim))
        cx, cy, width = self.target
        width = round(width)
        rect = pygame.Rect(0, 0, width, round(width * 9 / 16))
        rect.center = (round(cx), round(cy))
        return rect.clamp(pygame.Rect(0, 0, *CANVAS))


def _shot(canvas: pygame.Surface, window: pygame.Rect, size: tuple[int, int]) -> pygame.Surface:
    """The camera window cut out of the canvas and scaled to the clip's size."""
    return pygame.transform.smoothscale(canvas.subsurface(window), size)


def _banner(surface: pygame.Surface, font: pygame.font.Font, word: str) -> None:
    """The result in gold on a dark box near the top of the frame."""
    image = font.render(word, True, BANNER_COLOUR)
    box = image.get_rect(midtop=(surface.get_width() // 2, 18)).inflate(36, 12)
    backing = pygame.Surface(box.size, pygame.SRCALPHA)
    pygame.draw.rect(backing, (0, 0, 0, 170), backing.get_rect(), border_radius=12)
    surface.blit(backing, box)
    surface.blit(image, image.get_rect(center=box.center))


def _to_image(surface: pygame.Surface, size: tuple[int, int]):  # -> PIL.Image.Image
    """A pygame surface as a PIL image of the given size."""
    from PIL import Image

    image = Image.frombytes("RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB"))
    return image if image.size == size else image.resize(size, Image.LANCZOS)


def _caption(surface: pygame.Surface, font: pygame.font.Font, text: str) -> None:
    """A caption on a dark see-through strip at the top of the frame."""
    image = font.render(text, True, CAPTION_COLOUR)
    box = image.get_rect(midtop=(surface.get_width() // 2, 18))
    box = box.inflate(28, 12)
    backing = pygame.Surface(box.size, pygame.SRCALPHA)
    pygame.draw.rect(backing, (0, 0, 0, 170), backing.get_rect(), border_radius=10)
    surface.blit(backing, box)
    surface.blit(image, image.get_rect(center=box.center))


def render_frames(
    recording: Recording,
    numbers: list[int],
    config: Config,
    size: tuple[int, int],
    captions: dict[int, str],
    keys: dict[int, int] | None = None,
) -> Iterator:  # Iterator[PIL.Image.Image]
    """Frames of the recorded attacks, in the given order.

    Args:
        recording: Recorded attacks (from `record_attacks` or a game session).
        numbers: Which attacks to show, in order.
        config: The rules.
        size: Frame size in pixels.
        captions: A caption per attack number.
        keys: The key moment's tick per attack, shown at half speed. None: no slow motion.
    """
    pygame.init()
    canvas = pygame.Surface(CANVAS)
    view = View.for_config(config, *CANVAS)
    scale = size[1] / 720
    font = pygame.font.SysFont("arial", max(12, round(30 * scale)), bold=True)
    small = pygame.font.SysFont("consolas", 18)
    banner_font = pygame.font.SysFont("arial", max(16, round(54 * scale)), bold=True)
    attacks = {a.number: a for a in recording.attacks}

    for number in numbers:
        attack = attacks[number]
        state, _ = attack_setup(recording.seed, number, config)
        animator = Animator()
        camera = Camera()
        key = (keys or {}).get(number)
        since_frame = 0
        for state_now, events in replay_steps(recording.seed, attack, config):
            animator.on_events(state, events)
            state = state_now
            since_frame += 1
            slow = key is not None and abs(state.tick - key) <= SLOW_WINDOW
            if not slow and since_frame < 2:
                continue
            animator.update(state, since_frame * config.dt)
            since_frame = 0
            draw_frame(canvas, view, config, state, small, None, animator=animator)
            frame = _shot(canvas, camera.window(view, state, close=slow), size)
            _caption(frame, font, captions.get(number, ""))
            yield _to_image(frame, size)
        word = RESULT_WORDS.get(attack.outcome.reason, "") if attack.outcome else ""
        close = key is not None and abs(state.tick - key) <= SLOW_WINDOW
        for _ in range(HOLD_FRAMES):
            animator.pose(config.dt)  # a slide that ended the attack plays out, half speed
            draw_frame(canvas, view, config, state, small, None, animator=animator)
            frame = _shot(canvas, camera.window(view, state, close=close), size)
            if word:
                _banner(frame, banner_font, word)
            else:
                _caption(frame, font, captions.get(number, ""))
            yield _to_image(frame, size)


def _key_colours() -> list[tuple[int, int, int]]:
    """Colours the GIF palette must always hold: kits, boots, skin, ball, lines, text."""
    from app import render, sprites

    kits = [render.ATTACKER_COLOUR, render.DEFENDER_COLOUR]
    return [
        *kits,
        *(sprites._shade(k, 0.65) for k in kits),  # the recovering defender's darker kit
        *sprites.SLIDE_COLOURS.values(),
        sprites.SOCKS,
        sprites.SKIN,
        sprites.HAIR,
        sprites.SHADOW,
        sprites.DUST,
        sprites.OUTLINE,
        render.BALL_COLOUR,
        render.LINE_COLOUR,
        render.NET_COLOUR,
        CAPTION_COLOUR,
        BANNER_COLOUR,
        (0, 0, 0),
    ]


def gif_palette(frames: list):  # -> PIL.Image.Image
    """One palette for the whole GIF: the key colours, plus 40 picked from sample frames.

    A palette per frame loses the players' colours (they are only a few pixels), and
    one shared palette also compresses better."""
    from PIL import Image

    samples = frames[:: max(1, len(frames) // 12)]
    montage = Image.new("RGB", (samples[0].width, samples[0].height * len(samples)))
    for i, frame in enumerate(samples):
        montage.paste(frame, (0, i * frame.height))
    picked = montage.quantize(colors=40, dither=Image.Dither.NONE).getpalette()[: 40 * 3]
    colours = [c for colour in _key_colours() for c in colour] + picked
    palette = Image.new("P", (1, 1))
    palette.putpalette(colours + [0] * (768 - len(colours)))
    return palette


def write_gif(frames: list, path: Path, fps: int) -> None:
    """Write frames as a looping GIF with one shared palette, to keep it light."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    shared = gif_palette(frames)
    palette = [f.quantize(palette=shared, dither=Image.Dither.NONE) for f in frames]
    palette[0].save(
        path,
        save_all=True,
        append_images=palette[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )


def write_mp4(frames: list, path: Path, fps: int) -> None:
    """Write frames as an H.264 MP4 video."""
    import imageio.v2 as imageio
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        path, fps=fps, codec="libx264", quality=MP4_QUALITY, macro_block_size=2
    ) as w:
        for frame in frames:
            w.append_data(np.asarray(frame))


def contact_sheet(picks: dict, config: Config, path: Path) -> None:
    """One labelled frame per pick, at its key moment, on a grid of three columns."""
    pygame.init()
    numbers = [p["number"] for p in picks["picks"]]
    recording = record_attacks(picks["seed"], numbers, picks["bot"], config)
    tile, columns = (426, 240), 3
    rows = max(1, -(-len(numbers) // columns))
    sheet = pygame.Surface((tile[0] * columns, (tile[1] + 26) * rows))
    sheet.fill((20, 20, 20))
    font = pygame.font.SysFont("consolas", 16)
    canvas = pygame.Surface(CANVAS)
    view = View.for_config(config, *CANVAS)
    for i, pick in enumerate(picks["picks"]):
        attack = next(a for a in recording.attacks if a.number == pick["number"])
        animator = Animator()
        state, _ = attack_setup(recording.seed, attack.number, config)
        for state_now, events in replay_steps(recording.seed, attack, config):
            animator.on_events(state, events)
            animator.update(state_now, config.dt)
            state = state_now
            if state.tick >= pick["key"] + 6:
                break
        if animator.sliding:  # the attack ended on the tackle: show it at full stretch
            animator.pose(SLIDE_TIME / 2)
        draw_frame(canvas, view, config, state, font, None, animator=animator)
        x, y = (i % columns) * tile[0], (i // columns) * (tile[1] + 26)
        sheet.blit(_shot(canvas, Camera().window(view, state), tile), (x, y + 26))
        label = f"{i + 1}. #{pick['number']}: {pick['caption']}"
        sheet.blit(font.render(label, True, CAPTION_COLOUR), (x + 6, y + 5))
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(sheet, str(path))


def main() -> None:
    """Render the chosen picks to a GIF and/or an MP4."""
    parser = argparse.ArgumentParser(description="Render clips from highlight picks.")
    parser.add_argument("--picks", type=Path, default=CLIPS_DIR / "picks.json")
    parser.add_argument("--numbers", required=True, help="attack numbers in order, e.g. 12,40,7")
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--mp4", type=Path)
    parser.add_argument("--size", default="640x360")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--gif-fps", type=int, default=15, help="GIF frame rate (lower is lighter)")
    parser.add_argument("--no-slow", action="store_true", help="no slow motion")
    args = parser.parse_args()

    picks = json.loads(args.picks.read_text(encoding="utf-8"))
    numbers = [int(n) for n in args.numbers.split(",")]
    by_number = {p["number"]: p for p in picks["picks"]}
    captions = {n: by_number[n]["caption"] if n in by_number else "" for n in numbers}
    keys = None if args.no_slow else {n: by_number[n]["key"] for n in numbers if n in by_number}
    width, height = (int(v) for v in args.size.split("x"))
    config = Config()
    recording = record_attacks(picks["seed"], numbers, picks["bot"], config)
    frames = list(render_frames(recording, numbers, config, (width, height), captions, keys))
    print(f"{len(frames)} frames, {len(frames) / args.fps:.1f} s")
    if args.gif:
        every = max(1, args.fps // args.gif_fps)
        write_gif(frames[::every], args.gif, args.fps // every)
        print(f"wrote {args.gif} ({args.gif.stat().st_size / 1e6:.1f} MB)")
    if args.mp4:
        write_mp4(frames, args.mp4, args.fps)
        print(f"wrote {args.mp4} ({args.mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
