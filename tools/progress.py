"""Draw the project progress picture and the README roadmap from one task list.

Run from the repository root after a task is merged:

    python tools/progress.py

It writes `docs/progress.svg` (the chalk pitch with one station per phase) and rewrites
the roadmap table in `README.md` between the roadmap markers. To mark a task done, add
its ID to `DONE` below.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SVG_PATH = ROOT / "docs" / "progress.svg"
README_PATH = ROOT / "README.md"
ROADMAP_START = "<!-- roadmap:start -->"
ROADMAP_END = "<!-- roadmap:end -->"

DONE: frozenset[str] = frozenset(
    {
        "T0.1",
        "T0.2",
        "T1.1",
        "T1.2",
        "T1.3",
        "T1.4",
        "T2.1",
        "T2.2",
        "T2.3",
        "T2.4",
        "T3.1",
        "T3.2",
        "T3.3",
        "T4.1",
        "T4.2",
        "T4.3",
        "T5.1",
        "T5.2",
        "TV.1",
        "M1",
    }
)


@dataclass(frozen=True)
class Task:
    """One task from the build plan."""

    id: str
    title: str
    hours: float


@dataclass(frozen=True)
class Phase:
    """One phase (or milestone) from the build plan."""

    id: str
    title: str
    tasks: tuple[Task, ...]
    milestone: bool = False


PHASES: tuple[Phase, ...] = (
    Phase(
        "P0",
        "Setup",
        (
            Task("T0.1", "Repo, venv, pytest, ruff, CI", 2),
            Task("T0.2", "Spec, decisions and working docs", 3),
        ),
    ),
    Phase(
        "P1",
        "Engine core",
        (
            Task("T1.1", "State and a pure step()", 5),
            Task("T1.2", "Fixed timestep loop and interpolation", 6),
            Task("T1.3", "World to screen, pitch drawing, F3 overlay", 4),
            Task("T1.4", "Guard test: no pygame in sim/", 1),
        ),
    ),
    Phase(
        "P2",
        "Physics",
        (
            Task("T2.1", "Integration, acceleration, friction and drag", 5),
            Task("T2.2", "Collision detection", 5),
            Task("T2.3", "Collision response", 3),
            Task("T2.4", "No tunnelling, goal by line crossing", 7),
        ),
    ),
    Phase(
        "P3",
        "Dribbling and tackling",
        (
            Task("T3.1", "Dribble model", 6),
            Task("T3.2", "Tackle with recovery time", 6),
            Task("T3.3", "Shot and loose ball", 4),
        ),
    ),
    Phase(
        "P4",
        "Playable 1v1",
        (
            Task("T4.1", "Keyboard defender", 4),
            Task("T4.2", "Scripted attacker", 6),
            Task("T4.3", "Rules, reset and score", 5),
        ),
    ),
    Phase(
        "P5",
        "Headless and replay",
        (
            Task("T5.1", "Headless runner and benchmark", 3),
            Task("T5.2", "Record, replay and state hash test", 7),
            Task("TV.1", "Animated players", 4),
        ),
    ),
    Phase(
        "M1", "Engine v1", (Task("M1", "Tag v0.1, README GIF and a 60 s video", 1),), milestone=True
    ),
    Phase(
        "P6",
        "Baseline RL defender",
        (
            Task("T6.1", "Gymnasium environment", 7),
            Task("T6.2", "Scripted baseline defender", 3),
            Task("T6.3", "Reward v1, PPO, 3 seeds", 10),
            Task("T6.4", "Curriculum and reward hacking review", 10),
        ),
    ),
    Phase(
        "P7",
        "Style sliders",
        (
            Task("T7.1", "Slider 1: stands off vs tackles", 8),
            Task("T7.2", "Slider sweep and cost plot", 6),
            Task("T7.3", "Slider 2: shows inside vs outside", 6),
            Task("T7.4", "Sliders in game", 4),
        ),
    ),
    Phase(
        "P8",
        "Test scenarios",
        (
            Task("T8.1", "Scenario format and runner", 6),
            Task("T8.2", "20 to 40 tests and a held-out set", 9),
        ),
    ),
    Phase("M2", "Controllable defender", (Task("M2", "Tag v0.2", 1),), milestone=True),
    Phase(
        "P9",
        "Write-up",
        (Task("T9.1", "README, video and write-up", 12), Task("T9.2", "Share for feedback", 2)),
    ),
    Phase("Gate", "Pick extensions", (Task("G", "Choose up to 2 extensions", 2),), milestone=True),
)

PITCH = "#1f7a3f"
PITCH_STRIPE = "#22863f"
CHALK = "#f4fbf6"
ACCENT = "#ffd32a"
SOFT_TEXT = "#d7ecdd"
FONT = "'Barlow Condensed', 'Arial Narrow', 'Roboto Condensed', Arial, sans-serif"

WIDTH = 1200
HEADER = 120
FIGURE = 290
FOOTER = 40
HEIGHT = HEADER + FIGURE + FOOTER


def fraction_done(phase: Phase, done: frozenset[str]) -> float:
    """Share of a phase's tasks that are done, from 0 to 1."""
    return sum(task.id in done for task in phase.tasks) / len(phase.tasks)


def _station(cx: float, cy: float, r: float, f: float) -> str:
    """One phase station: an open chalk circle, filled yellow by the share done."""
    circle = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" stroke="{CHALK}" stroke-width="2"'
    ring = f'{circle} fill="#ffffff33"/>'
    if f >= 1:
        return f'{circle} fill="{ACCENT}"/>'
    if f <= 0:
        return ring
    angle = f * 2 * math.pi
    x2, y2 = cx + r * math.sin(angle), cy - r * math.cos(angle)
    large = 1 if f > 0.5 else 0
    wedge = (
        f'<path d="M{cx:.1f},{cy:.1f} L{cx:.1f},{cy - r:.1f} '
        f'A{r},{r} 0 {large} 1 {x2:.1f},{y2:.1f} Z" fill="{ACCENT}"/>'
    )
    return ring + wedge


def render_svg(done: frozenset[str] = DONE) -> str:
    """Return the progress picture as SVG text."""
    all_tasks = [task for phase in PHASES for task in phase.tasks]
    hours_total = sum(task.hours for task in all_tasks)
    hours_done = sum(task.hours for task in all_tasks if task.id in done)
    tasks_done = sum(task.id in done for task in all_tasks)
    percent = round(100 * hours_done / hours_total)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Project progress: {percent}%">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="14" fill="{PITCH}"/>',
        f'<text x="48" y="62" font-family="{FONT}" font-weight="700" font-size="44" '
        f'fill="{CHALK}">Defender Lab build progress</text>',
        f'<text x="48" y="96" font-family="{FONT}" font-size="20" fill="{SOFT_TEXT}">'
        "Engine, playable 1v1, RL defender, style sliders, test scenarios</text>",
        f'<text x="{WIDTH - 48}" y="70" text-anchor="end" font-family="{FONT}" '
        f'font-weight="700" font-size="60" fill="{ACCENT}">{percent}%</text>',
        f'<text x="{WIDTH - 48}" y="98" text-anchor="end" font-family="{FONT}" font-size="18" '
        f'fill="{SOFT_TEXT}">{tasks_done} of {len(all_tasks)} tasks · '
        f"{hours_done:g} of {hours_total:g} h planned</text>",
        f'<g transform="translate(0,{HEADER})">',
    ]

    margin, top, bottom = 60.0, 34.0, FIGURE - 30.0
    mid = (top + bottom) / 2
    field = WIDTH - 2 * margin
    line = f'stroke="{CHALK}" stroke-opacity=".75" stroke-width="2" fill="none"'

    stripe = field / 8
    for i in range(0, 8, 2):
        parts.append(
            f'<rect x="{margin + i * stripe:.1f}" y="{top}" width="{stripe:.1f}" '
            f'height="{bottom - top}" fill="{PITCH_STRIPE}"/>'
        )
    box_h, box_w, goal_h = (bottom - top) * 0.5, 70.0, (bottom - top) * 0.2
    parts += [
        f'<rect x="{margin}" y="{top}" width="{field}" height="{bottom - top}" {line}/>',
        f'<line x1="{WIDTH / 2}" y1="{top}" x2="{WIDTH / 2}" y2="{bottom}" {line}/>',
        f'<circle cx="{WIDTH / 2}" cy="{mid}" r="{min(46, (bottom - top) * 0.22):.1f}" {line}/>',
        f'<rect x="{margin}" y="{mid - box_h / 2}" width="{box_w}" height="{box_h}" {line}/>',
        f'<rect x="{WIDTH - margin - box_w}" y="{mid - box_h / 2}" width="{box_w}" '
        f'height="{box_h}" {line}/>',
        f'<rect x="{margin - 10}" y="{mid - goal_h / 2}" width="10" height="{goal_h}" '
        f'fill="{CHALK}" fill-opacity=".9"/>',
        f'<rect x="{WIDTH - margin}" y="{mid - goal_h / 2}" width="10" height="{goal_h}" '
        f'fill="{CHALK}" fill-opacity=".9"/>',
    ]

    n = len(PHASES)

    def x(i: int) -> float:
        return margin + field * i / (n - 1)

    def y(i: int) -> float:
        return mid + (1 if i % 2 else -1) * (bottom - top) * 0.17

    points = " ".join(f"{x(i):.1f},{y(i):.1f}" for i in range(n))
    parts.append(
        f'<polyline points="{points}" fill="none" stroke="{CHALK}" stroke-width="2" '
        'stroke-dasharray="5 6" stroke-opacity=".9"/>'
    )

    fractions = [fraction_done(phase, done) for phase in PHASES]
    current = next((i for i, f in enumerate(fractions) if f < 1), n - 1)
    for i, phase in enumerate(PHASES):
        r = 11 if phase.milestone else 9
        parts.append(_station(x(i), y(i), r, fractions[i]))
        label_y = y(i) + r + 18 if i % 2 else y(i) - r - 9
        parts.append(
            f'<text x="{x(i):.1f}" y="{label_y:.1f}" text-anchor="middle" font-family="{FONT}" '
            f'font-weight="700" font-size="16" fill="{CHALK}">{phase.id}</text>'
        )

    bx, by = x(current), y(current) + (-24 if current % 2 else 24)
    parts.append(
        f'<g transform="translate({bx:.1f},{by:.1f})">'
        '<ellipse cx="2" cy="10" rx="9" ry="3" fill="#000" opacity=".25"/>'
        '<circle r="9" fill="#fff" stroke="#0f1a13" stroke-width="1.5"/>'
        '<path d="M0,-4 L3.8,-1.2 L2.4,3.2 L-2.4,3.2 L-3.8,-1.2 Z" fill="#0f1a13"/></g>'
    )
    parts.append("</g>")

    legend_y = HEADER + FIGURE + 22
    parts += [
        f'<circle cx="54" cy="{legend_y - 5}" r="6" fill="{ACCENT}"/>',
        f'<text x="66" y="{legend_y}" font-family="{FONT}" font-size="16" fill="{SOFT_TEXT}">'
        "done</text>",
        f'<circle cx="124" cy="{legend_y - 5}" r="6" fill="#ffffff55" stroke="#fff" '
        'stroke-width="2"/>',
        f'<text x="136" y="{legend_y}" font-family="{FONT}" font-size="16" fill="{SOFT_TEXT}">'
        "to do</text>",
        f'<text x="206" y="{legend_y}" font-family="{FONT}" font-size="16" fill="{SOFT_TEXT}">'
        "The ball marks the phase in progress. Percent counts planned hours of finished "
        "tasks.</text>",
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def roadmap_markdown(done: frozenset[str] = DONE) -> str:
    """Return the README roadmap table, one row per phase."""
    rows = ["| Phase | What | Status |", "|---|---|---|"]
    for phase in PHASES:
        f = fraction_done(phase, done)
        status = "✅ Done" if f >= 1 else ("🟡 In progress" if f > 0 else "⬜ Not started")
        rows.append(f"| {phase.id} | {phase.title} | {status} |")
    return "\n".join(rows)


def update_readme(text: str, done: frozenset[str] = DONE) -> str:
    """Return the README text with the roadmap section replaced.

    Raises:
        ValueError: If the roadmap markers are missing.
    """
    start, end = text.find(ROADMAP_START), text.find(ROADMAP_END)
    if start < 0 or end < start:
        raise ValueError("README is missing the roadmap markers")
    before = text[: start + len(ROADMAP_START)]
    return f"{before}\n{roadmap_markdown(done)}\n{text[end:]}"


def main() -> None:
    """Write the SVG and refresh the README roadmap."""
    SVG_PATH.write_text(render_svg(), encoding="utf-8", newline="\n")
    readme = README_PATH.read_text(encoding="utf-8")
    README_PATH.write_text(update_readme(readme), encoding="utf-8", newline="\n")
    print(f"wrote {SVG_PATH.relative_to(ROOT)} and refreshed the README roadmap")


if __name__ == "__main__":
    main()
