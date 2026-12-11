# Defender Lab

A top-down 2D football game on a custom Python engine, with a 1v1 defender trained by
reinforcement learning. A game designer changes **how** the defender plays (tight and
aggressive, or patient and standing off) with sliders, **without retraining**. A suite of
test scenarios measures that each slider really moves the behaviour it promises.

<p align="center">
  <img src="docs/media/hero.gif" width="100%"
       alt="A cut inside and a goal, a slide tackle that wins the ball, a shot off the post and in">
</p>
<p align="center"><em>The engine so far (v0.1): the scripted attacker against a hand-written
defender bot. The RL defender comes next. <a href="docs/media/demo.mp4">Watch 60 s of
attacks</a>.</em></p>

![Build progress](docs/progress.svg)

## Why

Reinforcement learning can produce strong game AI, but designers usually get a black box:
to change its style, someone has to redesign rewards and retrain. This project explores
the opposite: one trained defender whose style is a set of dials a designer can turn at
runtime, with numbers that show what each dial does and what it costs.

- **Style is a reward, skill is a body limit.** Sliders shape what the defender *wants*.
  Weaker defenders get slower bodies and worse tackles, so they still try hard and fail
  like a person would.
- **Every claim is measured.** Behaviour tests run at many slider values and check that
  the measured behaviour moves with the slider, plus a held-out set of attacks the
  defender never trained on.

## How it's built

```
sim/    the game world: state, physics, rules, step()    pure Python, no window
app/    the real-time window: loop, input, drawing       the only place pygame is used
tests/  unit, determinism and behaviour tests
docs/   spec, decisions, progress picture
```

- **One pure function moves the world:** `step(state, intents, rng, config)` returns the
  next state and what happened. It reads nothing else: no clock, no keyboard, no global
  settings. The same inputs always give the same result, so runs replay exactly and
  training can run headless at full speed.
- **Fixed timestep.** The world always advances in slices of 1/60 s; the window draws
  between them with interpolation, so the game behaves the same on every machine.
- **Frozen state.** Every update builds a new state and never changes the old one.
- **One input type for every controller.** Keyboard, scripted attacker and RL agent all
  send the same `Intent`, so swapping a human for an agent changes nothing in the engine.

Details: [spec](docs/SPEC.md) · [decisions and reasons](docs/DECISIONS.md)

## Roadmap

<!-- roadmap:start -->
| Phase | What | Status |
|---|---|---|
| P0 | Setup | ✅ Done |
| P1 | Engine core | ✅ Done |
| P2 | Physics | ✅ Done |
| P3 | Dribbling and tackling | ✅ Done |
| P4 | Playable 1v1 | ✅ Done |
| P5 | Headless and replay | ✅ Done |
| M1 | Engine v1 | ✅ Done |
| P6 | Baseline RL defender | ⬜ Not started |
| P7 | Style sliders | ⬜ Not started |
| P8 | Test scenarios | ⬜ Not started |
| M2 | Controllable defender | ⬜ Not started |
| P9 | Write-up | ⬜ Not started |
| Gate | Pick extensions | ⬜ Not started |
<!-- roadmap:end -->

## Play it

You are the defender. The computer attacks your goal 20 times; stop it scoring.

Needs [Python 3.13](https://www.python.org/downloads/) and Git. In a terminal:

```
git clone https://github.com/baghdme/defender-lab.git
cd defender-lab
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
pip install -e ".[app]"
python -m app.play
```

Next time, only the `cd`, `activate` and `python -m app.play` lines are needed.

| Key | Does |
|---|---|
| Arrows or WASD | Move |
| Shift (hold) | Jockey: move at half speed, to stay goal-side and not get skipped past |
| Space | Tackle: works when the ball is within about a metre, best from the front. Miss and you are off balance for a moment |
| P | Pause |
| R | Restart the session |
| F3 | Debug overlay |
| Esc | Quit |

**How an attack ends.** You defend it if you win the ball, the ball goes out, or the
attacker runs out of time (20 s). You concede if it goes in, even off you. If the
attacker gets past you and shoots wide, it counts as a miss for both. After 20 attacks a
summary shows how you did; Enter plays again.

## Run it

Requires Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
pip install -e ".[dev,app]"            # add ,clips to render clips

python -m app.play                # play: defend 20 attacks (arrows/WASD, Shift, Space, P, R)
python -m app.play --demo         # the physics demo scenes (add --slow for a weak computer)
python -m tools.run --defender presses --attacks 1000 --cores 8   # headless, with a bot defending
python -m app.play --replay replays/<file>.json --attack 3     # watch a recorded session again
python -m tools.highlights --attacks 2000   # find highlight moments, write clips/picks.json
python -m tools.clip --picks docs/media/picks.json --numbers 1153,201,1699 --gif docs/media/hero.gif --size 854x480
pytest                            # the tests
python tools/progress.py          # redraw the progress picture and the roadmap table
```

Every session you play is saved to `replays/`, one file named by date and time; pass it to
`--replay` to watch it again.

## Speed

The simulation runs headless at about **13,000 steps per second on one core**, roughly
200 times faster than real time, and about **36,000 steps per second** on a 4-core laptop
(Intel i7-1185G7, 8 threads) with `--cores 8`. An attack lasts about 300 steps (5 s of
game time). No speed tricks are used, so `sim/` stays plain Python.

Benchmark defenders, 1,000 attacks each (seed 0):

| Bot | Defended | Conceded | Missed chances |
|---|---|---|---|
| stands (does nothing) | 67 | 676 | 257 |
| jockeys (goal-side, never tackles) | 255 | 578 | 167 |
| presses (charges and tackles) | 665 | 290 | 45 |
| blends (jockeys, then presses within 3 m) | 791 | 173 | 36 |
