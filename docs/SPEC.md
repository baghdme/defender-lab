# Defender Lab spec

A top-down 2D football game on a custom Python engine, with a 1v1 defender trained by
reinforcement learning. A designer changes the defender's style with sliders, without
retraining, and a suite of test scenarios measures that the sliders work.

Each phase gets its own section here **before** work on it starts: goal, interfaces,
invariants it adds, and "done when" checks that can be tested.

## Global invariants

These hold in every phase.

- `sim/` never imports pygame. A test enforces it.
- `step(state, intents, rng, config) -> (state, events)` is the only place the world changes.
  It reads nothing from outside its inputs: the state, what the players want, a seeded
  random generator, and the fixed rules (`config`, which includes `dt`).
  Events (GOAL, SHOT, BALL_WON, OUT, TIMEOUT) are returned, never printed.
- Fixed `dt = 1/60` s. In the real-time loop, frame time is clamped to 0.25 s.
- No wall clock and no unseeded randomness in `sim/`. One seeded `numpy.random.Generator`
  per episode is passed in.
- Every controller (keyboard, scripted attacker, RL agent) produces the same `Intent`.
- Units are metres. The origin is the centre of the defended goal line; y points up the pitch.
- Collisions: gather all contacts first, then resolve them.
- A goal is the ball's path crossing the goal line between the posts, not an overlap.
- Build only what the current phase needs.

## Layout

```
sim/    game state, physics, rules, step()      no pygame
app/    real-time loop, input, rendering         the only place pygame is used
rl/     Gymnasium env, training, evaluation      from P6
tests/  unit, determinism and scenario tests
docs/   this spec, decisions
```

## P0 Setup

**Goal:** an empty project where tests, lint and CI run, and the working rules are written down.

**Done when:**

- [x] `pytest` passes locally and in CI.
- [x] `ruff check .` and `ruff format --check .` pass locally and in CI.
- [x] Every change reaches `main` through a pull request with green CI.
- [x] This spec and `DECISIONS.md` are on `main`.

## P1 Engine core

**Goal:** a window where dots move smoothly at any frame rate, driven by a pure `step()`.

### Coordinates

- Units are metres and seconds.
- The origin (0, 0) is the centre of the defended goal line.
- x runs across the pitch from −34 m to +34 m; y runs up the pitch from 0 m to 35 m.
- The area covers the full pitch width (68 m) from the goal line to two thirds of the way
  to halfway (35 m on a 105 × 68 m pitch).
- The goal posts stand at x = −3.66 m and x = +3.66 m.

### Types

All types are frozen dataclasses: once made, they cannot be changed. Collections inside
them are tuples, never lists.

| Type | Fields | Purpose |
|---|---|---|
| `Vec2` | `x`, `y` | A 2D vector. Supports `+`, `−`, scaling by a number, `dot`, `length`, `normalized`, and `clamped(max_length)`. |
| `Body` | `pos: Vec2`, `vel: Vec2`, `radius` | Anything that moves: the ball and the two players. |
| `State` | `tick`, `ball`, `attacker`, `defender` | Everything that changes during play. `tick` counts updates since the start; it is the simulation's only clock. |
| `Config` | pitch width and depth, goal width, `dt`, player max speed, player radius, ball radius | Everything that stays fixed for a whole episode. |
| `Intent` | `move: Vec2` | What a player wants to do. `move` is a direction and a share of max speed, with length from 0 to 1. |
| `Intents` | `attacker: Intent`, `defender: Intent` | One intent per player for one update. |

P1 config values:

| Setting | Value |
|---|---|
| Pitch width | 68 m |
| Pitch depth | 35 m |
| Goal width | 7.32 m |
| `dt` | 1/60 s |
| Player max speed | 8 m/s |
| Player radius | 0.4 m |
| Ball radius | 0.11 m |

### `step()`

```
step(state, intents, rng, config) -> (new_state, events)
```

- `dt` is read from `config.dt`; it has no other home.
- Each player's velocity becomes `intent.move.clamped(1) × max speed`. The change is
  instant in P1; P2 replaces it with acceleration.
- Every body's position moves by `vel × dt`. The ball keeps its velocity.
- `tick` goes up by 1.
- `events` is always an empty tuple in P1.
- `step()` returns a new `State` and never changes the one it was given.
- `rng` is a `numpy.random.Generator`. P1 does not use it, but it is part of the
  signature so callers never change. numpy becomes the first dependency of `sim/`.

`state_hash(state)` returns a short hex fingerprint of every field's exact value. Two
states have the same hash only if every field matches.

### Real-time loop (`app/`)

- The loop keeps an accumulator of real time not yet simulated.
- Each frame adds the frame's real duration, clamped to at most 0.25 s, then runs
  `step()` once for every whole `dt` in the accumulator, keeping the remainder.
- After stepping, it draws the world between the previous and current state, at
  `alpha = remainder / dt` (interpolation).
- The accumulator logic is a plain function with no pygame and no real clock, so tests
  can feed it made-up frame times.

### Drawing (`app/`)

- `world_to_screen(point)` converts metres to pixels: scale so the whole area fits the
  window with a margin, and flip y so up the pitch is up the screen.
- Each frame: clear, then draw back to front: pitch lines, goal, players, ball.
- Drawing only reads states; it never changes them.
- F3 toggles an overlay showing the tick, frames per second and the state hash.

### Rules added in this phase

- State and config hold tuples, never lists.
- An intent's length is capped at 1 in one place, `step()`, so diagonal input can never
  exceed max speed.

### Done when

- [x] One `step()` moves a body by exactly `vel × dt` and adds 1 to `tick`.
- [x] The state given to `step()` is unchanged afterwards.
- [x] The same state, intents and seed give an equal new state and an equal hash.
- [x] A diagonal intent such as (1, 1) never produces a speed above max speed.
- [x] 10 s of made-up frames, including slow 0.1 s frames, produce exactly 600 steps.
- [x] A single 2 s frame is counted as 0.25 s.
- [x] `world_to_screen` maps known points to known pixels, including the y flip.
- [x] No module in `sim/` imports pygame.
- [x] By eye: a moving dot looks smooth when drawing is slowed on purpose. (With
  `--slow`, frames are visibly skipped but the ball crosses at the same speed.)

### Not in P1

- Acceleration, collisions, goal detection and the first event type (P2).
- Player attributes beyond max speed (added in the phase that uses each one).
- Stamina (a candidate for a later phase; it would live in the state).
