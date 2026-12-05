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

## P2 Physics

**Goal:** bodies move like bodies. Players speed up and brake, the ball rolls to a stop,
things bump into each other, a fast ball never passes through anything, and a goal is
detected and reported as the first event.

### Config added in this phase

| Setting | Value | Meaning |
|---|---|---|
| Player acceleration | 7 m/s² | Most speed a player gains per second |
| Player braking | 12 m/s² | Most speed a player loses per second when slowing, stopping or turning back |
| Ball rolling friction | 1 m/s² | Speed the grass takes off every second, at any speed |
| Ball air drag | 0.015 per m | Speed the air takes off per second is `drag × speed²` (about 9 m/s² at 25 m/s, 0.4 m/s² at 5 m/s) |
| Bounciness, player ↔ player | 0 | 0 = no bounce, 1 = perfect bounce |
| Bounciness, player ↔ post | 0 | |
| Bounciness, ball off a player | 0.5 | |
| Bounciness, ball off a post | 0.7 | |
| Post radius | 0.06 m | Moves from the drawing code to the config, because the physics now needs it |

All values are starting points, tuned by feel once the game is playable (P4).

### Events

| Type | Fields | When |
|---|---|---|
| `Goal` | `tick` | The ball scores. `tick` is the new state's tick. |

### `step()` in P2, in order

1. **Players' velocities move toward the wish.** Target = `intent.move.clamped(1) × max
   speed`. The velocity changes by at most `rate × dt` per step, in the direction of the
   target. The rate is braking when the target's part along the current velocity is
   smaller than the current speed (slowing, stopping or turning back), and acceleration
   otherwise. The velocity never passes the target.
2. **The ball slows down.** Its speed drops by `(friction + drag × speed²) × dt`, keeping
   its direction. If that is more than the speed it has, the ball stops at exactly 0; it
   never rolls backwards.
3. **Players move** by `vel × dt`.
4. **The ball moves along its whole path (swept).** Its straight path for the step is
   tested against every post and both players (using motion relative to each player).
   At the first touch, the ball is placed at the touching point, bounces, and travels
   the rest of the step in its new direction. At most 4 bounces per step.
5. **Remaining contacts are gathered, then resolved:** player ↔ player and player ↔ post.
   Overlapping bodies are pushed apart along the line between their centres (two players
   each move half the overlap; posts never move), then the part of their velocity that
   still points into each other is removed.
6. **Players are kept inside the area.** A player's whole body stays within x = −34 to
   +34 m and y = 0 to 35 m; the part of the velocity pointing out is removed. The ball is
   not kept in: it may leave, and nothing happens yet when it does.
7. **Goal check.** Each straight piece of the ball's path this step is checked: if it
   crosses `y = −ball radius` going into the goal, at a point between the posts' inner
   edges (|x| < 3.66 − 0.06 m), the whole ball is over the line, and a `Goal` event is
   returned.
8. `tick` goes up by 1.

### Bounce rules

- **Ball off a player:** a player weighs about 170 times more than the ball, so the player
  is not affected. Using the line from the player's centre to the ball's centre, the
  ball's speed toward the player (relative to the player's own motion) is reversed and
  scaled by the bounciness. A 10 m/s ball off a standing player comes back at 5 m/s; a
  player running at 6 m/s into a still ball knocks it ahead at 9 m/s.
- **Ball off a post:** the same, with a post that never moves.
- **Player ↔ player, player ↔ post:** no bounce; they stop pushing into each other.

### Rules added in this phase

- Only the ball is swept. Players move at most `max speed × dt` = 0.13 m per step, far less
  than the smallest thing they can hit (a post: 2 × (0.4 + 0.06) = 0.92 m across), so they
  cannot pass through anything unseen. A test enforces this, so a change to speeds or
  sizes that breaks it fails.
- A goal is the ball's path crossing the line, never the ball overlapping the goal, so it
  fires exactly once and a ball coming from behind the goal never counts.

### Done when

- [x] From standing, a full wish reaches 8 m/s in about 1.14 s and never goes above it.
- [x] From 8 m/s, a zero wish stops the player in about 0.67 s, without going backwards.
- [x] A rolling ball with no contacts slows every step, stops at exactly 0 and never rolls
  backwards.
- [x] A fast ball loses more speed per second than a slow one.
- [x] Two players never end a step overlapping.
- [x] A 10 m/s ball off a standing player comes back at 5 m/s.
- [x] A 40 m/s ball aimed at a post or a player always bounces (no tunnelling).
- [x] A test checks that players move too little per step to pass through anything.
- [x] Players never leave the area; the ball can.
- [x] A ball crossing the line between the posts gives exactly one `Goal` event; a ball
  crossing wide, or coming in from behind the goal, gives none.
- [x] The same state, intents and seed still give an equal new state and hash.
- [x] By eye: in the demo the ball rolls to a stop, bounces off players and posts, and
  resets after a goal or when it leaves the area.

### Not in P2

- Net physics: the goal's sides and back stopping the ball (later; until then a goal ends
  the play).
- Kicks and touches chosen by a player (in P2 the ball moves only by being bumped).
- The OUT event (against the last player to touch the ball), fouls and episode rules.
- The edge "free brake": a player running into an edge stops in one step, much faster
  than braking (about 0.67 s from full speed), which a trained agent could exploit. To
  fix in the rules phase, for example with a run-off strip past the lines where players
  must brake normally, or by ending the episode when a player leaves the area.
