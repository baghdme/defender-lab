# Defender Lab spec

A top-down 2D football game on a custom Python engine, with a 1v1 defender trained by
reinforcement learning. A designer changes the defender's style with sliders, without
retraining, and a suite of test scenarios measures that the sliders work.

Each phase gets its own section here **before** work on it starts: goal, interfaces,
invariants it adds, and "done when" checks that can be tested.

## Global invariants

These hold in every phase.

- `sim/` never imports pygame. A test enforces it.
- `step(state, intents, rng, dt) -> (state, events)` is the only place the world changes.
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
- [ ] This spec and `DECISIONS.md` are on `main`.

## P1 Engine core

To be written before P1 starts.
