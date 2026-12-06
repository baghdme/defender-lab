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

## P3 Ball play

**Goal:** football happens. The attacker dribbles with small, imperfect touches; the
defender tackles with a chance that depends on distance and angle and pays for a miss;
the attacker can shoot; and the game always knows whose ball it is.

### Config added in this phase

| Setting | Value | Meaning |
|---|---|---|
| Reach | 0.7 m | Ball centre within this distance of a player's centre is at their feet |
| Touch speed factor | 1.15 | A dribble touch sends the ball 15% faster than the player is running |
| Touch max change | 4 m/s | The most one touch can change the ball's velocity away from the player's own. Added in P4. |
| Heavy touch chance | 5% | When a touch asks for more than that (a sharp turn at speed), the chance it comes out heavy: the full change at once. Added in P4. |
| Touch direction error | 3° | Typical (standard deviation) direction error of a touch |
| Touch strength error | 8% | Typical strength error of a touch |
| Tackle reach | 1.2 m | Ball further than this from the defender: the tackle always misses |
| Tackle sure distance | 0.5 m | Ball this close or closer: the distance does not lower the chance |
| Tackle best chance | 85% | Chance from the front at the sure distance |
| Tackle angle factors | front 1.0, side 0.6, behind 0.3 | Multiply the chance by where the defender is relative to the attacker's running direction |
| Recovery time | 0.6 s | After a missed tackle |
| Recovery speed factor | 0.3 | Share of max speed while recovering |
| Loose share | 0.5 | Of the chance a tackle does not win, the share that still pokes the ball loose (× distance factor). Added in P4. |
| Loose speed | 5 m/s | Speed of a ball poked loose, sideways to the line between the players (± 15°). Added in P4. |
| Scramble time | 0.3 s | After a ball is poked loose, nobody can trap it for this long. Added in P4. |
| Shot speed | 15 to 30 m/s | Power 0 to 1 maps linearly onto this range |
| Shot error, base | 4° | Typical direction error of any shot |
| Shot error, power | +3° | Added at full power, in proportion to power |
| Shot error, pressure | up to +5° | Added when the defender is within 2 m, growing linearly from 0 at 2 m to 5° at 0 m |
| Control speed limit | 12 m/s | A loose ball faster than this, relative to the player, cannot be controlled; it just bounces |
| Keep range | 2.5 m | A player keeps possession while the ball stays within this distance |

All values are starting points, tuned by feel once the game is playable (P4).

### Types changed or added

| Type | Change |
|---|---|
| `Intent` | Adds `tackle: bool` (default false) and `shoot: Shoot or None` (default none). Only the defender's `tackle` and the attacker's `shoot` are read. |
| `Shoot` | New. `target: Vec2` (the point aimed at) and `power` (0 to 1). |
| `State` | Adds `possession` ("attacker", "defender" or none) and `recovery` (updates left of the defender's recovery, 0 when not recovering). The state hash covers both. |
| `Shot` | New event. `tick`, and since P4 `contested`: the defender within 2 m of the shooter, or within 2 m of the line from the ball to the middle of the goal and between them. |
| `Tackle` | New event. `tick`, `outcome` ("won", "loose" or "missed"; until P4 a yes/no `success`), and the `win_chance` and `loose_chance` it had. |

The random generator is used here for the first time. It is only ever read inside
`step()`, in the fixed order below, so the same seed and inputs always give the same game.

### `step()` in P3, in order

1. **Players' velocities move toward the wish**, as in P2. While the defender is
   recovering, their max speed is 30% of normal. **Dribble assist:** the player in
   possession runs toward the ball instead: at full speed while the ball is beyond
   reach, at the length of their wish × max speed once it is within reach (the
   catch-up was added in P4). The direction and length of `move` say where and how fast
   their touches send the ball.
2. **Tackle.** If the defender wishes to tackle, is not recovering, and the attacker has
   the ball:
   - Ball further than the tackle reach: a miss, without a roll.
   - Otherwise the chance is `best chance × distance factor × angle factor`. The distance
     factor is 1 up to 0.5 m and falls linearly to 0 at 1.2 m (ball centre to defender
     centre). The angle is between the attacker's running direction and the line from
     the attacker to the defender: within 45° is front, beyond 135° is behind, between
     is side; a standing attacker counts as front. One even random number from 0 to 1
     is drawn; below the chance is a success (won).
   - **Poked loose (added in P4):** below `win chance + loose chance`, where
     `loose chance = 0.5 × (1 − win chance) × distance factor`. Possession becomes none,
     the ball squirts sideways to the line from attacker to defender (random side,
     turned by up to 15°) at 5 m/s, nobody can trap it for 0.3 s, and the defender does
     not recover: they touched the ball. Without the 0.3 s, a ball poked loose within
     reach of both players would simply be trapped on the next step.
   - **Success:** possession becomes none and the ball is poked toward the defender at
     6 m/s relative to the defender (so a defender running in meets it at 6 m/s, slow
     enough to control), from where the defender usually controls it.
   - **Miss:** the ball is untouched and the defender recovers for 0.6 s.
   - A `Tackle` event is returned either way. A tackle wish at any other time is ignored.
3. **Shot.** If the attacker wishes to shoot, has the ball and it is within reach: the
   ball leaves at `15 + 15 × power` m/s toward the target, turned by
   `bell-curve number × (4° + 3° × power + pressure)`. Possession becomes none and a
   `Shot` event is returned.
4. **Dribble touch.** If a player has the ball, it is within reach, they wish to move,
   and the ball is not moving away from them along the line from player to ball: the
   planned ball velocity is the wish direction turned by `bell-curve number × 3°`, at
   1.15 × (1 + bell-curve number × 8%) × the player's speed (or the wished speed, if
   lower). **Since P4 a touch is a push of limited strength:** the ball gets the
   player's velocity plus the difference to the planned velocity, capped at 4 m/s.
   Running straight the ball still leaves 15% faster than the player; in a sharp turn at
   speed it comes round over several touches. When the cap would apply, one even number
   is drawn: with 5% chance the touch is heavy and nothing is capped, which usually
   loses the ball.
5. **The ball slows down**, as in P2.
6. **Players move**, as in P2.
7. **The ball travels its whole path**, as in P2, except that the player in possession is
   not an obstacle (their touches replace the bounce), and neither is a player who can
   control the loose ball as this update starts (they collect it instead of bouncing
   it). A ball too fast to control still bounces off as a block.
8. **Remaining contacts are gathered, then resolved**, as in P2, skipping the ball and
   the players from step 7.
9. **Possession.**
   - Nobody has it: each player with the ball within reach, moving slower than
     12 m/s relative to them and not moving away from them, can control it. (So a
     rebound off a player is never controlled, while a dribbler catching up with a heavy
     touch is.) The closer one gets it; an exact tie is
     settled by one even random number. Whoever gains it stops the ball at their feet
     (the ball takes their velocity), as a first touch kills the ball; otherwise a
     standing player would "control" a rolling ball that then rolls straight over them.
   - Someone has it: they lose it if the ball is more than 2.5 m away or has left the
     area.
10. **Goal check**, as in P2.
11. The defender's recovery counts down by 1; `tick` goes up by 1.

Events come back in the order they happened: `Tackle`, then `Shot`, then `Goal`.

### Rules added in this phase

- Random numbers come only from the `rng` passed to `step()`, read in the order above.
- Only the player in possession gets touches and can shoot. Touches and running to the
  ball are automatic (dribble assist), so the attacker's wish to move is all a dribble
  needs: it says where to take the ball and how fast.
- A heavy touch can leave the ball loose for a moment; the dribbler wins it back by
  catching up, under the same control rule as any loose ball.
- A missed tackle always costs recovery: diving in is a real decision. A tackle that
  only pokes the ball loose does not.

### Done when

- [x] Dribbling at full speed for 10 s (straight, then a gentle bend), the attacker is
  in control at the end in at least 95% of seeded runs.
- [x] Sprinting through a tight bend usually keeps the ball but sometimes loses it to a
  heavy touch (about 1 run in 10): speed costs control. (Until P4: lost often; with
  every touch at full strength the attacker lost the ball about once per attack.)
- [x] Running at 8 m/s keeps the ball further ahead, on average, than running at 4 m/s.
- [x] Over 10,000 touches the measured direction and strength errors match 3° and 8%.
- [x] Measured tackle success at several distances and angles matches the formula within
  2 percentage points (since P4: both the won and the poked-loose rates).
- [x] A tackle beyond reach always misses. A miss gives 0.6 s at 30% speed with no new
  tackle; a success leaves the ball loose.
- [x] Shot speed matches power, the measured shot error matches calm and pressure, a
  `Shot` event fires once, and there is no shot without the ball at the feet.
- [x] A ball under 12 m/s is controlled; a faster one bounces without control.
  Possession is kept within 2.5 m and lost beyond; the closer player wins a loose ball.
- [x] The same seed and inputs give the same game; a different seed gives different
  touches.
- [x] By eye: in the demo the attacker dribbles, tackles win and miss, shots go in and
  wide.

### Not in P3

To consider later:

- Tackle chance also depending on attacker skill, and on whether the ball is between
  touches or at the feet.
- Shot accuracy depending on body shape: shooting away from the running direction is
  less accurate.
- Imperfect first touch: controlling a fast ball can fail.
- Body bumps on a ball someone else has: a player running into it, or a ball carried
  into an opponent at sprint speed, sends it off hard (P2 bounce rule, around 16 m/s).
  Found in the T3.2 demo after a won tackle; the rules (P4) end an attack once the
  ball is won, so it does not affect play yet.

Not planned yet: defender clearances, passing, fouls.

## P4 Playable game

**Goal:** a person can play. They defend with the keyboard against a scripted attacker
that tries varied moves, the rules decide each attack, and a session of 20 attacks is
scored.

### Keyboard defender (`app/`)

| Key | Does |
|---|---|
| Arrows or WASD | Move in 8 directions at full speed (diagonals capped as always) |
| Shift (held) | Jockey: half speed, to stay balanced in front of the attacker |
| Space | Tackle, once per press |
| P | Pause and resume |
| R | Restart the session |
| F3 | Debug overlay |
| Esc | Quit |

- A key press belongs to a frame, and a frame runs 0 or more steps. A Space press is
  given to exactly one step: the first one that runs after it. If a frame runs no
  steps, the press waits for the next. Holding Space never tackles again; it must be
  released and pressed.
- Keys only build an `Intent`, like every other controller; nothing in `sim/` changes
  for them.

### Scripted attacker (`sim/attacker.py`)

No pygame, so training (P6) can use it. It only sends an `Intent`; dribble assist and
touches do the rest. It has its own seeded random generator, made at the start of each
attack, so changing who defends never changes the attacker's dice rolls.

At the start of each attack it picks, by dice roll:

| Choice | Range |
|---|---|
| Move | straight, cut inside, go wide, stop and turn (equally likely) |
| Side | left or right |
| Trigger distance | 2.5 to 4 m from the defender |
| Details | how sharp the cut and how wide the run, within fixed ranges |

| Move | Behaviour |
|---|---|
| Straight | Dribbles at goal. |
| Cut inside | Dribbles at goal on a line a little toward its side; when the defender comes within the trigger distance, cuts sharply toward the middle for about 1 s, then goes at goal. |
| Go wide | Heads for a point out on its side; when the defender comes within the trigger distance, carries on round the outside, then turns in toward goal. |
| Stop and turn | Dribbles at goal; when the defender comes within the trigger distance, stops, turns back for about 1 s, then goes at goal again. |

**Shooting:** within 18 m of the middle of the goal, it shoots when the straight line to
the goal is clear of the defender or the defender is within 1.5 m; within 10 m it always
shoots. It aims at the corner further from the defender, at full power.

**Details found while building it (T4.2),** from 800 headless attacks:

- "At goal" means toward a point 6 m in front of the middle of the goal, and the
  cut-inside lane point is 8 m out. Aiming at the goal line itself let the ball, a metre
  or so ahead at a sprint, roll over the line before a shot.
- The attacker slows to 60% of top speed to cut or turn back, which makes the turn
  tighter.
- The wide run goes straight across the pitch and ends 26 m from the middle; stop and
  turn turns back mostly sideways (70°) for 0.7 s. Both keep the ball off the lines.
- A move that reaches its target without being triggered goes at goal from there.
- After winning the ball back it settles for 1 s (keeps dribbling) before the shooting
  rule applies, except within 10 m. Found by Mohamad: right after a poke the defender
  was always within 1.5 m, so it always shot at once.
- It only shoots when the goal looks at least 15° wide from the ball (the angle between
  the lines to the two posts), even within 10 m; from a tighter angle it keeps dribbling
  toward the middle. Found by Mohamad: from out wide near the goal line it shot at a
  goal that looked tiny.

**Ball control, measured (400 attacks each).** Mohamad saw "weak shots" that were the
attacker losing the ball on its own: about once per attack against a defender who
jockeys goal-side. Two causes: every touch had full strength in any direction, so a
sharp turn at a sprint sent the ball off where he could not follow; and he slowed down
for a move while the ball was still out of reach. Fixed with the limited-strength touch
and the catch-up above (P3 rules). Own losses per attack, before → after: jockeying
defender 1.07 → 0.32, still 0.72 → 0.10, pressing 0.50 → 0.13.

### How an attack starts

Seeded, inside these ranges, so every attack is a fair 1v1:

| | Where |
|---|---|
| Attacker and ball | x from −20 to +20 m, 28 to 32 m from the goal line; ball at the feet, possession attacker |
| Defender | goal-side: on the line from the attacker to the middle of the goal, 8 to 12 m from the attacker, then shifted up to 3 m sideways |
| Both | standing still; `tick` starts at 0 |

### How an attack ends (`sim/rules.py`)

| What happens | Result |
|---|---|
| Goal | attacker wins |
| Goal off the defender (last touch theirs) | attacker wins, shown as OWN GOAL and counted as conceded. Found by Mohamad: a poke bounced off him into his own goal. |
| Ball won: the defender gains possession | defender wins, at once |
| Ball goes out off the attacker (including a shot going wide) | defender wins, except: |
| Out off the attacker over any line, before anyone has played the ball since a shot the defender did not contest | nobody wins: a missed chance (MISSED). Found by Mohamad: beaten, then the attacker missed an open goal (wide; off a post and out over a touchline; once 2.5 s after the shot), and it counted as defended. A post does not end the shot's flight; a touch, control, tackle or bounce off a player does, and then the normal rules apply. |
| Ball goes out off the defender | defender wins: in a 1v1 with no keeper, putting it out stops the attack |
| Time limit reached | defender wins |

- **Out** is the ball's centre crossing a line of the area (not between the posts, which
  is a goal).
- **Last touch:** the state remembers who touched the ball last. A dribble touch, a
  shot, a won tackle (the defender), gaining control, and any bounce off a player count.
- **Time limit:** a config setting. 20 s for playing; training (P6) uses 12 s.
- The rules are plain code over the state and events, so a person and the RL defender
  are judged by exactly the same rules.

### Physics change: run-off strip

Players may go up to 2 m beyond each line of the area before they are stopped, so they
must brake normally near the lines instead of stopping instantly at them (the edge
"free brake" noted in P2). The ball is out the moment it crosses a line, as before.

### Types changed or added

| Type | Change |
|---|---|
| `State` | Adds `last_touch` ("attacker", "defender" or none). In the hash. |
| `BallWon` | New event. `tick`. |
| `Out` | New event. `tick` and `last_touch`. |
| `Timeout` | New event. `tick`. |
| `Outcome` | New. `winner` ("attacker", "defender" or "nobody") and `reason` ("goal", "own goal", "ball won", "out", "wide", "missed", "time"). `attack_outcome` reads all the events of the attack so far, so a wide ball can be judged by the shot before it. |

### Session (`app/`)

1. **Ready, 1 s:** the new positions are shown and nothing moves.
2. **Play** until the rules end the attack.
3. **Result, 1.5 s:** a gold banner (GOAL, BALL WON, WIDE, OUT or TIME).
4. Next attack. After 20, a summary: defended, conceded and missed chances, and how each was
   decided. Enter starts another 20.

On screen during play: attack number out of 20, defended, conceded, missed chances.

`python -m app.play` is the game. The P2 and P3 scenes stay as `python -m app.play --demo`.
Presses of Space during the ready and result pauses are dropped; only presses during
play tackle. `--seed N` picks the session seed (default 0); each attack is seeded from
the session seed and its number. Results are also written to the play log.

### Done when

- [x] One Space press gives exactly one tackle, whether its frame runs 0, 1 or 3 steps;
  holding Space does not tackle again.
- [x] Shift halves the defender's top speed.
- [x] Over 1,000 seeded attacks all four moves and both sides appear, and the same seed
  gives the same attack.
- [x] Every start is inside the ranges, with the defender goal-side.
- [x] Each ending gives the right winner, and bounces off players count as last touches.
- [x] Players can go up to 2 m past a line and no further; the ball is out at the line.
- [x] The time limit comes from the config.
- [x] A session counts 20 attacks and the summary adds up.
- [x] By eye: the attacker's moves look varied. (Mohamad: "stronger now but still beatable".)
- [x] By playing: a friend defends 20 attacks without help. The score is recorded.
  (Mohamad, 2026-12-07, latest rules: defended 10 of 20, conceded 6 (1 own goal), 4
  missed chances. A friend's session is still to come and will be added here.)

### Not in P4

To consider later:

- A gamepad (analog stick), alongside the keyboard.
- Playing as the attacker against the RL defender.
- Play on after the ball is won, until the defender clears it (needs a clearance action).
- Scoring missed shots by shot quality (expected goals) instead of contested or not:
  to consider with the RL defender's rewards (P6).
- Corners: out off the defender over the goal line (a corner in real football) counted
  as neutral instead of a defender win.
- Attacker difficulty levels (Easy / Normal / Hard): named sets of the attacker's skill
  numbers (heavy-touch chance, touch and shot errors, speed, trigger distance), after
  T4.3 so each level can be measured by the share of attacks defended. Also useful as a
  training curriculum for the RL defender.
- A real slide tackle as a second, riskier tackle: longer reach, the body slides, longer
  on the ground after a miss. To decide with the RL defender's actions (P6).

Planned before the M1 GIF: a visuals task replacing the dots with simple animated
top-down players (running legs, a slide pose on a tackle). Drawing only.

## P5 Headless, replays and M1

**Goal:** the game runs without a window for speed and testing at scale, every session
can be replayed exactly, the players look like footballers, and the project gets its
first showable version (M1).

### Headless runner (T5.1)

- `sim/bots.py` (no pygame): three defender bots that produce an `Intent`, as every
  controller does.
  - **stands:** does not move.
  - **jockeys:** stays goal-side, 2 m off the ball toward the middle of the goal, at
    half speed; never tackles.
  - **presses:** runs at the ball and tackles when it is within 0.6 m.
- `python -m tools.run --defender jockeys --attacks 1000 --seed 0 [--cores N]` plays the
  attacks with no window, using the same starts, attacker, rules and seeding as the game,
  and prints the session summary (defended, conceded, missed and how) and the steps per
  second. `--cores` spreads the attacks over processes; the summary does not change.
- No speed optimisation: about 12,000 steps per second on one core is enough (a few
  million training steps take minutes on 8 cores), and `sim/` stays plain.

### Record and replay (T5.2)

- Every game session is recorded automatically to `replays/` (git-ignored), one file per
  session named by date and time: the code version (git commit), the session seed, and
  for each attack both players' intents for every update (runs of repeated intents
  stored once), the result and the state hash at the end.
- Both players are recorded, so a replay depends only on the physics, not on the
  attacker's script.
- `python -m app.play --replay <file> [--attack N]` plays it in the window: Space pause,
  F fast-forward, N next attack, Esc quit. After each attack it shows "hash OK" or
  "MISMATCH"; if the file's code version differs from the current one it warns first.

### Animated players (TV.1)

Drawing only; the simulation does not change.

- A top-down footballer: body turned to the running direction, head, two legs that swing
  faster the faster he runs, kit colours (red attacker, blue defender), a shadow.
- A tackle shows a slide for about 0.3 s: the body leans toward the ball and the leg
  shoots out, holds, and pulls back, with the boot in the outcome colour (green won,
  yellow poked loose, red missed) and a small dust puff. A recovering defender shows a
  stumble in a darker kit.

### M1: first showable version

- A private tag `v0.1` with short release notes. The repo goes public later, at M2,
  when the trained defender exists.
- `tools/clip.py` renders clips from replays: a 15 to 20 s GIF at the top of the README
  (a dribble, a tackle, a goal) and a 60 s MP4 linked below it. A 60 s GIF would be too
  large to load well on GitHub.

### Done when

- [x] The README states the measured steps per second of the runner.
- [x] The same seed gives the same runner summary, and `--cores 4` gives the same summary
  as one core.
- [x] A recorded session (a bot defender with random tackle presses) replays with every
  attack's hash matching; a session file stays under 1 MB.
- [x] The replay viewer runs: pause, fast-forward, next attack, hash OK shown.
- [x] By eye: players read as footballers and a tackle is visible without F3. (Mohamad:
  "looks great", after the slide was made to animate.)
- [ ] `v0.1` is tagged; the README shows the GIF and links the video.

### Not in P5

- Speed optimisation of `sim/` (numpy or numba tricks): not needed at these speeds.
- Learning from recorded human games (imitation): to consider in P6.
- Polish after M1: a nicer ball, and a faint tackle-range ring (1.2 m) around the
  defender that lights up when the ball is inside it. In one session, 5 tackles were
  made from out of reach (0% chance).
