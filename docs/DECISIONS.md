# Decisions

Each decision, when it was made, and why. A decision changes only by adding a new entry
that replaces it, so the reasoning stays on record.

## Project

| Date | Decision | Why |
|---|---|---|
| 2026-12-05 | Build a 1v1 **defender**, not a goalkeeper | A goalkeeper is close to existing published work. A defender with style sliders has less prior work behind it. It is harder (dribbling, tackling, an opponent, reward design), accepted knowingly. |
| 2026-12-05 | **One engine for one game**, 2D, minimal | Depth over breadth. No sound, menus, ECS, scrolling camera or 3D. |
| 2026-12-05 | **Python** for the engine and the game | The RL tools (Gymnasium, Stable-Baselines3, PyTorch) are Python, so there is no language bridge to debug. |
| 2026-12-05 | **pygame**, only inside `app/` | Simple drawing. Keeping it out of `sim/` lets the simulation run headless. |
| 2026-12-05 | **Hand-rolled physics**, no physics library | Few bodies. Owning the physics keeps `step()` pure and replays exact. |
| 2026-12-05 | Build order: engine, playable game, RL defender **without** sliders, then sliders, then tests | Training without sliders first keeps debugging possible. |
| 2026-12-05 | **Scripted attacker first**; RL attacker and self-play later | Training both sides from the start makes failures impossible to attribute. |
| 2026-12-05 | **Style = reward, skill = body limits** (reaction delay, speed, tackle accuracy) | A weak defender should try hard and fail like a human. Lowering rewards makes it look broken, not weak. |
| 2026-12-05 | Optional later **C++ port** running the trained model through ONNX | Matches the industry pattern of a C++ engine with Python training. |

## Engine design

| Date | Decision | Why |
|---|---|---|
| 2026-12-05 | Vectors are a small frozen **`Vec2` class**, not tuples or numpy arrays | Tuples have no vector maths (`+` joins them), so every formula is written twice per axis. numpy is slower than plain floats for two numbers and can be changed in place by accident. `Vec2` reads like the maths and cannot be changed. numpy is used only at the RL boundary. |
| 2026-12-05 | **Frozen state**: `step()` returns a new `State` and never changes the old one | Interpolation, replays and before/after tests need the previous state to stay as it was. With mutable state, `prev = state` is the same object, so those break without any error. Frozen objects make that bug impossible. |
| 2026-12-05 | **State holds what changes during play; `Config` holds what stays fixed** | The state is copied every update, saved in replays and hashed, so it stays small. Tuning lives in one place. |
| 2026-12-05 | **`Intent` is a wish** (direction and share of max speed, length 0 to 1); the body turns it into velocity | Every controller sends the same `Intent`, so `step()` never knows who is playing. Different bodies answer the same wish differently, which is how skill is modelled as body limits. Capping the length at 1 stops diagonal input from being faster. |
| 2026-12-05 | **Events are returned** from `step()`; empty in P1, first event type (GOAL) in P2 | The game, RL training, tests and replays each react to the same event differently. The return shape is fixed now so callers never change. |
| 2026-12-05 | **`step()` takes the config, and `dt` lives in it**: `step(state, intents, rng, config)` replaces `step(state, intents, rng, dt)` | `step()` needs fixed rules such as max speed, so the config must be an input. With a fixed timestep, `dt` is one of those rules; keeping it only in the config means it cannot disagree with a second copy. |
| 2026-12-05 | **Player attributes** (acceleration, accuracy and so on) are added to the config only in the phase that uses them | An attribute nothing reads cannot be tested. |
| 2026-12-05 | **Stamina** is a candidate for a later phase; current stamina would live in the state, its rules in the config | It changes during play. It may also stop the RL agent from over-moving, a known problem with agents that have unlimited stamina. |

## Physics

| Date | Decision | Why |
|---|---|---|
| 2026-12-05 | Players **accelerate toward the wish**, with **separate acceleration (7 m/s²) and braking (12 m/s²)** | A 1v1 is a contest of turning: the time a defender needs to stop and turn is the gap an attacker uses. One shared rate makes either starts too explosive or stops too slow (4.6 m of sliding at 7 m/s²). Real players brake harder than they accelerate. |
| 2026-12-05 | **Semi-implicit Euler**: each step changes the velocity first, then moves by the new velocity × dt | The game-physics standard (Box2D, PhysX, Bullet): stable, and fits collision solving, which corrects velocities before moving. Braking from 8 m/s stops 2.60 m away against the formula's 2.67 m (half a step's travel, about 7 cm); accepted, and pinned by a test. Stop time matches the formula exactly. |
| 2026-12-05 | The ball slows by **rolling friction and air drag together** | Friction alone barely slows a hard shot; drag alone never stops a slow ball. Together, soft touches roll a few metres and stop, and hard shots lose pace. Fixed before RL training, because a trained defender learns this physics. |
| 2026-12-05 | **Edges are real lines**: players are stopped at them, the ball may leave | Walls would teach the RL defender tricks, such as letting the ball bounce back, that only work with walls. |
| 2026-12-05 | **Only the ball is swept** (its whole path is checked each step); players use the simple overlap check | Something can pass through an object unseen only if it moves further in one step than the object's width. A 35 m/s ball moves 0.58 m past a 0.34 m post zone; a player moves at most 0.13 m against at least 0.92 m. A test enforces the player side. Sweeping is exact at any speed and cheaper than sub-steps, which matters for training. |
| 2026-12-05 | **A goal is the ball's path crossing the line**, whole ball over, between the posts; first event `Goal(tick)` | Fires exactly once with no extra memory, and a ball entering from behind the goal never counts. |
| 2026-12-05 | **Net physics later** | After a goal the play ends, so what the ball does in the net does not affect the game yet. |

## Ball play

| Date | Decision | Why |
|---|---|---|
| 2026-12-06 | **Dribbling by touches**: the ball rolls free and is pushed ahead whenever it comes back within reach, 30% faster than the run | Real dribbling is touch, run, touch. Between touches the ball is free, so the defender has honest windows, and running faster opens bigger ones. A sticky ball would leave only a tackle roll; pure bumping cannot be controlled. |
| 2026-12-06 | **Small seeded randomness on touches** (about 3° and 8%) | Real touches are imperfect, and the RL defender must read the ball instead of memorising a fixed rhythm. Attacker skill becomes the size of the error. Seeded, so replays still match. |
| 2026-12-06 | **Tackle chance from distance and angle; a miss costs 0.6 s at 30% speed** | Always-successful tackles make defending trivial. The cost of a miss is what makes diving in a decision, which the style sliders will trade off. Attacker skill and ball state may join the chance later. |
| 2026-12-06 | **Shot error grows with power and pressure** (4° base, +3° at full power, up to +5° within 2 m) | There is no goalkeeper, so perfect shots would score from anywhere. Pressure gives the defender a reason to close shooters down. Body shape may be added later. |
| 2026-12-06 | **Dribble assist; touches 15% faster than the run** (replaces 30%); a dribbler wins back their own loose ball like any other | Measured while building T3.1: with 30% touches and a player who only runs where they wish, the attacker lost the ball in 20 of 20 seeded sprint curves. Touch errors drift the ball sideways and nobody steered back to it, and a heavy touch made it loose for good. With the body running to the ball, loose balls winnable again, and 15% touches, the attacker keeps the ball at a full sprint straight or round a gentle bend (40 of 40 seeded runs); round a tight bend at full sprint it often loses control (11 of 40 still had it at the end), which is accepted as realistic. (An earlier draft said 19 of 20; that counted runs where the ball stayed within 6 m, not runs that kept possession.) `move` now says where to take the ball, so every controller stays simple. |
| 2026-12-06 | **Possession in the state**, gained within reach under 12 m/s relative, kept within 2.5 m, closer player wins | Touches, shots, tackles and later "ball won" all need to know whose ball it is. Hard shots still bounce off as blocks. Imperfect first touch may be added later. |

## Playable game

| Date | Decision | Why |
|---|---|---|
| 2026-12-06 | **Keyboard: arrows/WASD, Shift to jockey at half speed, Space to tackle once per press** | Defending is mostly jockeying; two speeds let a person stay balanced or close down. One press, one tackle, even across frames that run several steps. A gamepad may come later. |
| 2026-12-06 | **Scripted attacker with seeded moves that react to the defender's distance** | Fixed paths would be memorised; a fully reactive AI is more work and the plan already has an RL attacker for later. Four moves with random side, sharpness and trigger give many different, honest duels. Its own generator keeps its choices independent of who defends. |
| 2026-12-06 | **Seeded starts inside fair ranges** (about 30 m out, defender goal-side 8 to 12 m away) | Fixed starts would be memorised; fully random ones produce free goals and free tackles that teach nothing. |
| 2026-12-06 | **An attack ends at once when the ball is won**; out off the defender is neutral; the time limit is a defender win | A clean, readable result for a person and a sharp signal for RL. Play-on until a clearance is kept for later. Holding an attacker up is good defending. |
| 2026-12-06 | **Time limit 20 s for playing, 12 s for training** | Real attacks take 2 to 6 s. A longer limit is friendlier when playing; a shorter one wastes less simulation on rare stalls. One config setting. |
| 2026-12-06 | **2 m run-off strip for players** | Stopping instantly at the edge was faster than braking, a free brake an agent could exploit. Real pitches have room past the lines. |
| 2026-12-06 | **Rules in `sim/`, score and flow in `app/`; sessions of 20 attacks** | People and the RL defender are judged by exactly the same rules. A fixed session gives a score to compare against the trained defender. |
| 2026-12-07 | **A wide shot counts for the defender only if contested** (within 2 m of the shooter or in the line to goal); otherwise a missed chance, nobody wins | Mohamad: beaten, then the attacker missed an open net, and it was scored as defended. Rewarding that would teach the RL defender that being beaten is fine. Counting every wide shot as nobody's would ignore forcing a bad shot. Scoring by shot quality (expected goals) is kept for the RL rewards (P6). |
| 2026-12-07 | **A touch is a push of limited strength (4 m/s) with a 5% heavy-touch chance in sharp turns; the dribbler sprints to catch a ball out of reach** (replaces: tight sprint turns lose the ball often) | The attacker lost the ball on its own about once per attack, which looked like weak shots. Root causes found by measurement: full-strength touches in any direction, and slowing down while the ball was out of reach. Mohamad wanted tight sprint turns to still lose the ball very rarely: a fixed limit was a knife-edge (7 m/s: almost never, 7.5 m/s: often), so a 5% heavy-touch chance does it instead, one readable number that can become attacker skill later. |
| 2026-12-07 | **Out off the defender is a defender win** (replaces neutral) | Mohamad: in a 1v1 with no keeper the defender is the last line, so putting the ball out stops the attack. Counting a corner (over the goal line) as neutral is kept for later. |
| 2026-12-06 | **Tackles have three outcomes: won, poked loose, missed**; a poked ball cannot be trapped for 0.3 s | Playing it, the tackle felt like it never touched the ball: a miss left the ball alone and only the bodies collided. Real tackles often just knock the ball away. Poking it loose costs no recovery, and the short scramble makes it a real race instead of an instant trap. The win chance is unchanged. |

## Headless, replays and M1

| Date | Decision | Why |
|---|---|---|
| 2026-12-07 | **A headless runner with three named defender bots** (stands, jockeys, presses), same summary as the game | Testing defenders at scale was done with throwaway scripts all through P4; the runner is also the base of the training loop, and the bots are a first step to the P6 baseline. |
| 2026-12-07 | **No speed optimisation** | Measured about 12,000 steps per second on one core; a few million training steps take minutes on 8 cores, and the network will cost more than the simulation. Plain `sim/` stays readable. |
| 2026-12-07 | **Replays record both players' intents and a hash per attack**, automatically, with a viewer | Lets a strange moment be watched exactly instead of guessed from a log; checks determinism over whole games; recording the attacker too keeps replays valid when its script changes; clips for showing are rendered from them; human games may later help the RL defender (imitation). |
| 2026-12-07 | **Animated players before M1** (drawing only) | Dots do not read as football in a clip; a visible tackle pose helps players and viewers. |
| 2026-12-07 | **M1 shows a short README GIF plus a 60 s video**, rendered from replays; the repo stays private until M2 | A 60 s GIF is too large to load well; the first public version should already show the trained, controllable defender. |
| 2026-12-07 | **Clips are played by bots and picked by a highlight finder**, not recorded from human play: a `blends` bot (jockeys, presses within 3 m) defends, attacks are labelled from their events | Thousands of attacks in a minute to choose from, and every clip re-renders from a seed and an attack number (for example after a redesign). `blends` is also the strongest bot (79% defended), a higher bar for the RL defender. |
| 2026-12-07 | **Clip camera frames the ball and both players**, caption at the top; GIF at 15 fps with one shared palette; MP4 at imageio quality 5 | A fixed or single-point camera lost players off-screen; at the bottom the caption hid the net. A palette per frame turned the small players grey and doubled the size. Quality 5 looks the same as 8 for flat colours: 2 MB instead of 17.5 MB for 60 s. |

## Tooling and workflow

| Date | Decision | Why |
|---|---|---|
| 2026-12-05 | **Python 3.13** in a **venv** | 3.13 is the newest version the RL libraries reliably support. A venv isolates libraries; Docker would add a VM, block the game window on Windows and slow the sim. |
| 2026-12-05 | **ruff pinned** to an exact version; pytest with a minimum version | New ruff versions add rules; pinning keeps local and CI checks identical. |
| 2026-12-05 | **LF line endings** for every file (`.gitattributes`) | Development is on Windows, CI is on Linux. |
| 2026-12-05 | **GitHub Actions** for CI, not Jenkins | Free, nothing to host, configured by one file in the repo, results visible on every PR. |
| 2026-12-05 | **GitHub Flow**: short-lived branches named `feat/`, `fix/`, `docs/`, `chore/` plus the task ID, merged to `main` by **squash** through a PR with green CI | `main` always passes, and each commit on `main` is one task from the plan. git-flow's extra branches are overhead for one developer. |
| 2026-12-05 | **Private repo**, made public later | Branch protection is not enforced on a free private repo, so the PR rule holds by discipline until then. |
| 2026-12-05 | Train on **CPU** first; rent many-core CPU machines if needed, not GPUs | The policy network is small, so the simulation is the bottleneck, and it runs on the CPU. Parallel environments scale with cores. |
