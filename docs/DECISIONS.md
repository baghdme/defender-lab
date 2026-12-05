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
