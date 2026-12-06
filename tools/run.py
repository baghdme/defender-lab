"""Headless runner: play many attacks with a bot defending, as fast as possible.

    python -m tools.run --defender jockeys --attacks 1000 --seed 0 --cores 8

Prints the session summary (the same one the game shows) and the speed in simulation
steps per second. Attacks are split across processes with --cores and put back in
order, so the summary does not depend on the number of cores.
"""

import argparse
import time
from multiprocessing import Pool

from app.session import SessionScore
from sim.attack import AttackResult, play_attack
from sim.bots import BOTS
from sim.config import Config


def _play(job: tuple[str, int, int, Config]) -> AttackResult:
    """Play one attack; a top-level function so worker processes can run it."""
    defender, seed, number, config = job
    return play_attack(seed, number, BOTS[defender], config)


def run_attacks(
    defender: str, attacks: int, seed: int, cores: int, config: Config
) -> list[AttackResult]:
    """Play attacks 1 to `attacks` of the session with `seed`, in order.

    Args:
        defender: The bot's name: "stands", "jockeys" or "presses".
        attacks: How many attacks.
        seed: The session seed.
        cores: How many processes to use; 1 plays them in this process.
        config: The rules.
    """
    jobs = [(defender, seed, number, config) for number in range(1, attacks + 1)]
    if cores <= 1:
        return [_play(job) for job in jobs]
    with Pool(cores) as pool:
        return pool.map(_play, jobs, chunksize=max(1, attacks // (cores * 4)))


def summarise(results: list[AttackResult]) -> SessionScore:
    """The session score for a list of attack results."""
    score = SessionScore(attacks=len(results))
    for result in results:
        score.record(result.outcome)
    return score


def main() -> None:
    """Parse the command line, run the attacks and print the summary and the speed."""
    parser = argparse.ArgumentParser(description="Play many attacks headless with a bot.")
    parser.add_argument("--defender", choices=sorted(BOTS), default="jockeys")
    parser.add_argument("--attacks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cores", type=int, default=1)
    args = parser.parse_args()

    started = time.perf_counter()
    results = run_attacks(args.defender, args.attacks, args.seed, args.cores, Config())
    elapsed = time.perf_counter() - started

    score = summarise(results)
    steps = sum(result.steps for result in results)
    print(f"{args.defender}, {args.attacks} attacks, seed {args.seed}")
    for line in score.summary()[:4]:
        print(line)
    rate = steps / elapsed
    per_core = rate / max(1, args.cores)
    print(f"Speed: {rate:,.0f} steps/s on {args.cores} core(s), {per_core:,.0f} per core")


if __name__ == "__main__":
    main()
