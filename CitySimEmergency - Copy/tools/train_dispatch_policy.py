from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from emergency_sim.app import main as run_simulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the experimental learned ambulance-control policies over multiple headless episodes."
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of headless training episodes to run.")
    parser.add_argument("--steps", type=int, default=900, help="Simulation steps per episode.")
    parser.add_argument("--seed", type=int, default=11, help="Base seed for the first episode. Each episode increments it.")
    parser.add_argument(
        "--extensions-config",
        default="experimental_features.json",
        help="Experimental config with RL enabled.",
    )
    parser.add_argument(
        "--metrics-dir",
        default="training_metrics",
        help="Directory for per-episode metrics output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root_dir = ROOT_DIR
    metrics_dir = (root_dir / args.metrics_dir).resolve()
    metrics_dir.mkdir(parents=True, exist_ok=True)

    for episode in range(args.episodes):
        episode_seed = args.seed + episode
        metrics_path = metrics_dir / f"episode_{episode + 1:02d}.json"
        print(
            f"Running training episode {episode + 1}/{args.episodes} "
            f"with seed={episode_seed} steps={args.steps}"
        )
        run_simulation(
            [
                "--nogui",
                "--steps",
                str(args.steps),
                "--seed",
                str(episode_seed),
                "--metrics-out",
                str(metrics_path),
                "--extensions-config",
                args.extensions_config,
            ]
        )
    print("Completed learned ambulance-policy training episodes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
