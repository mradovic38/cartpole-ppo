from __future__ import annotations

import argparse

from config import Config
from train import train

BASE_CONFIG = "configs/base.yaml"
ENV_CONFIGS = {
    "swingup": "configs/cartpole_swingup.yaml",
    "balance": "configs/cartpole_balance.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on a cartpole env (MJX).")
    parser.add_argument(
        "--env", choices=["swingup", "balance"], default="swingup",
        help="which environment config to load",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="resume from the latest checkpoint in the (scoped) checkpoint dir",
    )
    # Optional CLI overrides (None => keep the YAML value).
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--total-env-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--wandb-mode", type=str, default=None,
        choices=["online", "offline", "disabled"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    overrides: dict = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.total_env_steps is not None:
        overrides["total_env_steps"] = args.total_env_steps
    if args.learning_rate is not None:
        overrides["learning_rate"] = args.learning_rate
    if args.run_name is not None:
        overrides["run_name"] = args.run_name
    if args.wandb_mode is not None:
        overrides["wandb_mode"] = args.wandb_mode

    config = Config.from_yaml(BASE_CONFIG, ENV_CONFIGS[args.env], **overrides)
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
