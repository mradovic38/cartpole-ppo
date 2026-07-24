from __future__ import annotations

import argparse
import functools

import wandb
from dotenv import load_dotenv

from config import Config
from train import train

BASE_CONFIG = "configs/base.yaml"
ENV_CONFIGS = {
    "swingup": "configs/cartpole_swingup.yaml",
    "balance": "configs/cartpole_balance.yaml",
}
SEEDS = [1, 2, 3]


def _sweep_config(env_key: str) -> dict:
    """A grid sweep over the three seeds for one environment"""
    return {
        "name": f"cartpole_{env_key}",
        "method": "grid",
        "metric": {"name": "eval/success_from_start", "goal": "maximize"},
        "parameters": {"seed": {"values": SEEDS}},
    }


def _run_agent_once(env_key: str) -> None:
    """One sweep child run"""
    run = wandb.init()
    seed = int(run.config["seed"])
    config = Config.from_yaml(
        BASE_CONFIG,
        ENV_CONFIGS[env_key],
        seed=seed,
        run_name=f"cartpole_{env_key}_seed{seed}",
    )
    # Surface the full resolved config in the run (the sweep only stored `seed`).
    wandb.config.update({k: v for k, v in vars(config).items()}, allow_val_change=True)
    train(config, init_wandb=False)


def run_env_sweep(env_key: str, project: str, entity: str | None) -> str:
    """Create a sweep for one environment and run its three seed child runs"""
    sweep_id = wandb.sweep(_sweep_config(env_key), project=project, entity=entity)
    print(f"[sweep] {env_key}: created {sweep_id}", flush=True)
    wandb.agent(
        sweep_id,
        function=functools.partial(_run_agent_once, env_key),
        count=len(SEEDS),
        project=project,
        entity=entity,
    )
    return sweep_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Run per-environment seed sweeps.")
    parser.add_argument(
        "--env",
        choices=["swingup", "balance", "both"],
        default="both",
        help="which environment(s) to sweep",
    )
    args = parser.parse_args()

    load_dotenv()  # WANDB_API_KEY
    base = Config.from_yaml(BASE_CONFIG, ENV_CONFIGS["swingup"])
    envs = ["swingup", "balance"] if args.env == "both" else [args.env]
    for env_key in envs:
        run_env_sweep(env_key, base.wandb_project, base.wandb_entity)


if __name__ == "__main__":
    main()
