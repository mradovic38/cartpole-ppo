from __future__ import annotations

import argparse
import os

import jax

from checkpoint import make_manager, restore_state
from config import Config
from env import CartpoleEnv
from networks import create_networks
from render import render_policy_video
from train import build_optimizer, init_train_state


BASE_CONFIG = "configs/base.yaml"
ENV_CONFIGS = {
    "swingup": "configs/cartpole_swingup.yaml",
    "balance": "configs/cartpole_balance.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a trained PPO policy.")
    parser.add_argument(
        "--env", choices=["swingup", "balance"], default="swingup",
        help="which environment config to load (must match training)",
    )
    parser.add_argument(
        "--step", type=int, default=None, help="checkpoint step (default: latest)"
    )
    parser.add_argument(
        "--best", action="store_true",
        help="render the best-eval checkpoint (the peak policy) instead of latest",
    )
    parser.add_argument("--out", type=str, default="rollout.mp4", help="output mp4 path")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument(
        "--seed", type=int, default=0,
        help="training seed of the run to load (checkpoints are seed-scoped)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config.from_yaml(BASE_CONFIG, ENV_CONFIGS[args.env], seed=args.seed)

    env = CartpoleEnv(config)
    actor, critic = create_networks(
        config.hidden_sizes, config.value_hidden_sizes, config.activation, env.act_dim
    )

    optimizer, _ = build_optimizer(config)
    template = init_train_state(env, actor, critic, optimizer, config, jax.random.PRNGKey(0))
    
    run_tag = (
        f"{config.env_name}_{config.reward_mode}"
        f"_{'x'.join(map(str, config.hidden_sizes))}_seed{config.seed}"
    )
    ckpt_dir = os.path.join(config.checkpoint_dir, run_tag)
    if args.best:
        ckpt_dir = os.path.join(ckpt_dir, "best")
    manager = make_manager(ckpt_dir)
    state, global_step, _ = restore_state(manager, template, args.step)
    print(f"Loaded checkpoint at step {global_step} from {ckpt_dir}")

    render_policy_video(
        env, actor, state.params, state.obs_stats, config,
        key=jax.random.PRNGKey(args.seed),
        out_path=args.out,
        num_episodes=args.episodes,
    )
    print(f"Wrote {args.episodes}-episode rollout to {args.out}")


if __name__ == "__main__":
    main()
