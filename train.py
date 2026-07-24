from __future__ import annotations

import dataclasses
import functools
import os
import threading
import time

import jax
import jax.numpy as jnp
import optax
import wandb
from dotenv import load_dotenv
from tqdm import tqdm

from checkpoint import latest_step, make_manager, restore_state, save_state
from config import Config
from env import CartpoleEnv
from networks import Actor, Critic, create_networks, init_params
from normalization import init_stats, normalize
from ppo import ppo_loss
from render import render_policy_video
from rollout import RolloutResult, collect_rollout
from structs import Batch, PPOState


def build_optimizer(config: Config) -> tuple[optax.GradientTransformation, optax.Schedule]:
    """Adam with global-norm gradient clipping and (optional) LR annealing
    """
    if config.anneal_lr:
        schedule: optax.Schedule = optax.linear_schedule(
            init_value=config.learning_rate,
            end_value=0.0,
            transition_steps=config.num_updates,
        )
    else:
        schedule = optax.constant_schedule(config.learning_rate)

    optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(learning_rate=schedule),
    )
    return optimizer, schedule


def init_train_state(
    env: CartpoleEnv,
    actor: Actor,
    critic: Critic,
    optimizer: optax.GradientTransformation,
    config: Config,
    key: jax.Array,
) -> PPOState:
    """Allocate parameters, optimizer state, normalizers, and PRNG state"""
    key, param_key = jax.random.split(key)
    params = init_params(param_key, actor, critic, env.obs_dim)
    return PPOState(
        params=params,
        opt_state=optimizer.init(params),
        obs_stats=init_stats((env.obs_dim,)),
        reward_stats=init_stats(()),
        ret_acc=jnp.zeros(config.num_envs),
        key=key,
        update_count=jnp.array(0, dtype=jnp.int32),
    )


def _update_epoch(
    params: dict,
    opt_state: optax.OptState,
    batch: Batch,
    key: jax.Array,
    *,
    actor: Actor,
    critic: Critic,
    config: Config,
    optimizer: optax.GradientTransformation,
) -> tuple[dict, optax.OptState, dict[str, jax.Array]]:
    """Run one full pass over the rollout buffer in shuffled minibatches"""
    perm = jax.random.permutation(key, config.batch_size)
    perm = perm.reshape(config.num_minibatches, config.minibatch_size)

    def minibatch_step(carry, idx):
        params, opt_state = carry
        minibatch = jax.tree.map(lambda x: x[idx], batch)

        # Gradient of the PPO loss w.r.t. params; aux holds diagnostics
        (_, aux), grads = jax.value_and_grad(ppo_loss, has_aux=True)(
            params, minibatch, actor, critic, config
        )
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return (params, opt_state), aux

    (params, opt_state), auxes = jax.lax.scan(
        minibatch_step, (params, opt_state), perm
    )
    metrics = jax.tree.map(jnp.mean, auxes)
    return params, opt_state, metrics



def episode_metrics(result: RolloutResult) -> dict[str, float]:
    mask = result.ep_done
    count = mask.sum()
    denom = jnp.maximum(count, 1.0)
    return {
        "count": float(count),
        "return": float((result.ep_return * mask).sum() / denom),
        "length": float((result.ep_length * mask).sum() / denom),
        "success_rate": float((result.ep_success * mask).sum() / denom),
    }


def render_videos(
    env: CartpoleEnv,
    actor: Actor,
    state: PPOState,
    config: Config,
    step: int,
    video_dir: str,
) -> dict[str, "wandb.Video"]:
    """Render evaluation videos; return them as a log dict"""
    videos: dict[str, "wandb.Video"] = {}
    for episode in range(config.num_video_episodes):
        eval_key = jax.random.fold_in(state.key, step + episode)
        video_path = os.path.join(video_dir, f"step_{step:09d}_ep_{episode}.mp4")
        render_policy_video(
            env, actor, state.params, state.obs_stats, config, eval_key,
            video_path, num_episodes=1,
        )
        videos[f"video/episode_{episode}"] = wandb.Video(video_path, format="mp4")
    return videos


def train(config: Config, resume: bool = False, init_wandb: bool = True) -> PPOState:
    load_dotenv()
    if init_wandb:
        wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            name=config.run_name,
            mode=config.wandb_mode,
            config=dataclasses.asdict(config),
        )

    env = CartpoleEnv(config)
    actor, critic = create_networks(
        config.hidden_sizes, config.value_hidden_sizes, config.activation, env.act_dim
    )
    optimizer, schedule = build_optimizer(config)

    run_tag = (
        f"{config.env_name}_{config.reward_mode}"
        f"_{'x'.join(map(str, config.hidden_sizes))}_seed{config.seed}"
    )
    ckpt_dir = os.path.join(config.checkpoint_dir, run_tag)
    manager = make_manager(ckpt_dir, config.checkpoint_max_to_keep)
    video_dir = os.path.join(config.video_dir, config.env_name, f"seed{config.seed}")

    key = jax.random.PRNGKey(config.seed)
    key, init_key, reset_key = jax.random.split(key, 3)
    state = init_train_state(env, actor, critic, optimizer, config, init_key)
    global_step = 0

    if resume:
        step = latest_step(manager)
        if step is None:
            raise SystemExit(
                f"--resume given but no checkpoint found in {ckpt_dir}"
            )
        state, global_step, _ = restore_state(manager, state, step)
        env_state = env.reset(jax.random.fold_in(state.key, global_step))
        print(f"[resume] restored step {global_step} from {ckpt_dir}", flush=True)
    else:
        env_state = env.reset(reset_key)

    rollout_fn = jax.jit(
        functools.partial(collect_rollout, env, actor, critic, config)
    )
    update_epoch = jax.jit(
        functools.partial(
            _update_epoch, actor=actor, critic=critic, config=config, optimizer=optimizer
        )
    )
    eval_env = (
        CartpoleEnv(dataclasses.replace(config, curriculum=False))
        if config.curriculum
        else env
    )
    eval_key = jax.random.PRNGKey(config.seed + 10_000)

    @jax.jit
    def eval_from_start(params: dict, obs_stats, key: jax.Array) -> jax.Array:
        env_state = eval_env.reset(key)

        def step(carry, _):
            env_state = carry
            obs = env_state.sim.obs
            if config.normalize_obs:
                obs = normalize(obs_stats, obs, config.clip_obs)
            mean, _ = actor.apply(params["actor"], obs)
            env_state, _ = eval_env.step(env_state, mean)
            return env_state, eval_env._success(env_state.sim)

        _, successes = jax.lax.scan(step, env_state, None, length=eval_env.episode_length)
        return successes.mean()  # fraction of the episode the task was satisfied

    # A separate manager for the BEST-so-far policy (by from-start eval success)
    best_manager = make_manager(os.path.join(ckpt_dir, "best"), max_to_keep=1)
    best_eval = -1.0

    start_iteration = global_step // config.batch_size
    next_eval_step = (global_step // config.video_every_steps + 1) * config.video_every_steps
    next_ckpt_step = (
        global_step // config.checkpoint_every_steps + 1
    ) * config.checkpoint_every_steps
    last_episode = {
        "return": 0.0, "length": 0.0, "success_rate": 0.0,
    }

    print(
        f"[config] env={config.env_name} num_envs={config.num_envs} "
        f"rollout_length={config.rollout_length} batch={config.batch_size} "
        f"minibatches={config.num_minibatches} iterations={config.num_iterations}",
        flush=True,
    )
    progress = tqdm(
        total=config.num_iterations * config.batch_size,
        initial=global_step,
        unit="step",
        unit_scale=True,
        dynamic_ncols=True,
        desc="PPO",
    )

    # Heartbeat: a single jitted rollout is atomic and can take minutes, so the
    # bar cannot tick mid-rollout. This daemon thread runs while the main thread
    # is blocked in XLA (which releases the GIL) and shows a live elapsed-time
    # timer
    stop_heartbeat = threading.Event()
    bar_lock = threading.Lock()
    hb = {"t0": time.perf_counter(), "iter": 0, "phase": "compiling"}

    def _heartbeat() -> None:
        while not stop_heartbeat.wait(2.0):
            elapsed = time.perf_counter() - hb["t0"]
            with bar_lock:
                progress.set_postfix_str(
                    f"iter {hb['iter'] + 1}/{config.num_iterations} "
                    f"{hb['phase']} {elapsed:4.0f}s",
                    refresh=True,
                )

    heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
    heartbeat_thread.start()

    for iteration in range(start_iteration, config.num_iterations):
        t0 = time.perf_counter()
        hb["t0"], hb["iter"], hb["phase"] = t0, iteration, "rollout"

        result = rollout_fn(
            state.params,
            env_state,
            state.obs_stats,
            state.reward_stats,
            state.ret_acc,
            state.key,
        ).
        jax.block_until_ready(result.batch.obs)
        hb["phase"] = "update"
        env_state = result.env_state

        params, opt_state = state.params, state.opt_state
        key = result.key
        update_count = state.update_count
        metrics: dict[str, jax.Array] = {}
        epochs_run = 0
        for _ in range(config.update_epochs):
            key, minibatch_key = jax.random.split(key)
            params, opt_state, metrics = update_epoch(
                params, opt_state, result.batch, minibatch_key
            )
            epochs_run += 1
            update_count = update_count + config.num_minibatches
            if config.target_kl is not None and float(metrics["approx_kl"]) > config.target_kl:
                break

        state = PPOState(
            params=params,
            opt_state=opt_state,
            obs_stats=result.obs_stats,
            reward_stats=result.reward_stats,
            ret_acc=result.ret_acc,
            key=key,
            update_count=update_count,
        )

        global_step += config.batch_size
        steps_per_sec = config.batch_size / (time.perf_counter() - t0)
        episode = episode_metrics(result)
        if episode["count"] > 0:
            last_episode = episode
        learning_rate = float(schedule(update_count))
        mean_step_reward = float(result.reward_raw.mean())
        # Greedy (mean-action) policy rolled out from the env's default start, over a full episode
        eval_success = float(eval_from_start(state.params, state.obs_stats, eval_key))

        log = {
            "episode/return": last_episode["return"],
            "episode/length": last_episode["length"],
            "episode/success_rate": last_episode["success_rate"],
            "charts/mean_step_reward": mean_step_reward,
            "loss/policy": float(metrics["policy_loss"]),
            "loss/value": float(metrics["value_loss"]),
            "loss/entropy": float(metrics["entropy"]),
            "ppo/approx_kl": float(metrics["approx_kl"]),
            "ppo/clip_frac": float(metrics["clip_frac"]),
            "ppo/epochs_run": epochs_run,
            "charts/learning_rate": learning_rate,
            "charts/steps_per_sec": steps_per_sec,
            "eval/success_from_start": eval_success,
        }

        # Periodically save a resumable checkpoint, and render videos
        is_last = iteration == config.num_iterations - 1
        if global_step >= next_ckpt_step or is_last:
            hb["phase"] = "checkpointing"
            save_state(manager, global_step, state, learning_rate)
            next_ckpt_step += config.checkpoint_every_steps
        # Keep the best-eval policy separately
        if eval_success > best_eval:
            best_eval = eval_success
            save_state(best_manager, global_step, state, learning_rate)
        log["eval/best_success_from_start"] = best_eval
        if config.record_video and (global_step >= next_eval_step or is_last):
            hb["phase"] = "rendering video"
            log.update(render_videos(env, actor, state, config, global_step, video_dir))
            next_eval_step += config.video_every_steps

        wandb.log(log, step=global_step, commit=True)

        with bar_lock:
            progress.update(config.batch_size)
            postfix = {
                "rew/step": f"{mean_step_reward:.3f}",
                "return": f"{last_episode['return']:.1f}",
                "eval": f"{eval_success:.2f}",
                "best": f"{best_eval:.2f}",
                "kl": f"{float(metrics['approx_kl']):.4f}",
                "sps": f"{steps_per_sec:.0f}",
            }
            progress.set_postfix(postfix)

    stop_heartbeat.set()
    heartbeat_thread.join(timeout=2.0)
    progress.close()
    manager.close()
    wandb.finish()
    return state
