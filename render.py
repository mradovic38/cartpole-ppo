from __future__ import annotations

import os

import jax
import mediapy
import numpy as np

from config import Config
from env import CartpoleEnv
from networks import Actor
from normalization import normalize
from structs import RunningStats


def _make_deterministic_policy(actor: Actor, config: Config):
    """Build a jitted function mapping a raw obs to the mean (greedy) action"""

    @jax.jit
    def policy(params: dict, obs_stats: RunningStats, obs: jax.Array) -> jax.Array:
        # Normalize with the batch dimension the network expects, then drop it.
        norm_obs = normalize(obs_stats, obs[None], config.clip_obs)
        mean, _ = actor.apply(params["actor"], norm_obs)
        return mean[0]

    return policy


def collect_episode_states(
    env: CartpoleEnv,
    actor: Actor,
    params: dict,
    obs_stats: RunningStats,
    config: Config,
    key: jax.Array,
    num_episodes: int,
) -> list:
    """Run num_episodes deterministic episodes, returning all visited states"""
    raw_env = env._env
    policy = _make_deterministic_policy(actor, config)
    step_fn = jax.jit(raw_env.step)
    reset_fn = jax.jit(raw_env.reset)

    states: list = []
    key, reset_key = jax.random.split(key)
    state = reset_fn(reset_key)

    episodes_done = 0
    t = 0
    while episodes_done < num_episodes:
        states.append(state)
        action = policy(params, obs_stats, state.obs)
        state = step_fn(state, action)
        t += 1

        terminated = bool(state.done) or t >= env.episode_length
        if terminated:
            states.append(state) # include the final frame
            episodes_done += 1
            t = 0
            key, reset_key = jax.random.split(key)
            state = reset_fn(reset_key)

    return states


def render_states(env: CartpoleEnv, states: list, config: Config) -> list[np.ndarray]:
    """Render a list of simulator states to a list of RGB frames"""
    return list(
        env._env.render(
            states,
            height=config.video_height,
            width=config.video_width,
            camera=config.video_camera,
        )
    )


def _fps(env: CartpoleEnv, config: Config) -> int:
    """Video FPS: explicit config value, else real-time from the control dt"""
    if config.video_fps is not None:
        return config.video_fps
    return int(round(1.0 / float(env._env.dt)))


def render_policy_video(
    env: CartpoleEnv,
    actor: Actor,
    params: dict,
    obs_stats: RunningStats,
    config: Config,
    key: jax.Array,
    out_path: str,
    num_episodes: int | None = None,
) -> np.ndarray:
    """Roll out, render, and write an mp4. Returns the frame stack [T,H,W,3]"""
    episodes = config.num_video_episodes if num_episodes is None else num_episodes
    states = collect_episode_states(
        env, actor, params, obs_stats, config, key, episodes
    )
    frames = render_states(env, states, config)
    frame_stack = np.stack(frames)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    mediapy.write_video(out_path, frame_stack, fps=_fps(env, config))
    return frame_stack
