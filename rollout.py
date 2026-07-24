from __future__ import annotations

import jax
from flax import struct

from config import Config
from env import EnvState, CartpoleEnv
from networks import Actor, Critic, gaussian_log_prob, gaussian_sample
from normalization import normalize, scale_reward, update_and_normalize_obs
from ppo import compute_gae
from structs import Batch, RunningStats, Transition


@struct.dataclass
class RolloutResult:
    """
    Everything a rollout produces: updated state + training data + logs

    Attributes:
        env_state, obs_stats, reward_stats, ret_acc, key: the carried state,
            advanced by one rollout, to fold back into the training state
        batch: flattened [T*N, ...] training data with GAE advantages
        ep_done, ep_return, ep_length, ep_success: [T, N] per-step episode
            bookkeeping. Entries are meaningful where ep_done == 1
    """

    env_state: EnvState
    obs_stats: RunningStats
    reward_stats: RunningStats
    ret_acc: jax.Array
    key: jax.Array
    batch: Batch
    ep_done: jax.Array
    ep_return: jax.Array
    ep_length: jax.Array
    ep_success: jax.Array
    reward_raw: jax.Array  # [T, N] raw per-step reward, for an immediate signal


def _flatten_time_env(x: jax.Array) -> jax.Array:
    """Merge the leading time and env axes: [T, N, ...] -> [T*N, ...]"""
    return x.reshape((-1,) + x.shape[2:])


def collect_rollout(
    env: CartpoleEnv,
    actor: Actor,
    critic: Critic,
    config: Config,
    params: dict,
    env_state: EnvState,
    obs_stats: RunningStats,
    reward_stats: RunningStats,
    ret_acc: jax.Array,
    key: jax.Array,
) -> RolloutResult:
    """Roll the policy forward rollout_length steps and build a Batch"""

    def step_fn(carry, _):
        env_state, obs_stats, reward_stats, ret_acc, key = carry

        raw_obs = env_state.sim.obs
        obs_stats, norm_obs = update_and_normalize_obs(
            obs_stats, raw_obs, config.clip_obs
        )

        mean, log_std = actor.apply(params["actor"], norm_obs)
        value = critic.apply(params["critic"], norm_obs)

        key, action_key = jax.random.split(key)
        action = gaussian_sample(action_key, mean, log_std)
        env_action = action
        log_prob = gaussian_log_prob(mean, log_std, action)

        env_state, ts = env.step(env_state, env_action)

        raw_reward = ts.reward

        reward = ts.reward
        if config.normalize_reward:
            reward_stats, ret_acc, reward = scale_reward(
                reward_stats, ret_acc, reward, ts.done, config.gamma, config.clip_reward
            )

        norm_terminal = normalize(obs_stats, ts.terminal_obs, config.clip_obs)
        terminal_value = critic.apply(params["critic"], norm_terminal)
        reward = reward + config.gamma * terminal_value * ts.truncation

        transition = Transition(
            obs=norm_obs,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=reward,
            done=ts.done,
        )
        episode_info = (
            ts.done, ts.ep_return, ts.ep_length, ts.ep_success, raw_reward
        )
        carry = (env_state, obs_stats, reward_stats, ret_acc, key)
        return carry, (transition, episode_info)
    
    carry = (env_state, obs_stats, reward_stats, ret_acc, key)
    carry, (transitions, episode_info) = jax.lax.scan(
        step_fn, carry, None, length=config.rollout_length
    )
    env_state, obs_stats, reward_stats, ret_acc, key = carry
    ep_done, ep_return, ep_length, ep_success, reward_raw = episode_info

    final_norm_obs = normalize(obs_stats, env_state.sim.obs, config.clip_obs)
    bootstrap_value = critic.apply(params["critic"], final_norm_obs)

    advantages, returns = compute_gae(
        transitions.reward,
        transitions.value,
        transitions.done,
        bootstrap_value,
        config.gamma,
        config.gae_lambda,
    )

    batch = Batch(
        obs=_flatten_time_env(transitions.obs),
        action=_flatten_time_env(transitions.action),
        log_prob=_flatten_time_env(transitions.log_prob),
        value=_flatten_time_env(transitions.value),
        advantage=_flatten_time_env(advantages),
        return_=_flatten_time_env(returns),
    )

    return RolloutResult(
        env_state=env_state,
        obs_stats=obs_stats,
        reward_stats=reward_stats,
        ret_acc=ret_acc,
        key=key,
        batch=batch,
        ep_done=ep_done,
        ep_return=ep_return,
        ep_length=ep_length,
        ep_success=ep_success,
        reward_raw=reward_raw,
    )
