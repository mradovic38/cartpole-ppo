from __future__ import annotations

import jax
import jax.numpy as jnp

from structs import RunningStats

# _EPS guards divisions; 
# _INIT_COUNT seeds the sample counter just above zero so the very first update is well defined.
_EPS = 1e-8
_INIT_COUNT = 1e-4


def init_stats(shape: tuple[int, ...]) -> RunningStats:
    """Create fresh statistics for samples of the given shape"""
    return RunningStats(
        mean=jnp.zeros(shape),
        var=jnp.ones(shape),
        count=jnp.array(_INIT_COUNT),
    )


def update_stats(stats: RunningStats, batch: jax.Array) -> RunningStats:
    """
    Fold a batch of samples into the running statistics (Chan's algorithm).

    Args:
        stats: current running statistics; mean/var have shape S.
        batch: samples of shape [B, *S]. The leading axis is the sample axis
               reduced over here; each of the B rows is one observation.

    Returns:
        Updated RunningStats combining the old estimate with the batch.

    The combination formula, with M2 = sum of squared deviations = var * count:
        delta      = batch_mean - mean
        new_count  = count + batch_count
        new_mean   = mean + delta * batch_count / new_count
        M2         = M2_old + M2_batch + delta^2 * count * batch_count / new_count
        new_var    = M2 / new_count
    """
    batch_mean = jnp.mean(batch, axis=0)
    batch_var = jnp.var(batch, axis=0)
    batch_count = batch.shape[0]

    delta = batch_mean - stats.mean
    new_count = stats.count + batch_count

    new_mean = stats.mean + delta * batch_count / new_count

    m2_old = stats.var * stats.count
    m2_batch = batch_var * batch_count
    m2 = m2_old + m2_batch + jnp.square(delta) * stats.count * batch_count / new_count
    new_var = m2 / new_count

    return RunningStats(mean=new_mean, var=new_var, count=new_count)


def normalize(stats: RunningStats, x: jax.Array, clip: float) -> jax.Array:
    """Standardize x with the running mean/std and clip to [-clip, clip]"""
    std = jnp.sqrt(jnp.maximum(stats.var, 0.0) + _EPS)
    return jnp.clip((x - stats.mean) / std, -clip, clip)


def update_and_normalize_obs(
    stats: RunningStats, obs: jax.Array, clip: float
) -> tuple[RunningStats, jax.Array]:
    """
    Update observation statistics from a batch, then normalize that batch.

    Args:
        stats: current observation statistics (mean/var of shape [obs_dim])
        obs:   raw observations of shape [B, obs_dim]
        clip:  clip range for the normalized output

    Returns:
        (updated_stats, normalized_obs)
    """
    new_stats = update_stats(stats, obs)
    return new_stats, normalize(new_stats, obs, clip)


def scale_reward(
    reward_stats: RunningStats,
    ret_acc: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    gamma: float,
    clip: float,
) -> tuple[RunningStats, jax.Array, jax.Array]:
    """
    Scale one step of rewards by the running std of the discounted return.

    This is the per-step reward normalization applied inside the rollout, one
    call per environment step. Rewards are divided by the running return std
    (scale only) and clipped.

    The order of operations mirrors the standard VecNormalize implementation:
        1. accumulate the discounted return:  R <- gamma * R + r
        2. update the running stats with the current returns R (one per env)
        3. scale rewards by std(R):            r_norm = r / std(R)
        4. reset the accumulator where an episode just ended:  R <- R * (1 - done)

    Args:
        reward_stats: running statistics of the discounted return (scalar shape)
        ret_acc:      per-env discounted-return accumulator, shape [num_envs]
        rewards:      raw rewards for this step, shape [num_envs]
        dones:        episode-termination flags for this step, shape [num_envs]
        gamma:        discount factor
        clip:         clip range for the normalized reward

    Returns:
        (updated_reward_stats, updated_ret_acc, normalized_rewards)
    """
    # Discounted-return accumulator for each environment
    ret_acc = ret_acc * gamma + rewards

    # Treat the per-env returns as a batch of scalar samples
    new_stats = update_stats(reward_stats, ret_acc)

    std = jnp.sqrt(jnp.maximum(new_stats.var, 0.0) + _EPS)
    norm_rewards = jnp.clip(rewards / std, -clip, clip)

    # Zero out the accumulator for environments whose episode just ended, so
    #    the next episode's return starts fresh
    ret_acc = ret_acc * (1.0 - dones)

    return new_stats, ret_acc, norm_rewards
