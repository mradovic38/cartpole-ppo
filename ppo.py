from __future__ import annotations

import jax
import jax.numpy as jnp

from config import Config
from networks import Actor, Critic, gaussian_entropy, gaussian_log_prob
from structs import Batch

_EPS = 1e-8


def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    bootstrap_value: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """
    Compute GAE advantages and value targets with a single reverse scan

    Args:
        rewards:         [T, N] rewards (already truncation-corrected)
        values:          [T, N] critic values at the collected states
        dones:           [T, N] GAE mask flags (termination OR truncation)
                         a 1 cuts the bootstrap because either the episode truly
                         ended or its truncation bootstrap is folded into the
                         reward upstream.
        bootstrap_value: [N] value of the state following the last step, used
                         to bootstrap the final (non-terminal) advantage.
        gamma:           discount factor.
        gae_lambda:      GAE lambda.

    Returns:
        (advantages, returns), both [T, N], where
        returns = advantages + values are the critic's regression targets.

    The recursion runs backwards in time; lax.scan(reverse=True) expresses it
    in O(T) with no Python loop, vectorized over the N environments.
    """

    def step(carry, x):
        # carry: (running advantage A_{t+1}, value of next state V(s_{t+1}))
        gae, next_value = carry
        reward, value, done = x
        not_done = 1.0 - done
        delta = reward + gamma * next_value * not_done - value
        gae = delta + gamma * gae_lambda * not_done * gae
        # New carry passes this step's advantage and value to step t-1
        return (gae, value), gae

    init = (jnp.zeros_like(bootstrap_value), bootstrap_value)
    _, advantages = jax.lax.scan(
        step, init, (rewards, values, dones), reverse=True
    )
    returns = advantages + values
    return advantages, returns


def policy_surrogate(
    ratio: jax.Array, advantage: jax.Array, clip_eps: float
) -> jax.Array:
    """
    Negated clipped surrogate objective (a loss to minimize)

    Taking the elementwise max of the two negated terms is equivalent to the
    min inside the PPO objective: it is pessimistic, using whichever ratio makes
    the objective smaller, which is what caps the policy update.
    """
    unclipped = ratio * advantage
    clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    return -jnp.mean(jnp.minimum(unclipped, clipped))


def value_function_loss(
    value: jax.Array,
    old_value: jax.Array,
    returns: jax.Array,
    clip_eps: float,
    clip_value_loss: bool,
) -> jax.Array:
    """
    Value regression loss, optionally clipped around the old value estimate

    Clipping trusts the old value as a prior and prevents a single update from
    moving V too far, mirroring the policy clip. When disabled this is plain
    0.5 * MSE
    """
    unclipped = jnp.square(value - returns)
    if not clip_value_loss:
        return 0.5 * jnp.mean(unclipped)

    value_clipped = old_value + jnp.clip(value - old_value, -clip_eps, clip_eps)
    clipped = jnp.square(value_clipped - returns)
    return 0.5 * jnp.mean(jnp.maximum(unclipped, clipped))


def ppo_loss(
    params: dict,
    batch: Batch,
    actor: Actor,
    critic: Critic,
    config: Config,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """
    Total PPO loss on one minibatch, plus diagnostics for logging

    Args:
        params: dict with "actor" and "critic" parameter trees.
        batch:  a minibatch of Batch samples.
        actor:  the Actor module (applied with params["actor"]).
        critic: the Critic module (applied with params["critic"]).
        config: hyperparameters.

    Returns:
        (loss, aux) with aux holding scalar policy/value/entropy losses and
        the approximate KL and clip fraction diagnostics.
    """
    mean, log_std = actor.apply(params["actor"], batch.obs)
    new_log_prob = gaussian_log_prob(mean, log_std, batch.action)
    entropy = gaussian_entropy(log_std)
    value = critic.apply(params["critic"], batch.obs)

    advantage = batch.advantage
    if config.normalize_advantage:
        advantage = (advantage - advantage.mean()) / (advantage.std() + _EPS)

    log_ratio = new_log_prob - batch.log_prob
    ratio = jnp.exp(log_ratio)

    policy_loss = policy_surrogate(ratio, advantage, config.clip_eps)
    value_loss = value_function_loss(
        value, batch.value, batch.return_, config.clip_eps, config.clip_value_loss
    )
    entropy_bonus = entropy  # maximize entropy => subtract it from the loss

    total_loss = (
        policy_loss
        + config.value_coef * value_loss
        - config.entropy_coef * entropy_bonus
    )

    # Schulman's low-variance, non-negative KL estimator
    approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
    # Fraction of samples whose ratio left the trust region
    clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > config.clip_eps).astype(jnp.float32))

    aux = {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy_bonus,
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
        "total_loss": total_loss,
    }
    return total_loss, aux
