from __future__ import annotations

from typing import Any

import jax
import optax
from flax import struct

# A network's parameters are a nested dict of arrays. We do not care about the
# precise structure here (Flax decides it). PyTree documents intent.
PyTree = Any


@struct.dataclass
class Transition:
    """
    One environment timestep, as emitted by the rollout `lax.scan`.

    Every field is batched over the parallel environments, and the rollout
    stacks rollout_length of them, giving a final shape of
    [rollout_length, num_envs, ...] for each leaf.

    Attributes:
        obs:      observation the policy acted on (already normalized).
        action:   action sampled from the policy.
        log_prob: log-probability of action under the policy that produced it
                  (the "old" policy for the PPO ratio).
        value:    critic's value estimate V(obs) at collection time.
        reward:   scalar reward received after taking action.
        done:     1.0 if the episode ended on this step, else 0.0. Used to cut
                  the GAE bootstrap across episode boundaries.
    """

    obs: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array


@struct.dataclass
class Batch:
    """Flattened, GAE-augmented training data for minibatch SGD.

    Produced after a rollout by flattening the `[T, N, ...]` transitions to
    `[T*N, ...]` and attaching the computed advantages and returns. This is the
    only structure the PPO loss function reads.

    Attributes:
        obs:       observations (normalized).
        action:    actions taken.
        log_prob:  old-policy log-probabilities (fixed target for the ratio).
        value:     old value estimates (needed for the clipped value loss).
        advantage: GAE advantage estimates \\hat{A}_t.
        return_:   value targets = advantage + value (bootstrapped returns).
                   Trailing underscore avoids clashing with the `return` keyword.
    """

    obs: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    advantage: jax.Array
    return_: jax.Array


@struct.dataclass
class RunningStats:
    """Running mean / variance / count for numerically stable normalization.

    Generic over shape: `mean` and `var` are vectors for observation
    normalization, or scalars (shape `()`) for reward normalization. Updated via
    Welford / Chan's parallel algorithm in `normalization.py`.

    Attributes:
        mean:  running mean, same shape as a single sample.
        var:   running (population) variance, same shape as `mean`.
        count: number of samples seen so far. Seeded to a small epsilon rather
               than 0 so the very first update never divides by zero.
    """

    mean: jax.Array
    var: jax.Array
    count: jax.Array


@struct.dataclass
class PPOState:
    """The complete training state as a single JAX pytree.

    Bundling everything here means one `jax.jit`-ed function can take the whole
    training state in and return the updated state out, with no hidden globals.

    Attributes:
        params:        network parameters (actor + critic).
        opt_state:     Optax optimizer state (momentum, LR-schedule step, ...).
        obs_stats:     running statistics for observation normalization.
        reward_stats:  running statistics for reward (return) normalization.
        ret_acc:       per-environment discounted-return accumulator, shape
                       `[num_envs]`. Fed into `reward_stats`; see normalization.
        key:           PRNG key threaded through the run (never reused).
        update_count:  number of gradient steps applied so far (for logging).
    """

    params: PyTree
    opt_state: optax.OptState
    obs_stats: RunningStats
    reward_stats: RunningStats
    ret_acc: jax.Array
    key: jax.Array
    update_count: jax.Array
