from __future__ import annotations

import math
from typing import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp

# Orthogonal init with the standard PPO gains
_HIDDEN_INIT = nn.initializers.orthogonal(math.sqrt(2.0))
_POLICY_INIT = nn.initializers.orthogonal(0.01)
_VALUE_INIT = nn.initializers.orthogonal(1.0)
_BIAS_INIT = nn.initializers.zeros

_ACTIVATIONS: dict[str, Callable[[jax.Array], jax.Array]] = {
    "tanh": jnp.tanh,
    "relu": nn.relu,
    "gelu": nn.gelu,
}


def get_activation(name: str) -> Callable[[jax.Array], jax.Array]:
    """Resolve an activation name from the config into a callable."""
    if name not in _ACTIVATIONS:
        raise ValueError(f"Unknown activation {name!r}; choose from {list(_ACTIVATIONS)}.")
    return _ACTIVATIONS[name]


class Actor(nn.Module):
    """
    Gaussian policy: MLP mean head + a learnable, state-independent log-std.

    Attributes:
        act_dim:      action dimensionality
        hidden_sizes: widths of the hidden layers
        activation:   hidden-layer nonlinearity
        log_std_init: initial value of every log-std entry (0.0 => unit std)
    """

    act_dim: int
    hidden_sizes: tuple[int, ...]
    activation: Callable[[jax.Array], jax.Array]
    log_std_init: float = 0.0

    @nn.compact
    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        """
        Map an observation to (mean, log_std).

        Returns:
            mean:    shape [..., act_dim], the Gaussian mean per action dim.
            log_std: shape [act_dim], broadcast across the batch.
        """
        x = obs
        for width in self.hidden_sizes:
            x = nn.Dense(width, kernel_init=_HIDDEN_INIT, bias_init=_BIAS_INIT)(x)
            x = self.activation(x)

        mean = nn.Dense(self.act_dim, kernel_init=_POLICY_INIT, bias_init=_BIAS_INIT)(x)

        # State-independent log-std: a plain parameter, not a network output.
        log_std = self.param(
            "log_std",
            lambda _key, shape: jnp.full(shape, self.log_std_init),
            (self.act_dim,),
        )
        return mean, log_std


class Critic(nn.Module):
    """
    State-value function V(s): MLP with a scalar output.

    Attributes:
        hidden_sizes: widths of the hidden layers.
        activation:   hidden-layer nonlinearity.
    """

    hidden_sizes: tuple[int, ...]
    activation: Callable[[jax.Array], jax.Array]

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        """Map an observation to a scalar value estimate of shape `[...]`.

        The trailing singleton dimension from the size-1 Dense layer is squeezed
        away so the value has the same batch shape as the input.
        """
        x = obs
        for width in self.hidden_sizes:
            x = nn.Dense(width, kernel_init=_HIDDEN_INIT, bias_init=_BIAS_INIT)(x)
            x = self.activation(x)

        value = nn.Dense(1, kernel_init=_VALUE_INIT, bias_init=_BIAS_INIT)(x)
        return jnp.squeeze(value, axis=-1)


def gaussian_sample(key: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
    """Reparameterized sample from N(mean, diag(exp(log_std)^2))."""
    std = jnp.exp(log_std)
    noise = jax.random.normal(key, mean.shape)
    return mean + std * noise


def gaussian_log_prob(
    mean: jax.Array, log_std: jax.Array, action: jax.Array
) -> jax.Array:
    """
    Log-probability of action under a diagonal Gaussian.

    For each dimension the Gaussian log-density is
        -0.5 * [ ((a - mu) / sigma)^2 + 2*log_sigma + log(2*pi) ].
    Since the covariance is diagonal, the joint log-prob is the sum over action
    dimensions (reduced on the last axis).
    """
    log_prob_per_dim = -0.5 * (
        jnp.square((action - mean) / jnp.exp(log_std))
        + 2.0 * log_std
        + math.log(2.0 * math.pi)
    )
    return jnp.sum(log_prob_per_dim, axis=-1)


def gaussian_entropy(log_std: jax.Array) -> jax.Array:
    """
    Differential entropy of the diagonal Gaussian, summed over dimensions.

    A 1-D Gaussian has entropy 0.5*log(2*pi*e) + log_sigma. Because the log-std
    is state-independent, this is a single scalar shared by every state.
    """
    return jnp.sum(log_std + 0.5 * math.log(2.0 * math.pi * math.e))


def create_networks(
    policy_hidden_sizes: tuple[int, ...],
    value_hidden_sizes: tuple[int, ...],
    activation: str,
    act_dim: int,
) -> tuple[Actor, Critic]:
    """
    Instantiate the Actor and Critic modules (no parameters allocated yet).

    The actor and critic can have different depths/widths (Playground uses a
    shallow policy and a deeper value network).
    """
    act_fn = get_activation(activation)
    actor = Actor(act_dim=act_dim, hidden_sizes=policy_hidden_sizes, activation=act_fn)
    critic = Critic(hidden_sizes=value_hidden_sizes, activation=act_fn)
    return actor, critic


def init_params(
    key: jax.Array, actor: Actor, critic: Critic, obs_dim: int
) -> dict:
    """
    Allocate parameters for both networks from a dummy observation.

    Returns a dict with keys "actor" and "critic" so the two parameter
    trees go together as one pytree in PPOState.params
    """
    key_actor, key_critic = jax.random.split(key)
    dummy_obs = jnp.zeros((1, obs_dim))
    return {
        "actor": actor.init(key_actor, dummy_obs),
        "critic": critic.init(key_critic, dummy_obs),
    }
