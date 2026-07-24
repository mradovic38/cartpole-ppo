from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
from flax import struct
from mujoco import mjx
from mujoco_playground import registry

from config import Config

# MJX's box-box collision uses float64-max a no contact sentinel. Under JAX's default float32 that value overflows to
# +inf when cast, which is the intended sentinel, so the result is correct but NumPy still emits a overflow en.countered in cast 
# RuntimeWarning on every step
warnings.filterwarnings(
    "ignore", message="overflow encountered in cast", category=RuntimeWarning
)


@struct.dataclass
class EnvState:
    """
    Batched environment state carried through the rollout.

    Every leaf has a leading num_envs axis. sim.obs is always the *current*
    observation to act on: after an auto-reset it holds the fresh initial obs.

    Attributes:
        sim:        the underlying Playground State (a pytree), batched.
        key:        per-env PRNG key, shape [num_envs, 2], split each step.
        step_count: steps elapsed in the current episode, [num_envs].
        ep_return:  running (raw) episodic return, [num_envs].
        ep_length:  running episode length, [num_envs].
        ep_success: whether success was reached this episode so far, [num_envs].
        hold_streak: consecutive steps the pole has been upright, [num_envs].
                    Resets to 0 on any non-upright step. Drives the spin-proof
                    hold bonus (a spin can't accumulate a streak).
    """
    sim: struct.PyTreeNode
    key: jax.Array
    step_count: jax.Array
    ep_return: jax.Array
    ep_length: jax.Array
    ep_success: jax.Array
    hold_streak: jax.Array


@struct.dataclass
class TimeStep:
    """
    Per-step outputs the rollout needs, one leaf per environment.

    Attributes:
        reward:       raw scalar reward, [num_envs].
        termination:  1.0 if the episode ended for a task reason (not the time
                      limit). the value bootstrap is zero here. [num_envs].
        truncation:   1.0 if the episode ended because of the time limit. We
                      still bootstrap from terminal_obs here. [num_envs].
        done:         max(termination, truncation); used to cut the GAE trace.
        terminal_obs: observation after this step and before any auto-reset,
                      for example the true next state. Needed to bootstrap on
                      truncation. [num_envs, obs_dim].
        ep_return / ep_length / ep_success: the finished episode's statistics,
                      only meaningful where done == 1. For logging.
    """
    reward: jax.Array
    termination: jax.Array
    truncation: jax.Array
    done: jax.Array
    terminal_obs: jax.Array
    ep_return: jax.Array
    ep_length: jax.Array
    ep_success: jax.Array


class CartpoleEnv:
    def __init__(self, config: Config):
        self._env = registry.load(
            config.env_name, config_overrides={"impl": "jax"}
        )
        self.num_envs: int = config.num_envs
        self.obs_dim: int = int(self._env.observation_size)
        self.act_dim: int = int(self._env.action_size)
        self.episode_length: int = (
            config.episode_length
            if config.episode_length is not None
            else int(self._env._config.episode_length)
        )
        # Reward mode: "env" = the environment's native reward (balance),
        # "swingup" = native + dense uprightness + consecutive-hold bonus.
        self._reward_mode: str = config.reward_mode
        self._success_reward_threshold = config.success_reward_threshold
        # Consecutive-hold bonus params for swingup.
        self._hold_bonus_weight: float = config.hold_bonus_weight
        self._hold_cos_threshold: float = config.hold_cos_threshold
        self._hold_streak_target: float = float(config.hold_streak_target)

        # Randomize the pole's start angle each reset (swing-up only).
        self._curriculum: bool = config.curriculum and hasattr(
            self._env, "_hinge_1_qposadr"
        )
        if self._curriculum:
            self._hinge_qposadr: int = self._env._hinge_1_qposadr
            self._mjx_model = self._env.mjx_model

    def _uprightness(self, sim: struct.PyTreeNode) -> jax.Array:
        """
        Dense pole uprightness in [0, 1] from cos(theta) = obs[:, 1].
        0 when the pole hangs straight down, 1 when it points straight up.
        """
        return 0.5 * (sim.obs[:, 1] + 1.0)

    def _success(self, sim: struct.PyTreeNode) -> jax.Array:
        """Per-env success flag, `[num_envs]`.

        "swingup": pole uprightness >= threshold (swung up and held).
        "env":     native env reward >= threshold (balance).
        """
        if self._reward_mode == "swingup":
            return (self._uprightness(sim) >= self._success_reward_threshold).astype(jnp.float32)
        return (sim.reward >= self._success_reward_threshold).astype(jnp.float32)

    def _reward(self, sim: struct.PyTreeNode) -> jax.Array:
        """Learning reward per mode.

        "env":     the environment's native reward (used for balance).
        "swingup": native reward (sharp near the top -> robust hold) PLUS a dense
                   uprightness term to pull the pole up from the bottom. The
                   anti-spin work is done by the CONSECUTIVE-HOLD bonus added in
                   step() (_hold_bonus), which a spin cannot farm because
                   any slip resets its streak to zero.
        """
        if self._reward_mode == "swingup":
            up = self._uprightness(sim)
            return sim.reward + up
        return sim.reward

    def _hold_bonus(
        self, sim: struct.PyTreeNode, prev_streak: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Spin-proof "stayed at the top" reward.

        Returns (bonus, new_streak). We count CONSECUTIVE steps the pole is
        upright (cos theta >= `_hold_cos_threshold`): the streak increments while
        upright and resets to 0 the instant the pole leaves the top. The bonus
        grows with streak length (saturating at `hold_streak_target steps), so
        the policy is paid for sustained balance (how much time it
        stays at the top).
        """
        upright = self._uprightness(sim) >= self._hold_cos_threshold
        new_streak = jnp.where(upright, prev_streak + 1.0, 0.0)
        # Normalized, saturating streak reward in [0, 1].
        bonus = jnp.minimum(new_streak / self._hold_streak_target, 1.0)
        return self._hold_bonus_weight * bonus, new_streak

    def _reset_one(self, key: jax.Array) -> struct.PyTreeNode:
        """Reset one underlying env, optionally to a random pole angle."""
        state = self._env.reset(key)
        if not self._curriculum:
            return state
        angle = jax.random.uniform(
            jax.random.fold_in(key, 1), (), minval=-jnp.pi, maxval=jnp.pi
        )
        qpos = state.data.qpos.at[self._hinge_qposadr].set(angle)
        data = mjx.forward(self._mjx_model, state.data.replace(qpos=qpos))
        return state.replace(data=data, obs=self._env._get_obs(data, state.info))

    def reset(self, key: jax.Array) -> EnvState:
        """Reset all environments to fresh initial states."""
        key_reset, key_carry = jax.random.split(key)
        reset_keys = jax.random.split(key_reset, self.num_envs)
        sim = jax.vmap(self._reset_one)(reset_keys)

        # A distinct per-env key stream for future auto-resets.
        carry_keys = jax.random.split(key_carry, self.num_envs)
        zeros = jnp.zeros(self.num_envs, dtype=jnp.float32)
        return EnvState(
            sim=sim,
            key=carry_keys,
            step_count=jnp.zeros(self.num_envs, dtype=jnp.int32),
            ep_return=zeros,
            ep_length=zeros,
            ep_success=zeros,
            hold_streak=zeros,
        )

    def step(
        self, env_state: EnvState, actions: jax.Array
    ) -> tuple[EnvState, TimeStep]:
        """Step every environment, apply the time limit, and auto-reset.

        Args:
            env_state: current batched state.
            actions:   [num_envs, act_dim] actions from the policy.

        Returns:
            (next_env_state, timestep). next_env_state.sim.obs is the next
            observation to act on (post-reset where an episode ended).
        """
        next_sim = jax.vmap(self._env.step)(env_state.sim, actions)
        reward = self._reward(next_sim)
        # Spin-proof "stayed at the top" bonus (swingup only)
        if self._reward_mode == "swingup":
            hold_bonus, hold_streak = self._hold_bonus(next_sim, env_state.hold_streak)
            reward = reward + hold_bonus
        else:
            hold_streak = env_state.hold_streak
        termination = next_sim.done
        terminal_obs = next_sim.obs

        step_count = env_state.step_count + 1
        at_limit = (step_count >= self.episode_length).astype(jnp.float32)
        truncation = at_limit * (1.0 - termination)
        done = jnp.maximum(termination, truncation)

        success_now = self._success(next_sim)
        ep_return = env_state.ep_return + reward
        ep_length = step_count.astype(jnp.float32)
        # we report thevfraction* of the episode spent successful (honest for hold/balance
        # tasks, unlike a max-over-episode flag which a briefly-upright policy would game).
        ep_success_sum = env_state.ep_success + success_now
        ep_success = ep_success_sum / jnp.maximum(ep_length, 1.0)

        # Prepare a fresh reset for every env
        env_keys = jax.vmap(lambda k: jax.random.split(k))(env_state.key)
        carry_key, reset_key = env_keys[:, 0], env_keys[:, 1]
        reset_sim = jax.vmap(self._reset_one)(reset_key)
        new_sim = _select_where(done, reset_sim, next_sim)

        # Where done, zero the per-episode accumulators for the next episode.
        keep = 1.0 - done
        new_env_state = EnvState(
            sim=new_sim,
            key=carry_key,
            step_count=jnp.where(done > 0, 0, step_count).astype(jnp.int32),
            ep_return=ep_return * keep,
            ep_length=ep_length * keep,
            ep_success=ep_success_sum * keep, # carry the running SUM
            hold_streak=hold_streak * keep, # streak resets across episodes
        )

        timestep = TimeStep(
            reward=reward,
            termination=termination,
            truncation=truncation,
            done=done,
            terminal_obs=terminal_obs,
            ep_return=ep_return,
            ep_length=ep_length,
            ep_success=ep_success,
        )
        return new_env_state, timestep


def _select_where(
    done: jax.Array, if_done: struct.PyTreeNode, if_not: struct.PyTreeNode
) -> struct.PyTreeNode:
    mask = done > 0

    def choose(a: jax.Array, b: jax.Array) -> jax.Array:
        m = mask.reshape((mask.shape[0],) + (1,) * (a.ndim - 1))
        return jnp.where(m, a, b)

    return jax.tree.map(choose, if_done, if_not)
