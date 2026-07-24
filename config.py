from __future__ import annotations

from dataclasses import dataclass, fields

import yaml


@dataclass(frozen=True)
class Config:
    # Environment
    env_name: str = "CartpoleSwingup"
    seed: int = 0
    episode_length: int | None = 1000

    reward_mode: str = "swingup"
    # On each reset, start the pole at a RANDOM angle
    curriculum: bool = True

    # Count consecutive steps to prevent spin
    hold_bonus_weight: float = 4.0 # peak per-step bonus at a full streak
    hold_cos_threshold: float = 0.95  # cos theta for "upright" (~within 18 deg)
    hold_streak_target: int = 50 # streak length at which the bonus saturates
    # Success = (env reward or uprightness) >= this per step
    success_reward_threshold: float = 0.98

    # PPO
    learning_rate: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 10.0

    # Rollout / Optimization
    num_envs: int = 1024 # parallel environments stepped together
    rollout_length: int = 32 # timesteps collected per env per iteration
    minibatch_size: int = 4096 # samples per minibatch
    update_epochs: int = 10
    total_env_steps: int = 3_000_000

    # PPO (Optional)
    normalize_advantage: bool = True   # normalize advantages per-minibatch
    clip_value_loss: bool = False
    
    anneal_lr: bool = True # True => linearly decay the LR to 0 over training
    # KL early stopping: set a float (e.g. 0.03) to cut PPO epochs once the
    # policy has moved too far. None = disabled.
    target_kl: float | None = None

    # Normalization
    normalize_obs: bool = True # running observation standardization
    normalize_reward: bool = False
    clip_obs: float = 10.0 # clip normalized observations to +/- this
    clip_reward: float = 10.0 # clip normalized rewards to +/- this

    # NN
    hidden_sizes: tuple[int, ...] = (256, 256) # actor / policy
    value_hidden_sizes: tuple[int, ...] = (256, 256) # critic
    activation: str = "tanh"

    # checkpointing / logging / videos
    wandb_project: str = "cartpole-ppo"
    wandb_entity: str | None = None # None => default wandb entity
    wandb_mode: str = "online" # "online" | "offline" | "disabled"
    run_name: str | None = None # None => let wandb autogenerate
    checkpoint_dir: str = "checkpoints"
    checkpoint_every_steps: int = 250_000
    # How many checkpoints to retain. None keeps them all; set to only keep the most recent N.
    checkpoint_max_to_keep: int | None = None
    record_video: bool = True # render evaluation videos during training
    video_every_steps: int = 250_000
    num_video_episodes: int = 3 # episodes rendered per evaluation
    video_dir: str = "videos"
    video_width: int = 480
    video_height: int = 360
    video_camera: str | None = None # None => MuJoCo default free camera
    video_fps: int | None = None # None => derive from the control dt

    def __post_init__(self) -> None:
        """Fail fast on inconsistent hyperparameters."""
        assert self.batch_size % self.minibatch_size == 0, (
            f"batch_size ({self.batch_size}) must be divisible by "
            f"minibatch_size ({self.minibatch_size})."
        )
        assert self.rollout_length > 1, "rollout_length must be > 1 for GAE."
        assert self.num_envs > 0 and self.rollout_length > 0
        assert self.reward_mode in ("env", "swingup"), (
            f"unknown reward_mode {self.reward_mode!r}"
        )

    @property
    def batch_size(self) -> int:
        """Total transitions gathered per training iteration."""
        return self.num_envs * self.rollout_length

    @property
    def num_minibatches(self) -> int:
        """Number of minibatches one epoch is split into."""
        return self.batch_size // self.minibatch_size

    @property
    def num_iterations(self) -> int:
        """Number of outer training iterations to reach total_env_steps."""
        return self.total_env_steps // self.batch_size

    @property
    def num_updates(self) -> int:
        """Total number of gradient steps across the whole run.

        Used to build the linear learning-rate schedule. This is the maximum
        (KL early stopping can make the realized count smaller).
        """
        return self.num_iterations * self.update_epochs * self.num_minibatches

    @classmethod
    def from_yaml(cls, *paths: str, **overrides) -> "Config":
        merged: dict = {}
        for path in paths:
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            merged.update(data)
        merged.update(overrides)

        valid = {f.name for f in fields(cls)}
        unknown = set(merged) - valid
        if unknown:
            raise ValueError(f"unknown config keys in YAML/overrides: {sorted(unknown)}")

        for key in ("hidden_sizes", "value_hidden_sizes"):
            if key in merged and merged[key] is not None:
                merged[key] = tuple(merged[key])

        return cls(**merged)


DEFAULT_CONFIG = Config()
