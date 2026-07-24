from __future__ import annotations

import os

import jax.numpy as jnp
import orbax.checkpoint as ocp

from structs import PPOState


def make_manager(
    directory: str, max_to_keep: int | None = None
) -> ocp.CheckpointManager:
    options = ocp.CheckpointManagerOptions(max_to_keep=max_to_keep, create=True)
    return ocp.CheckpointManager(os.path.abspath(directory), options=options)


def _payload(state: PPOState, global_step: int, learning_rate: float) -> dict:
    return {
        "state": state,
        "global_step": jnp.asarray(global_step, dtype=jnp.int32),
        "learning_rate": jnp.asarray(learning_rate, dtype=jnp.float32),
    }


def save_state(
    manager: ocp.CheckpointManager,
    global_step: int,
    state: PPOState,
    learning_rate: float,
) -> None:
    payload = _payload(state, global_step, learning_rate)
    manager.save(global_step, args=ocp.args.StandardSave(payload))
    manager.wait_until_finished()


def restore_state(
    manager: ocp.CheckpointManager,
    template_state: PPOState,
    step: int | None = None,
) -> tuple[PPOState, int, float]:
    """
    Args:
        manager: Orbax CheckpointManager
        template_state: Initialized PPOState with the same structure as the saved one
        step: which step to restore; defaults to the latest.
    """
    if step is None:
        step = manager.latest_step()
    if step is None:
        raise FileNotFoundError(
            f"No checkpoint found in {manager.directory}."
        )
    template = _payload(template_state, 0, 0.0)
    restored = manager.restore(step, args=ocp.args.StandardRestore(template))
    return (
        restored["state"],
        int(restored["global_step"]),
        float(restored["learning_rate"]),
    )


def latest_step(manager: ocp.CheckpointManager) -> int | None:
    """The most recent saved step, or None if the directory has no checkpoints."""
    return manager.latest_step()
