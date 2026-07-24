# Cartpole Swing-Up & Balance PPO

**Proximal Policy Optimization** written
from scratch in JAX, trained on two **MuJoCo Playground** cartpole tasks
(Balance and Swing-Up)
via **MuJoCo XLA (MJX)**.

## Training

### a) Single run:

```bash
uv run python main.py --env swingup # CartpoleSwingup
uv run python main.py --env balance # CartpoleBalance

# No wandb, custom steps
uv run python main.py --env swingup --wandb-mode disabled --total-env-steps 100000

# Resume from the latest checkpoint
uv run python main.py --env balance --resume
```

### b) Sweep

```bash
uv run python sweep.py # both envs, seeds 1/2/3 each
uv run python sweep.py --env swingupb # only the swing-up sweep
uv run python sweep.py --env balance # only the balance sweep
```

Requires `WANDB_API_KEY` (read from `.env`)

## Inference

```bash
uv run python simulate.py --env swingup # latest checkpoint
uv run python simulate.py --env swingup --best # best checkpoint
uv run python simulate.py --env balance --step 500000 --episodes 5 --out rollout.mp4
```