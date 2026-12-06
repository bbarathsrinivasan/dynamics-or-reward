import argparse
import dataclasses
from dataclasses import dataclass


@dataclass
class Config:
    # run
    task: str = "cartpole-swingup"
    seed: int = 0
    out_dir: str = "runs/dense_s0"
    device: str = "auto"
    # schedule (epoch = epoch_steps real env steps)
    epochs: int = 100
    epoch_steps: int = 1000
    episode_len: int = 1000
    init_steps: int = 1000  # uniform-random warmup before the first model fit
    ckpt_every: int = 5  # epochs between checkpoints
    eval_episodes: int = 1  # deterministic-policy episodes on the real env, per epoch
    # models
    n_members: int = 7
    n_elites: int = 5
    model_hidden: int = 200
    model_layers: int = 4
    rew_hidden: int = 0  # reward-model width; 0 = same as model_hidden (lets a control shrink only the dynamics model)
    model_lr: float = 1e-3
    resume: int = 0  # 1 = continue from the latest ckpt_*.pt + buffer in out_dir (after a timeout or crash)
    model_train_freq: int = 250  # env steps between model refits + new rollouts
    model_max_epochs: int = 20
    model_patience: int = 5
    model_batch: int = 256
    model_shared_layers: int = 0  # dynamics ensemble: hidden layers tied across members (0 = standard independent MBPO ensemble)
    # MBPO rollouts
    rollout_batch: int = 10000  # start states branched per refit
    rollout_len_min: int = 1
    rollout_len_max: int = 5
    rollout_sched_epochs: int = 20  # epochs over which length grows min -> max
    model_retain_epochs: int = 1  # how many epochs of model data the model buffer keeps
    # SAC
    sac_hidden: int = 256
    sac_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    utd: int = 10  # SAC updates per real env step
    real_ratio: float = 0.05
    # distance-to-data penalty during training (0 = off): imagined reward minus dist_penalty * max(d - 1, 0), where d is the
    # distance of the imagined next state to the nearest real state, rescaled at every model refit so that 1 = the
    # dist_quantile of the current policy's own imagined states (only the farthest ones are penalised)
    dist_penalty: float = 0.0
    dist_quantile: float = 0.9


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser()
    for f in dataclasses.fields(Config):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return Config(**vars(p.parse_args(argv)))
