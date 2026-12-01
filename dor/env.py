"""State-based DMC cartpole wrapper with an exact simulator oracle.

Key property: the transition is a pure function of (state, action).
MuJoCo's constraint-solver warm start is *not* part of physics.get_state(), so
we zero it before every step and every set_state. Without that, replaying a
transition from a saved state can differ slightly from the original rollout.

DMC reward depends on the NEXT state and on the control, so the true reward
function is r(s', a): set the simulator to s', set the control to a, call the
task's reward. `reward()` does exactly that and never steps the simulator.
"""
import numpy as np
from dm_control import suite
from dm_control.rl.control import PhysicsError

from dor import features as F

TASKS = tuple(F.TASK_SPECS)


class StateEnv:
    def __init__(self, task="cartpole-swingup", seed=0, episode_len=1000):
        assert task in TASKS, f"task must be one of {TASKS}"
        F.set_task(task)
        domain, name = task.split("-", 1)
        self.task_name = task
        self.env = suite.load(domain, name, task_kwargs={"random": seed})
        self.physics = self.env.physics
        self.task = self.env.task
        self._n_sub = self.env._n_sub_steps  # physics steps per control step
        assert episode_len <= 1000, "DMC time limit is 1000 control steps"
        self.episode_len = episode_len
        self.t = 0
        self.state_dim = F.STATE_DIM
        self.act_dim = F.ACT_DIM
        assert self.physics.get_state().shape[0] == F.STATE_DIM, (task, self.physics.get_state().shape)

    # ---- state access -------------------------------------------------
    def get_state(self):
        return np.array(self.physics.get_state(), dtype=np.float64)

    def set_state(self, s):
        self.physics.set_state(np.asarray(s, dtype=np.float64))
        self.physics.data.qacc_warmstart[:] = 0.0
        self.physics.forward()  # refresh derived quantities (xmat etc.) used by the reward

    # ---- episodes -----------------------------------------------------
    def reset(self):
        self.env.reset()
        self.t = 0
        return self.get_state()

    def _advance(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64).reshape(-1), -1.0, 1.0)
        self.physics.data.qacc_warmstart[:] = 0.0
        self.task.before_step(a, self.physics)
        self.physics.step(self._n_sub)
        self.task.after_step(self.physics)
        self.physics.forward()

    def step(self, a):
        """Real environment step. Returns (next_state, reward, done). done = time limit only."""
        self._advance(a)
        r = float(self.task.get_reward(self.physics))
        self.t += 1
        return self.get_state(), r, self.t >= self.episode_len

    # ---- oracle -------------------------------------------------------
    def reward(self, s_next, a):
        """True reward r(s', a): DMC scores the state reached and the control applied."""
        self.set_state(s_next)
        self.physics.set_control(np.clip(np.asarray(a, dtype=np.float64).reshape(-1), -1.0, 1.0))
        return float(self.task.get_reward(self.physics))

    def true_step(self, s, a):
        """Exact transition from an arbitrary state. Returns (s', r)."""
        self.set_state(s)
        self._advance(a)
        r = float(self.task.get_reward(self.physics))
        return self.get_state(), r

    def sim_step_batch(self, S, A):
        S, A = np.asarray(S), np.asarray(A)
        S2 = np.empty_like(S, dtype=np.float64)
        R = np.empty(len(S), dtype=np.float64)
        for i in range(len(S)):
            S2[i], R[i] = self.true_step(S[i], A[i])
        return S2, R

    def reward_batch(self, S2, A):
        """True reward of (possibly imagined) states. Imagined states can blow up and a policy acting on them can output
        NaN actions; both are sanitised, and a state the simulator rejects as invalid scores 0 (the gap statistics flag
        such rollouts as blown up through the model's own return). self.invalid_rewards counts them."""
        S2, A = np.asarray(S2), np.asarray(A)
        S2 = np.clip(np.nan_to_num(S2, nan=0.0, posinf=1e3, neginf=-1e3), -1e3, 1e3)
        A = np.clip(np.nan_to_num(A, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        out = np.zeros(len(S2), dtype=np.float64)
        for i in range(len(S2)):
            try:
                out[i] = self.reward(S2[i], A[i])
            except PhysicsError:
                self.invalid_rewards = getattr(self, "invalid_rewards", 0) + 1
                self.physics.data.ctrl[:] = 0.0  # never leave a bad control behind for the next state
        return out


def sample_reset_states(task, n, seed):
    """n start states drawn from the task's own reset distribution (fixed by seed)."""
    env = StateEnv(task, seed=seed)
    return np.stack([env.reset() for _ in range(n)])
