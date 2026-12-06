"""Replay buffer for value-based learners (DQN now, NFSP and Rainbow later).

    buf = ReplayBuffer(capacity=200_000, obs_dim=148, n_actions=44, seed=1)
    buf.add(transitions)          # list[Transition], any length
    batch = buf.sample(256)       # dict of torch tensors

A ring of fixed numpy arrays: once full, each new row overwrites the oldest.
Sampling is uniform and seeded, so the same run.seed gives the same batches.

Observations are stored as int8: every number the env produces is a whole
number between -1 and 10, so this is exact and 4x smaller than float32
(~400 bytes a transition with 148 inputs). add() checks this and fails
loudly if the env ever starts producing fractions.
"""
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, n_actions, seed=0):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), np.int8)
        self.next_obs = np.zeros((self.capacity, obs_dim), np.int8)
        self.mask = np.zeros((self.capacity, n_actions), bool)
        self.next_mask = np.zeros((self.capacity, n_actions), bool)
        self.action = np.zeros(self.capacity, np.int64)
        self.reward = np.zeros(self.capacity, np.float32)
        self.terminated = np.zeros(self.capacity, np.float32)
        self.pos = 0     # where the next row goes
        self.size = 0    # rows filled so far (<= capacity)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    @staticmethod
    def _int8(x):
        x = np.asarray(x, np.float32)
        small = x.astype(np.int8)
        if not np.array_equal(small, x):
            raise ValueError("observation has values int8 can't hold exactly (fractions or outside -128..127); "
                             "store observations as float32 in marl/replay.py")
        return small

    def add(self, transitions):
        n = len(transitions)
        if n == 0:
            return
        if n > self.capacity:  # only the newest fit
            transitions = transitions[-self.capacity:]
            n = self.capacity
        idx = (self.pos + np.arange(n)) % self.capacity
        self.obs[idx] = self._int8([t.obs for t in transitions])
        self.next_obs[idx] = self._int8([t.next_obs for t in transitions])
        self.mask[idx] = np.array([t.mask for t in transitions]).astype(bool)
        self.next_mask[idx] = np.array([t.next_mask for t in transitions]).astype(bool)
        self.action[idx] = [t.action for t in transitions]
        self.reward[idx] = [t.reward for t in transitions]
        self.terminated[idx] = [t.terminated for t in transitions]
        # truncated rows need no flag: they bootstrap like any unfinished move
        self.pos = int((self.pos + n) % self.capacity)
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size):
        i = self.rng.integers(self.size, size=batch_size)
        f32 = lambda a: torch.as_tensor(a[i], dtype=torch.float32)
        return dict(obs=f32(self.obs), next_obs=f32(self.next_obs),
                    mask=torch.as_tensor(self.mask[i]), next_mask=torch.as_tensor(self.next_mask[i]),
                    action=torch.as_tensor(self.action[i]), reward=torch.as_tensor(self.reward[i]),
                    terminated=torch.as_tensor(self.terminated[i]))
