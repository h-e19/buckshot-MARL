"""Replay buffers for value-based learners (DQN, NFSP, Rainbow).

    buf = ReplayBuffer(capacity=200_000, obs_dim=148, n_actions=44, seed=1)
    buf.add(transitions)          # list[Transition], any length
    batch = buf.sample(256)       # dict of torch tensors

A ring of fixed numpy arrays: once full, each new row overwrites the oldest.
Sampling is uniform and seeded, so the same run.seed gives the same batches.

`ReservoirBuffer` is the NFSP variant: instead of forgetting old rows it keeps
a uniform sample of the whole run, by replacing a random stored row with
probability capacity / seen. It stores only (obs, mask, action), since the
average policy is a classifier over best-response actions.

`PrioritizedReplayBuffer` is the Rainbow variant: rows are drawn in proportion
to priority**alpha (the learner sets priority to each row's last loss), and
each batch carries importance weights that undo that bias as beta rises to 1.
New rows get the highest priority seen so far, so each is replayed soon. A sum
tree keeps both setting and drawing priorities O(log n). Rows also store their
own discount, since multi-step rows look ahead by different numbers of moves.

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
        return self._rows(self.rng.integers(self.size, size=batch_size))

    def _rows(self, i):
        f32 = lambda a: torch.as_tensor(a[i], dtype=torch.float32)
        return dict(obs=f32(self.obs), next_obs=f32(self.next_obs),
                    mask=torch.as_tensor(self.mask[i]), next_mask=torch.as_tensor(self.next_mask[i]),
                    action=torch.as_tensor(self.action[i]), reward=torch.as_tensor(self.reward[i]),
                    terminated=torch.as_tensor(self.terminated[i]))


class ReservoirBuffer:
    """Uniform sample of (observation, mask, action) rows over a whole run.

    NFSP's average policy imitates the best-response actions.  A ring buffer
    would forget the early game; reservoir sampling instead keeps each row with
    probability `capacity / seen`, so old and new rows stay equally represented.
    Observations are stored as int8 for the same reason as ReplayBuffer.
    """

    def __init__(self, capacity, obs_dim, n_actions, seed=0):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), np.int8)
        self.mask = np.zeros((self.capacity, n_actions), bool)
        self.action = np.zeros(self.capacity, np.int64)
        self.seen = 0                 # rows offered so far (may exceed capacity)
        self.size = 0                 # rows currently stored (<= capacity)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def add(self, transitions):
        """Offer transitions to the reservoir; each is kept with probability capacity/seen."""
        for t in transitions:
            if self.size < self.capacity:
                slot = self.size
            else:
                j = int(self.rng.integers(0, self.seen + 1))
                if j >= self.capacity:
                    self.seen += 1
                    continue
                slot = j
            self.obs[slot] = ReplayBuffer._int8(t.obs)
            self.mask[slot] = np.asarray(t.mask, bool)
            self.action[slot] = int(t.action)
            self.seen += 1
            if self.size < self.capacity:
                self.size += 1

    def sample(self, batch_size):
        if self.size == 0:
            raise ValueError("sample() called on an empty reservoir")
        i = self.rng.integers(self.size, size=batch_size)
        return dict(obs=torch.as_tensor(self.obs[i], dtype=torch.float32),
                    mask=torch.as_tensor(self.mask[i]),
                    action=torch.as_tensor(self.action[i]))


class SumTree:
    """Priorities on the leaves of a binary tree whose inner nodes hold the sums below them.

    Node 1 is the root; node k has children 2k and 2k+1; leaf j is node leaves + j.
    """

    def __init__(self, capacity):
        self.leaves = 1 << max(1, int(capacity - 1).bit_length())
        self.tree = np.zeros(2 * self.leaves)

    def total(self):
        return self.tree[1]

    def get(self, idx):
        return self.tree[np.asarray(idx) + self.leaves]

    def set(self, idx, p):
        node = np.asarray(idx) + self.leaves
        self.tree[node] = p
        while True:  # every touched node is at the same depth, so they reach the root together
            node = np.unique(node // 2)
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
            if node[0] == 1:
                return

    def find(self, u):
        """Leaf for each prefix sum in u (0 <= u < total): walk down, going right past the left sum."""
        node, u = np.ones(len(u), np.int64), np.asarray(u, np.float64).copy()
        while node[0] < self.leaves:
            left = 2 * node
            right = u >= self.tree[left]
            u = np.where(right, u - self.tree[left], u)
            node = np.where(right, left + 1, left)
        return node - self.leaves


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, obs_dim, n_actions, alpha=0.5, eps=1e-6, seed=0):
        super().__init__(capacity, obs_dim, n_actions, seed)
        self.discount = np.ones(self.capacity, np.float32)
        self.tree = SumTree(self.capacity)
        self.alpha, self.eps = alpha, eps
        self.max_priority = 1.0

    def add(self, transitions, discount=None):
        """Store transitions; discount[k] is what row k's look-ahead is multiplied by (default 1)."""
        n = len(transitions)
        if n == 0:
            return
        k = min(n, self.capacity)
        idx = (self.pos + np.arange(k)) % self.capacity  # where ReplayBuffer.add puts the newest k
        super().add(transitions)
        self.discount[idx] = np.ones(n) if discount is None else np.asarray(discount, np.float32)[-k:]
        self.tree.set(idx, self.max_priority ** self.alpha)

    def sample(self, batch_size, beta=1.0):
        """A batch drawn in proportion to priority, one draw from each of batch_size equal slices
        of the total, plus `weight` (importance weights, largest 1) and `index` (for update_priorities)."""
        total = self.tree.total()
        u = (np.arange(batch_size) + self.rng.random(batch_size)) * (total / batch_size)
        i = np.minimum(self.tree.find(np.minimum(u, np.nextafter(total, 0))), self.size - 1)
        w = (self.size * self.tree.get(i) / total) ** -beta
        b = self._rows(i)
        b.update(discount=torch.as_tensor(self.discount[i]),
                 weight=torch.as_tensor(w / w.max(), dtype=torch.float32), index=i)
        return b

    def update_priorities(self, idx, errors):
        p = np.abs(np.asarray(errors, np.float64)) + self.eps
        self.max_priority = max(self.max_priority, float(p.max()))
        self.tree.set(idx, p ** self.alpha)
