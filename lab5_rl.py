"""
Lab 5 - Reinforcement Learning and Deep RL.

Covers:
  Part I   - tabular Q-learning (NumPy) on a 5x5 warehouse.
  Part II  - DQN (PyTorch) with replay buffer and target network, same env.
  Part III - two-robot DQN with collision avoidance (joint state and action).

Run `python lab5_rl.py` to execute every task in order and dump plots to
PNG files in the working directory.  Seeds and hyperparameters follow the
lab PDF exactly.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Environment shared by every task
# ---------------------------------------------------------------------------
GRID_H, GRID_W = 5, 5
OBSTACLES = {(0, 2), (1, 2), (3, 2), (4, 2)}
START, GOAL = (2, 0), (2, 4)
ACTIONS = {0: (-1, 0),   # up
           1: ( 1, 0),   # down
           2: ( 0,-1),   # left
           3: ( 0, 1),   # right
           4: ( 0, 0)}   # wait
N_ACTIONS = 5
MAX_STEPS = 40
GAMMA = 0.95


def in_grid(pos):
    r, c = pos
    return 0 <= r < GRID_H and 0 <= c < GRID_W


def step_single(pos: Tuple[int, int], action: int):
    """Returns (next_pos, reward, terminated, truncated_hint, invalid_move).
    truncated_hint is not set here; the caller tracks steps."""
    dr, dc = ACTIONS[action]
    nxt = (pos[0] + dr, pos[1] + dc)
    invalid = (not in_grid(nxt)) or (nxt in OBSTACLES)
    if invalid:
        return pos, -1.0, False, False, True
    if nxt == GOAL:
        return nxt, 10.0, True, False, False
    return nxt, -0.1, False, False, False


# ---------------------------------------------------------------------------
# Task 4 (part): environment tests
# ---------------------------------------------------------------------------
def test_environment():
    print("=" * 68)
    print("Task 4  --  Environment tests (no learner)")
    print("=" * 68)
    cases = [
        ((0, 0), 0, (0, 0), -1.0, False),   # up into boundary
        ((1, 1), 3, (1, 1), -1.0, False),   # right into obstacle (1,2)
        ((2, 1), 3, (2, 2), -0.1, False),   # right into doorway
        ((2, 1), 4, (2, 1), -0.1, False),   # wait
        ((2, 3), 3, (2, 4), 10.0, True),    # reach goal
    ]
    for pos, a, want_pos, want_r, want_term in cases:
        got_pos, got_r, got_term, _, _ = step_single(pos, a)
        ok = (got_pos == want_pos and abs(got_r - want_r) < 1e-9
              and got_term == want_term)
        print(f"  {pos} action={a} -> pos={got_pos} r={got_r:+.1f} "
              f"term={got_term}  {'OK' if ok else 'FAIL'}")


# ---------------------------------------------------------------------------
# Task 4 (part): synthetic Q-update test
# ---------------------------------------------------------------------------
def test_q_update():
    print("\n" + "=" * 68)
    print("Task 4  --  Synthetic Q-update tests")
    print("=" * 68)
    alpha, gamma = 0.2, 0.95
    Q_sa = 0.4
    for label, r, max_next, terminal in [
        ("non-terminal, r=1, maxQ'=2", 1.0, 2.0, False),
        ("terminal,     r=5",         5.0, 2.0, True),
        ("truncated,    r=1, maxQ'=2", 1.0, 2.0, False),  # bootstraps anyway
    ]:
        target = r if terminal else r + gamma * max_next
        new = Q_sa + alpha * (target - Q_sa)
        print(f"  {label:38s}  target={target:+.3f}  Q_new={new:+.4f}")
    print("  Expected hand values:")
    print("    non-terminal: target = 1 + 0.95*2 = 2.90, Q_new = 0.4 + 0.2*2.5 = 0.9000")
    print("    terminal:     target = 5.00, Q_new = 0.4 + 0.2*4.6 = 1.3200")
    print("    truncated:    same as non-terminal because truncation also bootstraps")


# ---------------------------------------------------------------------------
# Part I: Tabular Q-learning
# ---------------------------------------------------------------------------
def state_idx(pos):
    return 5 * pos[0] + pos[1]


def train_qtable(episodes=1500, alpha=0.2, eps_decay_end=1200, seed=7):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    Q = np.zeros((25, N_ACTIONS))
    returns, successes = [], []

    for ep in range(episodes):
        eps = max(0.05, 1.0 - (1.0 - 0.05) * ep / eps_decay_end)
        pos = START
        ep_ret, reached = 0.0, False
        for step in range(MAX_STEPS):
            s = state_idx(pos)
            if rng.random() < eps:
                a = rng.randrange(N_ACTIONS)
            else:
                qvals = Q[s]
                best = np.flatnonzero(qvals == qvals.max())
                a = int(np_rng.choice(best))
            nxt, r, term, _, _ = step_single(pos, a)
            s2 = state_idx(nxt)
            truncated = (step == MAX_STEPS - 1) and not term
            if term:
                target = r
            else:
                target = r + GAMMA * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            ep_ret += r
            pos = nxt
            if term:
                reached = True
                break
        returns.append(ep_ret)
        successes.append(1.0 if reached else 0.0)

    return Q, np.array(returns), np.array(successes)


def greedy_rollout(Q, start=START, max_steps=MAX_STEPS, seed=7):
    """Deterministic greedy trajectory (fixed tie-break = lowest action index)."""
    pos = start
    path = [pos]
    invalid = 0
    for _ in range(max_steps):
        s = state_idx(pos)
        a = int(np.argmax(Q[s]))                       # deterministic tie-break
        nxt, r, term, _, inv = step_single(pos, a)
        if inv:
            invalid += 1
        path.append(nxt)
        pos = nxt
        if term:
            return path, True, invalid
    return path, False, invalid


def random_rollouts(n=100, seed=7):
    rng = random.Random(seed)
    succ = tout = inv = 0
    steps_succ = []
    for _ in range(n):
        pos = START
        ok = False
        steps = 0
        for step in range(MAX_STEPS):
            a = rng.randrange(N_ACTIONS)
            nxt, r, term, _, invalid = step_single(pos, a)
            if invalid:
                inv += 1
            pos = nxt
            steps += 1
            if term:
                succ += 1
                steps_succ.append(steps)
                ok = True
                break
        if not ok:
            tout += 1
    mean_steps = sum(steps_succ) / len(steps_succ) if steps_succ else float('nan')
    return succ, tout, inv, mean_steps


def moving_avg(xs, w):
    if len(xs) < w:
        return xs
    c = np.convolve(xs, np.ones(w) / w, mode="valid")
    return c


def part_I():
    print("\n" + "=" * 68)
    print("PART I  --  Tabular Q-learning")
    print("=" * 68)
    Q, rets, succs = train_qtable()
    print(f"trained 1500 episodes, mean return (last 100) = {rets[-100:].mean():+.2f}, "
          f"success (last 100) = {succs[-100:].mean():.2f}")

    path, ok, invalid = greedy_rollout(Q)
    print(f"Greedy trajectory: {path}")
    print(f"  reached goal: {ok}   length: {len(path)-1}   invalid moves: {invalid}")

    rsucc, rtout, rinv, rsteps = random_rollouts(100)
    print(f"\nRandom policy over 100 rollouts:")
    print(f"  success={rsucc}/100   timeouts={rtout}/100   invalid moves={rinv}  "
          f"mean steps on success={rsteps}")

    # Plot training curves
    w = 50
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(moving_avg(rets, w)); ax[0].set_title(f"Q-table return (MA={w})")
    ax[0].set_xlabel("episode"); ax[0].set_ylabel("return")
    ax[1].plot(moving_avg(succs, w)); ax[1].set_title(f"Q-table success (MA={w})")
    ax[1].set_xlabel("episode"); ax[1].set_ylabel("success rate")
    plt.tight_layout(); plt.savefig("lab5_qtable_training.png", dpi=120); plt.close()
    print("saved: lab5_qtable_training.png")

    return Q


# ---------------------------------------------------------------------------
# Part II: DQN
# ---------------------------------------------------------------------------
def one_hot_cell(pos, size=25):
    v = np.zeros(size, dtype=np.float32)
    v[5 * pos[0] + pos[1]] = 1.0
    return v


class QNet(nn.Module):
    def __init__(self, in_dim=25, out_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 64),     nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.net(x)


@dataclass
class Transition:
    s: np.ndarray; a: int; r: float; s2: np.ndarray; done: float


class Replay:
    def __init__(self, cap):
        self.buf = deque(maxlen=cap)

    def push(self, *args):
        self.buf.append(Transition(*args))

    def sample(self, n, rng):
        idx = rng.choice(len(self.buf), n, replace=False)
        batch = [self.buf[i] for i in idx]
        s  = torch.from_numpy(np.stack([t.s  for t in batch]))
        s2 = torch.from_numpy(np.stack([t.s2 for t in batch]))
        a  = torch.tensor([t.a for t in batch], dtype=torch.long)
        r  = torch.tensor([t.r for t in batch], dtype=torch.float32)
        d  = torch.tensor([t.done for t in batch], dtype=torch.float32)
        return s, a, r, s2, d


def dqn_loss_sanity():
    print("\n" + "=" * 68)
    print("Task 6  --  DQN loss sanity checks")
    print("=" * 68)
    torch.manual_seed(7)
    net = QNet()
    tgt = QNet(); tgt.load_state_dict(net.state_dict())
    s = torch.from_numpy(one_hot_cell((2, 1))).unsqueeze(0)
    s2 = torch.from_numpy(one_hot_cell((2, 2))).unsqueeze(0)

    # Force the target-network's max next Q to 2.0 by overwriting its last layer
    with torch.no_grad():
        for p in tgt.parameters(): p.zero_()
        tgt.net[-1].bias.fill_(2.0)      # every output = 2.0

    for label, r, done in [("non-terminal", 1.0, 0.0),
                           ("terminal    ", 5.0, 1.0),
                           ("truncated   ", 1.0, 0.0)]:
        with torch.no_grad():
            max_next = tgt(s2).max(dim=1).values
            y = r + GAMMA * (1 - done) * max_next
        a = 3  # 'right'
        q_sa = net(s).gather(1, torch.tensor([[a]])).squeeze()
        loss = F.mse_loss(q_sa, y)
        expected = r if done else r + GAMMA * 2.0
        print(f"  {label}  r={r:+.1f}  target={y.item():+.3f} "
              f"(expected {expected:+.3f})  loss={loss.item():+.4f}")


def train_dqn_single(steps=12_000, seed=7):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed)
    net = QNet(); tgt = QNet(); tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = Replay(20_000)

    pos = START
    ep_ret, ep_rets, ep_succs = 0.0, [], []
    ep_len, learn_steps = 0, 0

    for t in range(steps):
        eps = max(0.05, 1.0 - (1.0 - 0.05) * t / (0.8 * steps))
        s = one_hot_cell(pos)
        if random.random() < eps:
            a = random.randrange(N_ACTIONS)
        else:
            with torch.no_grad():
                a = int(net(torch.from_numpy(s).unsqueeze(0)).argmax().item())
        nxt, r, term, _, _ = step_single(pos, a)
        ep_len += 1
        truncated = (ep_len >= MAX_STEPS) and not term
        done_flag = 1.0 if term else 0.0            # only true termination
        buf.push(s, a, r, one_hot_cell(nxt), done_flag)
        ep_ret += r
        pos = nxt

        if t >= 500 and t % 4 == 0 and len(buf.buf) >= 64:
            sb, ab, rb, s2b, db = buf.sample(64, rng)
            with torch.no_grad():
                max_next = tgt(s2b).max(dim=1).values
                y = rb + GAMMA * (1 - db) * max_next
            q_sa = net(sb).gather(1, ab.unsqueeze(1)).squeeze()
            loss = F.mse_loss(q_sa, y)
            opt.zero_grad(); loss.backward(); opt.step()
            learn_steps += 1
            if learn_steps % 250 == 0:
                tgt.load_state_dict(net.state_dict())

        if term or truncated:
            ep_rets.append(ep_ret); ep_succs.append(1.0 if term else 0.0)
            ep_ret, ep_len = 0.0, 0
            pos = START

    return net, np.array(ep_rets), np.array(ep_succs)


def greedy_rollout_dqn(net, start=START, max_steps=MAX_STEPS):
    pos = start
    path = [pos]
    invalid = 0
    for _ in range(max_steps):
        with torch.no_grad():
            q = net(torch.from_numpy(one_hot_cell(pos)).unsqueeze(0))
            a = int(q.argmax().item())
        nxt, r, term, _, inv = step_single(pos, a)
        if inv: invalid += 1
        path.append(nxt); pos = nxt
        if term: return path, True, invalid
    return path, False, invalid


def part_II():
    print("\n" + "=" * 68)
    print("PART II  --  DQN (single robot)")
    print("=" * 68)
    dqn_loss_sanity()

    net, rets, succs = train_dqn_single(steps=12_000)
    print(f"DQN trained, episodes = {len(rets)}, "
          f"last-100 success rate = {succs[-100:].mean() if len(succs)>=100 else succs.mean():.2f}")
    path, ok, invalid = greedy_rollout_dqn(net)
    print(f"DQN greedy trajectory: {path}")
    print(f"  reached goal: {ok}   length: {len(path)-1}   invalid moves: {invalid}")

    w = min(50, max(1, len(rets)//4))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(moving_avg(rets, w)); ax[0].set_title(f"DQN episode return (MA={w})")
    ax[1].plot(moving_avg(succs, w)); ax[1].set_title(f"DQN episode success (MA={w})")
    plt.tight_layout(); plt.savefig("lab5_dqn_training.png", dpi=120); plt.close()
    print("saved: lab5_dqn_training.png")

    return net


# ---------------------------------------------------------------------------
# Part III: Two-robot joint controller
# ---------------------------------------------------------------------------
GOAL_A, GOAL_B = (2, 4), (2, 0)
START_A, START_B = (2, 0), (2, 4)


def two_robot_step(posA, posB, aA, aB, at_goal_A, at_goal_B):
    """Apply joint action. Returns (newA, newB, reward, terminated,
    collided, invalid_count, newly_arrived_count, both_arrived)."""
    def proposed(pos, a, is_at_goal):
        if is_at_goal:
            return pos, False               # stays, no invalidity
        dr, dc = ACTIONS[a]
        nxt = (pos[0] + dr, pos[1] + dc)
        invalid = (not in_grid(nxt)) or (nxt in OBSTACLES)
        if invalid:
            return pos, True
        return nxt, False

    newA, invA = proposed(posA, aA, at_goal_A)
    newB, invB = proposed(posB, aB, at_goal_B)

    # Collision checks
    same_cell = newA == newB
    swap = (newA == posB) and (newB == posA)
    if same_cell or swap:
        return posA, posB, -10.0, True, True, int(invA) + int(invB), 0, False

    # Compute arrivals (first arrival only)
    newly_A = (not at_goal_A) and (newA == GOAL_A)
    newly_B = (not at_goal_B) and (newB == GOAL_B)
    k = int(newly_A) + int(newly_B)
    at_goal_A_next = at_goal_A or newly_A
    at_goal_B_next = at_goal_B or newly_B
    both = at_goal_A_next and at_goal_B_next

    b = int(invA) + int(invB)
    reward = -0.1 - b + 5 * k + 5 * (1 if both else 0)
    terminated = both
    return newA, newB, reward, terminated, False, b, k, both


def test_two_robot():
    print("\n" + "=" * 68)
    print("Task 7  --  Two-robot environment tests")
    print("=" * 68)
    cases = [
        # posA, posB, aA, aB, expected description
        ((2,1), (2,3), 3, 2, "both into (2,2) - same-cell collision"),
        ((2,1), (2,2), 3, 2, "swap: A->2,2 while B->2,1 - swap collision"),
        ((2,1), (2,2), 3, 3, "B leaves (2,2), A enters it - allowed"),
        ((2,1), (2,2), 0, 4, "A up to (1,1), B waits at (2,2) - allowed"),
    ]
    for posA, posB, aA, aB, desc in cases:
        nA, nB, r, term, coll, b, k, both = two_robot_step(
            posA, posB, aA, aB, False, False)
        print(f"  {posA} {posB}  aA={aA} aB={aB}:")
        print(f"    -> A={nA} B={nB} r={r:+.2f} term={term} collided={coll}   ({desc})")


class JointQNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(50, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 25),
        )

    def forward(self, x): return self.net(x)


def joint_obs(posA, posB):
    return np.concatenate([one_hot_cell(posA), one_hot_cell(posB)])


def train_dqn_joint(steps=60_000, seed=7):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed)
    net = JointQNet(); tgt = JointQNet(); tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = Replay(20_000)

    posA, posB = START_A, START_B
    at_A = at_B = False
    ep_ret, ep_rets, ep_succs = 0.0, [], []
    ep_len, learn_steps = 0, 0

    for t in range(steps):
        eps = max(0.05, 1.0 - (1.0 - 0.05) * t / (0.8 * steps))
        s = joint_obs(posA, posB)
        if random.random() < eps:
            j = random.randrange(25)
        else:
            with torch.no_grad():
                j = int(net(torch.from_numpy(s).unsqueeze(0)).argmax().item())
        aA, aB = divmod(j, 5)
        nA, nB, r, term, coll, b, k, both = two_robot_step(
            posA, posB, aA, aB, at_A, at_B)
        at_A_next = at_A or (nA == GOAL_A and not at_A)
        at_B_next = at_B or (nB == GOAL_B and not at_B)
        ep_len += 1
        truncated = (ep_len >= MAX_STEPS) and not term
        done_flag = 1.0 if term or coll else 0.0

        s2 = joint_obs(nA, nB)
        buf.push(s, j, r, s2, done_flag)
        ep_ret += r
        posA, posB, at_A, at_B = nA, nB, at_A_next, at_B_next

        if t >= 500 and t % 4 == 0 and len(buf.buf) >= 64:
            sb, ab, rb, s2b, db = buf.sample(64, rng)
            with torch.no_grad():
                max_next = tgt(s2b).max(dim=1).values
                y = rb + GAMMA * (1 - db) * max_next
            q_sa = net(sb).gather(1, ab.unsqueeze(1)).squeeze()
            loss = F.mse_loss(q_sa, y)
            opt.zero_grad(); loss.backward(); opt.step()
            learn_steps += 1
            if learn_steps % 250 == 0:
                tgt.load_state_dict(net.state_dict())

        if term or coll or truncated:
            ep_rets.append(ep_ret); ep_succs.append(1.0 if term else 0.0)
            ep_ret, ep_len = 0.0, 0
            posA, posB = START_A, START_B
            at_A = at_B = False

    return net, np.array(ep_rets), np.array(ep_succs)


def greedy_rollout_joint(net, startA=START_A, startB=START_B, max_steps=MAX_STEPS):
    posA, posB = startA, startB
    at_A = at_B = False
    hist = [(posA, posB)]
    invalid = collisions = 0
    for _ in range(max_steps):
        s = joint_obs(posA, posB)
        with torch.no_grad():
            j = int(net(torch.from_numpy(s).unsqueeze(0)).argmax().item())
        aA, aB = divmod(j, 5)
        nA, nB, r, term, coll, b, k, both = two_robot_step(
            posA, posB, aA, aB, at_A, at_B)
        at_A = at_A or (nA == GOAL_A and not at_A)
        at_B = at_B or (nB == GOAL_B and not at_B)
        invalid += b
        if coll: collisions += 1
        hist.append((nA, nB))
        posA, posB = nA, nB
        if term or coll:
            return hist, term, coll, invalid
    return hist, False, False, invalid


def part_III():
    print("\n" + "=" * 68)
    print("PART III  --  Two robots + collision avoidance (DQN)")
    print("=" * 68)
    test_two_robot()

    net, rets, succs = train_dqn_joint(steps=60_000)
    last = succs[-100:] if len(succs) >= 100 else succs
    print(f"joint DQN trained, episodes = {len(rets)}, "
          f"last-100 success rate = {last.mean():.2f}")

    hist, ok, coll, invalid = greedy_rollout_joint(net)
    print("joint greedy rollout:")
    for t, (A, B) in enumerate(hist):
        print(f"  t={t:2d}  A={A}  B={B}")
    print(f"  reached-both={ok}  collision={coll}  invalid moves={invalid}")

    w = min(50, max(1, len(rets)//4))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(moving_avg(rets, w)); ax[0].set_title(f"Joint DQN return (MA={w})")
    ax[1].plot(moving_avg(succs, w)); ax[1].set_title(f"Joint DQN success (MA={w})")
    plt.tight_layout(); plt.savefig("lab5_joint_dqn_training.png", dpi=120); plt.close()
    print("saved: lab5_joint_dqn_training.png")

    return net


# ---------------------------------------------------------------------------
# Task 8: additional-start generalisation checks
# ---------------------------------------------------------------------------
def task_8(Q, net_single, net_joint):
    print("\n" + "=" * 68)
    print("Task 8  --  Additional-start evaluation")
    print("=" * 68)
    # Q-table from (0,0)
    path, ok, _ = greedy_rollout(Q, start=(0, 0))
    print(f"Q-table from (0,0):  reached={ok}  len={len(path)-1}  path={path}")
    # DQN from (0,0)
    path, ok, _ = greedy_rollout_dqn(net_single, start=(0, 0))
    print(f"DQN     from (0,0):  reached={ok}  len={len(path)-1}  path={path}")
    # Joint DQN from A=(0,0), B=(4,4)
    hist, ok, coll, inv = greedy_rollout_joint(net_joint, (0, 0), (4, 4))
    print(f"Joint DQN from A=(0,0) B=(4,4): both-reached={ok} collision={coll} "
          f"invalid={inv} length={len(hist)-1}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_environment()
    test_q_update()
    Q = part_I()
    net_s = part_II()
    net_j = part_III()
    task_8(Q, net_s, net_j)
    print("\nAll parts complete.  Plots saved as PNG files in the working directory.")
