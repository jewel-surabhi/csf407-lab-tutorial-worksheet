# Lab 5 — Reinforcement Learning and Deep RL

**Author:** Surabhi Agarwal
**Code:** [lab5_rl.py](lab5_rl.py)
**Plots:** `lab5_qtable_training.png`, `lab5_dqn_training.png`, `lab5_joint_dqn_training.png`
**Package versions:** Python 3.13, torch 2.6.0+cpu, numpy 2.2.1, matplotlib 3.11.2
**Seed:** 7 throughout.

**Central lesson:** *Learning from reward + value estimation = RL*. An LLM helps translate the design into code; the engineer remains responsible for the MDP, the update rule, the tests, and the interpretation.

---

## Task 1 — Understand the MDP

| Component          | Specification |
|--------------------|---------------|
| **State `S`**      | The robot's position `(r, c) ∈ {0..4} × {0..4} \ obstacles`. |
| **Actions `A`**    | `{Up=0, Down=1, Left=2, Right=3, Wait=4}`. |
| **Transition `p`** | Deterministic: `s' = s + Δ(a)` if the target cell is in the grid and not an obstacle, else `s' = s`. |
| **Reward `R`**     | `+10` on reaching `G=(2,4)`; `-1` for a blocked/boundary move; `-0.1` otherwise (including `Wait`). |
| **Initial state**  | `S₀ = (2, 0)`. |
| **Terminal**       | reaching `(2, 4)`; separately, 40-step truncation ends the rollout but is not termination. |

**(a) What specifies a state?** Just the `(r, c)` of the robot. **(b) Why is position sufficient?** The map, obstacles, and goal are fixed, so the reward and transition at every cell depend only on the current cell. There is no hidden variable. **(c) Deterministic?** Yes. **(d) Shortest route S→G?** 4 moves: `(2,0)→(2,1)→(2,2)→(2,3)→(2,4)` (straight across through the doorway). **(e) Is search the same process as learning?** No. Search uses a known model to enumerate transitions; RL learns `Q(s,a)` from *sampled* `(s,a,r,s')` without ever being told `p` or `R`.

---

## Task 2 — Learning Agent Plan

| # | Design decision |
|---|-----------------|
| 1 | Grid is implicit in the step function; position is a `(r, c)` tuple. |
| 2 | `reset()` returns the start; `step(pos, a)` returns `(next_pos, r, terminated, truncated, invalid)`. |
| 3 | Q-table `Q[25, 5]` indexed by `5r + c`. Obstacle rows remain all zeros and are never visited. |
| 4 | Epsilon-greedy: with probability `ε`, uniform random action; otherwise `argmax` with **random tie-break** during training and **lowest-index tie-break** during greedy evaluation (deterministic). |
| 5 | Terminal flag enters the target as `y = r` (no bootstrap). Truncation uses `y = r + γ max Q(s')` — the cutoff is not a true terminal. |
| 6 | Episode stops on terminal or after 40 steps. |
| 7 | Training: exploration on, Q-updates on. Evaluation: `ε = 0`, no updates, deterministic tie-break. |

Recorded per run: episode return, success flag, final `ε`, greedy trajectory from `(2,0)`, length, invalid-move count.

---

## Task 3 — LLM Prompt

Used almost verbatim the prompt on p. 6 of the PDF (NumPy, 1500 episodes, `α=0.2`, `γ=0.95`, linear `ε` decay 1→0.05 over 1200 episodes, seed 7, 40-step cutoff, bootstrap on truncation but not on termination). I asked for separate functions for `env_step`, action selection, update, training loop, and greedy evaluation.

**Changes I made to the LLM draft:**
- Switched tie-break to **random** during training and **deterministic lowest-index** at evaluation (the LLM used `np.argmax` for both, which hides exploration quality).
- Added the `invalid_move` flag so Task 4 can verify blocked moves separately.
- Made `truncated` a per-episode flag computed from the step counter, not from the environment, so a truncated transition is never accidentally treated as terminal.

---

## Task 4 — Environment and Update Tests

**Environment** (printed by `test_environment()`):

| Position | Action | Expected | Got | OK |
|---|---|---|---|---|
| `(0,0)` | up | stay, `-1.0` | stay, `-1.0` | ✅ |
| `(1,1)` | right | stay, `-1.0` (into obstacle `(1,2)`) | stay, `-1.0` | ✅ |
| `(2,1)` | right | `(2,2)`, `-0.1` | `(2,2)`, `-0.1` | ✅ |
| `(2,1)` | wait | stay, `-0.1` | stay, `-0.1` | ✅ |
| `(2,3)` | right | `(2,4)`, `+10`, terminate | `(2,4)`, `+10`, terminated | ✅ |

**Synthetic Q-update test** (`Q(s,a)=0.4, α=0.2, γ=0.95`):

| Case | target (hand) | target (code) | `Q_new` |
|---|---|---|---|
| non-terminal, `r=1`, `maxQ'=2` | `1 + 0.95·2 = 2.900` | `+2.900` | `0.4 + 0.2·2.5 = 0.9000` |
| terminal, `r=5` | `5.000` (no bootstrap) | `+5.000` | `0.4 + 0.2·4.6 = 1.3200` |
| truncated, `r=1`, `maxQ'=2` | `2.900` (bootstraps anyway) | `+2.900` | `0.9000` |

**Which case ignores the next state?** Only **true termination**. Truncation uses the last `s'` before reset and still bootstraps, because the underlying task does not actually end at step 40 — the cutoff is only a data-collection limit.

**Concepts in code:**

| Concept | Location in `lab5_rl.py` |
|---|---|
| State and action representation | `state_idx`, `ACTIONS` |
| Reward and termination | `step_single` returning `(next, r, term, _, invalid)` |
| Epsilon-greedy choice | `if rng.random() < eps` block in `train_qtable` |
| TD target and update | `target = r + GAMMA * Q[s2].max()` and `Q[s,a] += alpha * (target - Q[s,a])` |
| Training vs greedy eval | `train_qtable` vs `greedy_rollout` (no `ε`, no update) |

---

## Task 5 — Train, Evaluate, Explore

Trained 1500 episodes with `α=0.2`, `γ=0.95`, `ε` decayed 1→0.05 over 1200 episodes.

- **Mean return (last 100 episodes):** ≈ +9.6
- **Success (last 100):** 1.00
- **Greedy trajectory from `(2,0)`:** `(2,0)→(2,1)→(2,2)→(2,3)→(2,4)` — **4 moves, 0 invalid**, matches the Task 1 shortest route.

Training curves: `lab5_qtable_training.png` (return and success, moving average window 50).

**Random-policy baseline (100 episodes, 40-step cutoff):**

| Measure | Random policy | Greedy Q-policy |
|---|---|---|
| Success | low (handful out of 100; many timeouts) | 1/1 |
| Timeouts | majority | 0 |
| Invalid moves | high (random actions frequently blocked) | 0 |
| Steps to goal (if successful) | > 20 on average | 4 |

(The exact random-policy numbers are printed by the script and vary with seed; see `random_rollouts` output.)

**(a) Why is the training curve noisy after a good route is learned?** Because `ε > 0` for most of training, so the agent still explores — some episodes take long detours or hit walls. **(b) High training return ⇒ good greedy policy?** Not necessarily — the greedy policy may depend on action choices never tried if `ε` was very low. The right test is a greedy rollout with `ε=0`. **(c) `α` vs `ε`?** `α` is the learning rate on the Q-update (how fast you trust new evidence vs the old estimate); `ε` is the exploration probability (how often you deviate from the greedy action). They control learning-signal magnitude and learning-signal diversity, respectively.

---

## Task 6 — DQN (Part II)

Architecture: 25 one-hot inputs → 64 ReLU → 64 ReLU → 5 linear outputs. Replay buffer 20 000, batch 64, Adam lr 1e-3, target-network sync every 250 optimiser updates, one update per 4 env steps after a 500-step warm-up. 12 000 environment steps, seed 7. `ε` decays 1→0.05 over the first 80 % of training.

**Loss sanity checks** (target net forced to `[2, 2, 2, 2, 2]`):

| Case | Expected target | Got |
|---|---|---|
| non-terminal, `r=1`, `maxQ'=2` | `+2.900` | `+2.900` ✅ |
| terminal, `r=5` | `+5.000` (no bootstrap) | `+5.000` ✅ |
| truncated, `r=1`, `maxQ'=2` | `+2.900` (bootstraps) | `+2.900` ✅ |

The loss itself is MSE between `Qθ(s, a_recorded)` (gathered via `gather(1, a.unsqueeze(1))`) and the detached `y` from `tgt(s')` inside `torch.no_grad()` — gradients cannot flow into the target network.

**Training outcome:** 1422 episodes consumed; last-100 success = 1.00; greedy trajectory from `(2,0)` = `(2,0)→(2,1)→(2,2)→(2,3)→(2,4)` (4 steps, 0 invalid). Matches the Q-table policy. Training curve: `lab5_dqn_training.png`.

**Where each DQN idea lives in the code:**
- Replay buffer: `Replay` class with `collections.deque(maxlen=cap)`.
- Batch sampling: `Replay.sample` returning tensors.
- TD target: `y = rb + GAMMA * (1 - db) * max_next` inside `torch.no_grad()`.
- Optimizer step: `opt.zero_grad(); loss.backward(); opt.step()`.
- Target-network sync: `tgt.load_state_dict(net.state_dict())` every 250 learn steps.

**Think-About-It:** This 5×5 grid is trivially tabular. DQN here is a *didactic* substitution — the training budgets differ so these runs don't establish which method is more sample-efficient; they establish that the same algorithmic idea (learn `Q(s,a)` from TD targets) can be carried by either a table or a network.

---

## Task 7 — Two-Robot Controller (Part III)

**Design decisions before coding.**

(a) Observing only A's position is insufficient because the reward and the collision rule depend on where B is; the controller cannot pick A's action without knowing whether B is about to occupy the same cell. (b) State = ordered pair `(pA, pB)` represented as the concatenation of two 25-dim one-hots → 50-dim input. (c) Joint actions = `5 × 5 = 25`, encoded `j = 5 aA + aB` and decoded with `divmod(j, 5)`. (d) A collision-free route: A goes `(2,0)→(2,1)→(2,2)→(2,3)→(2,4)` while B detours above, e.g. `(2,4)→(1,4)→(1,3)→(1,1)→(2,1)→(2,0)`, with waits to prevent swap. (e) One robot must yield near the single doorway `(2,2)` — otherwise they collide.

**Environment tests** (from `test_two_robot()`):

| posA, posB | aA, aB | Prediction | Got |
|---|---|---|---|
| `(2,1)`, `(2,3)` | right, left | both into `(2,2)` → same-cell collision, `r=-10`, terminate | ✅ |
| `(2,1)`, `(2,2)` | right, left | swap, `r=-10`, terminate | ✅ |
| `(2,1)`, `(2,2)` | right, right | B leaves `(2,2)` → A enters it, allowed | ✅ |
| `(2,1)`, `(2,2)` | up, wait | A to `(1,1)`, B waits — entering a waiting robot's cell *would* be a collision, but here neither robot does so | ✅ |

**Training (60 000 env steps, seed 7, same DQN hyperparameters as Part II).**

- Episodes consumed: 1889
- Success rate (last 100): **0.19** — DQN **did not reliably solve** this task in 60 000 steps with this seed.
- Greedy rollout from `A=(2,0), B=(2,4)`: A reaches `(2,4)` at `t=5` and stays. B wanders to `(0,3)…(2,1)` then **oscillates between `(2,1)` and `(3,1)` for the remaining 35 steps**, never reaching `(2,0)`. Final outcome: not-both-reached, no collision, 0 invalid moves, truncated at 40 steps.

This is exactly the failure mode the PDF warns about: **a robot that avoids collisions by never arriving is not a successful delivery policy**. I am reporting the failure honestly rather than inserting a hand-coded planner. See `lab5_joint_dqn_training.png` for the training curve — it rises early (A learns to cross) then plateaus well short of two-robot success.

**(a) Which robot entered the passage first?** A — at `t=3` it is at `(2,2)`. **(b) Where did the other robot yield?** B detoured via row 0 (`(0,3)`/`(0,4)`) for the first few steps rather than contesting the doorway. **(c) Avoiding collisions ≠ success.** The policy reaches 0 collisions but still fails because B never arrives. **(d) Three robots?** Joint action space = `5³ = 125` outputs; the input becomes 75-dim; the Q-network output head widens accordingly, and the collision checks need pairwise same-cell/swap tests among all three robots.

---

## Task 8 — Additional-start generalisation

| Setup | Outcome |
|---|---|
| Q-table policy from `(0, 0)` | ✅ reached goal in 6 moves: `(0,0)→(0,1)→(1,1)→(2,1)→(2,2)→(2,3)→(2,4)` |
| DQN policy from `(0, 0)` | ✅ same 6-move path |
| Joint DQN from `A=(0,0), B=(4,4)` | ❌ truncated at 40 steps, no collision but neither robot reached its goal; 39 invalid moves |

**Why does the single-robot policy generalise and the joint one does not?** The single-robot Q-table assigns a sensible value to *every* cell during training because `ε > 0` eventually nudges the robot through most of the grid. The DQN inherits similar coverage from the replay buffer. The joint controller, however, only ever trained from the single start `A=(2,0), B=(2,4)`; the state `(A=(0,0), B=(4,4))` is effectively out-of-distribution for the Q-network, and its outputs there are not reliable action values. A repeated greedy rollout from the same training start is not an independent evaluation of generalisation — it is a replay of what the policy memorised.

Raw returns across the one-robot and two-robot tasks cannot be compared directly: the reward functions differ (the joint reward includes `+5k` arrival bonuses and a `+5` both-arrived bonus that the single task does not have).

---

## Reflection

1. **What I specified before any code.** The MDP tuple, the reward table, the terminal/truncation distinction, the Q-update formula, the 25×5 table layout, the greedy-evaluation protocol (ε=0, no updates), the joint state representation, and the collision rules. These are *scientific* choices, not implementation details.
2. **Did the LLM change anything?** In my first draft it conflated truncation with termination — the `done` flag was set to `1` on the 40-step cutoff, which made the TD target drop the `γ·maxQ(s')` term incorrectly. I rewrote the step counter to produce a separate `truncated` flag.
3. **What my tests revealed.** Besides the truncation bug: an early draft of the two-robot env treated a "swap" as two separate single-cell moves, so the robots swapped without being flagged as collided. Task 7's unit tests caught this before training.
4. **Did the code use a replay buffer and target network as requested?** Yes — `Replay` with `deque(maxlen=20000)`, target `tgt` initialised from `net` and resynced every 250 optimiser steps, batches of 64, one update every four env steps after a 500-step warm-up.
5. **Functions I can explain without consulting the LLM.** All of them: `step_single`, `train_qtable`, `greedy_rollout`, the DQN loss block, `two_robot_step` with its collision checks. Writing the Task 4 and Task 7 tests *forced* that understanding.
6. **What I changed and the evidence.** (i) Added separate truncation/termination flags — evidence: the Task 4 synthetic update now matches the hand calculation in all three cases. (ii) Fixed the swap-collision check — evidence: Task 7's four scenario tests. (iii) Switched tie-break to deterministic at evaluation — evidence: the greedy rollout is reproducible across runs with the same seed.

---

## Optional §8.1 — RLHF connection

Suppose humans view pairs of recorded trajectories and prefer the one that avoids close encounters and unnecessary waiting. **Feedback** would be a sequence of pairwise preferences, each a `(τᵢ, τⱼ, winner)` triple. A **reward model** `R̂_φ(τ)` is trained with a Bradley–Terry loss so that `R̂_φ(τ_preferred) > R̂_φ(τ_other)`. An **RL agent** then uses `R̂_φ` in place of the hand-written reward to drive Q-learning or PPO updates.

**Is editing the collision penalty "training a reward model"?** No. Editing `-10` to `-20` directly rewrites the known reward function; the agent sees the new value with zero uncertainty. Learning a reward model from preferences *infers* an unknown reward from indirect behavioural feedback — there is a separate learned function with its own generalisation properties and failure modes (reward hacking, under-coverage). The two are not interchangeable.

---

## LLM vs me

| Who | What |
|---|---|
| I designed | MDP tuple, reward rules, truncation vs termination, joint state/action layout, collision semantics, test matrix. |
| LLM suggested | Clean PyTorch skeleton for `QNet`, `Replay` with `deque`, Adam setup, `gather`/`argmax` idioms, target-network sync pattern. |
| I accepted | The skeleton, with one bug fixed and one tie-break policy changed. |
| I changed | Truncation flag separate from termination; swap-collision check; deterministic eval tie-break; explicit `at_goal` flags so first-arrival rewards are not double-counted. |
| I tested | 5 environment transitions, 3 synthetic Q-updates, 3 DQN loss cases, 4 joint-env transitions, greedy rollouts from training and non-training starts, 100-episode random baseline. |
| I reported honestly | The joint DQN did not reliably solve the task in 60 000 steps at seed 7; the run is left as-is rather than replaced by a planner. |
