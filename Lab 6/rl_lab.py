import random
import sys
from collections import deque

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

print(f"Python:     {sys.version.split()[0]}")
print(f"NumPy:      {np.__version__}")
print(f"Matplotlib: {matplotlib.__version__}")
print(f"PyTorch:    {torch.__version__}")

GRID_SIZE = 5
OBSTACLES = {(0, 2), (1, 2), (3, 2), (4, 2)}
START_SINGLE = (2, 0)
GOAL_SINGLE = (2, 4)

ACTION_DELTAS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
    4: (0, 0),
}
ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right", 4: "Wait"}
GAMMA = 0.95
MAX_STEPS = 40


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pos_to_index(pos: tuple[int, int]) -> int:
    return GRID_SIZE * pos[0] + pos[1]


def encode_single_state(pos: tuple[int, int]) -> np.ndarray:
    vec = np.zeros(GRID_SIZE * GRID_SIZE, dtype=np.float32)
    vec[pos_to_index(pos)] = 1.0
    return vec


def encode_two_robot_state(state: tuple[tuple[int, int], tuple[int, int]]) -> np.ndarray:
    pos_a, pos_b = state
    return np.concatenate([encode_single_state(pos_a), encode_single_state(pos_b)])


def moving_average(values: list[float], window: int = 50) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


class SingleRobotWarehouse:
    def __init__(
        self,
        start: tuple[int, int] = START_SINGLE,
        goal: tuple[int, int] = GOAL_SINGLE,
        max_steps: int = MAX_STEPS,
    ):
        self.default_start = start
        self.goal = goal
        self.max_steps = max_steps
        self.pos = start
        self.steps = 0

    def reset(self, start: tuple[int, int] | None = None) -> tuple[int, int]:
        self.pos = self.default_start if start is None else start
        self.steps = 0
        return self.pos

    def step(self, action: int):
        assert action in ACTION_DELTAS, f"Invalid action code: {action}"
        self.steps += 1
        r, c = self.pos
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc

        out_of_bounds = not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE)
        hit_obstacle = (nr, nc) in OBSTACLES

        if out_of_bounds or hit_obstacle:
            next_pos = self.pos
            reward = -1.0
            terminated = False
            invalid = True
        else:
            next_pos = (nr, nc)
            invalid = False
            if next_pos == self.goal:
                reward = 10.0
                terminated = True
            else:
                reward = -0.1
                terminated = False

        self.pos = next_pos
        truncated = (self.steps >= self.max_steps) and (not terminated)
        return next_pos, reward, terminated, truncated, {"invalid": invalid}


def inspect_single_step(pos: tuple[int, int], action: int) -> tuple:
    env = SingleRobotWarehouse()
    env.reset(start=pos)
    next_pos, reward, terminated, truncated, info = env.step(action)
    print(
        f"Start={pos}, Action={ACTION_NAMES[action]:<5} -> "
        f"Next={next_pos}, Reward={reward:+.1f}, "
        f"Terminated={terminated}, Truncated={truncated}, Invalid={info['invalid']}"
    )
    return next_pos, reward, terminated, truncated, info


def select_epsilon_greedy_tabular(
    q_table: np.ndarray, state_idx: int, epsilon: float, rng: np.random.Generator
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, q_table.shape[1]))
    q_vals = q_table[state_idx]
    max_val = np.max(q_vals)
    best_actions = np.flatnonzero(np.isclose(q_vals, max_val))
    return int(rng.choice(best_actions))


def q_learning_update(
    q_table: np.ndarray,
    state_idx: int,
    action: int,
    reward: float,
    next_state_idx: int,
    terminated: bool,
    truncated: bool,
    alpha: float = 0.2,
    gamma: float = GAMMA,
) -> tuple[float, float]:
    _ = truncated
    bootstrap = 0.0 if terminated else float(np.max(q_table[next_state_idx]))
    target = reward + gamma * bootstrap
    q_table[state_idx, action] += alpha * (target - q_table[state_idx, action])
    return target, float(q_table[state_idx, action])


def train_tabular_q(
    episodes: int = 1500,
    alpha: float = 0.2,
    gamma: float = GAMMA,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_episodes: int = 1200,
    seed: int = 7,
):
    env = SingleRobotWarehouse()
    rng = np.random.default_rng(seed)
    q_table = np.zeros((GRID_SIZE * GRID_SIZE, len(ACTION_DELTAS)), dtype=np.float64)

    returns, successes, epsilons, invalid_counts, timeouts = [], [], [], [], []

    for ep in range(episodes):
        if eps_decay_episodes <= 0:
            eps = eps_end
        else:
            frac = min(1.0, ep / eps_decay_episodes)
            eps = eps_start + frac * (eps_end - eps_start)

        pos = env.reset()
        ep_return = 0.0
        ep_invalids = 0
        reached_goal = False
        timed_out = False

        while True:
            s_idx = pos_to_index(pos)
            action = select_epsilon_greedy_tabular(q_table, s_idx, eps, rng)
            next_pos, reward, terminated, truncated, info = env.step(action)
            ns_idx = pos_to_index(next_pos)

            q_learning_update(
                q_table, s_idx, action, reward, ns_idx, terminated, truncated, alpha, gamma
            )

            ep_return += reward
            ep_invalids += int(info["invalid"])
            pos = next_pos

            if terminated or truncated:
                reached_goal = terminated
                timed_out = truncated
                break

        returns.append(ep_return)
        successes.append(int(reached_goal))
        epsilons.append(eps)
        invalid_counts.append(ep_invalids)
        timeouts.append(int(timed_out))

    history = {
        "returns": returns,
        "successes": successes,
        "epsilons": epsilons,
        "invalid_counts": invalid_counts,
        "timeouts": timeouts,
    }
    return q_table, history


def evaluate_tabular_greedy(q_table: np.ndarray, start: tuple[int, int] = START_SINGLE):
    env = SingleRobotWarehouse()
    pos = env.reset(start=start)
    trajectory = [pos]
    actions_taken = []
    total_return = 0.0
    invalids = 0

    while True:
        s_idx = pos_to_index(pos)
        action = int(np.argmax(q_table[s_idx]))
        next_pos, reward, terminated, truncated, info = env.step(action)
        trajectory.append(next_pos)
        actions_taken.append(ACTION_NAMES[action])
        total_return += reward
        invalids += int(info["invalid"])
        pos = next_pos
        if terminated or truncated:
            break

    return {
        "start": start,
        "success": terminated,
        "timeout": truncated,
        "steps": env.steps,
        "return": total_return,
        "invalid_moves": invalids,
        "trajectory": trajectory,
        "actions": actions_taken,
    }


def evaluate_random_policy(episodes: int = 100, seed: int = 7):
    env = SingleRobotWarehouse()
    rng = np.random.default_rng(seed)
    successes, timeouts, total_invalids = 0, 0, 0
    success_steps = []

    for _ in range(episodes):
        env.reset()
        while True:
            action = int(rng.integers(0, len(ACTION_DELTAS)))
            _, _, terminated, truncated, info = env.step(action)
            total_invalids += int(info["invalid"])
            if terminated or truncated:
                if terminated:
                    successes += 1
                    success_steps.append(env.steps)
                if truncated:
                    timeouts += 1
                break

    return {
        "episodes": episodes,
        "success_rate": successes / episodes,
        "timeout_rate": timeouts / episodes,
        "mean_success_steps": float(np.mean(success_steps)) if success_steps else None,
        "mean_invalid_moves": total_invalids / episodes,
    }


def plot_single_robot_trajectory(trajectory: list[tuple[int, int]], title: str, filename: str):
    fig, ax = plt.subplots(figsize=(5, 5))
    grid = np.zeros((GRID_SIZE, GRID_SIZE))
    for r, c in OBSTACLES:
        grid[r, c] = 1.0
    ax.imshow(grid, cmap="Greys", vmin=0, vmax=1.5)
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.set_xticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1)

    rs = [p[0] for p in trajectory]
    cs = [p[1] for p in trajectory]
    ax.plot(cs, rs, marker="o", color="tab:blue", linewidth=2.5, markersize=8)
    ax.text(START_SINGLE[1], START_SINGLE[0] - 0.3, "S", ha="center", va="center", fontweight="bold")
    ax.text(GOAL_SINGLE[1], GOAL_SINGLE[0] - 0.3, "G", ha="center", va="center", fontweight="bold")
    for t, (r, c) in enumerate(trajectory):
        ax.text(c, r, str(t), ha="center", va="center", color="white", fontsize=8, fontweight="bold")

    ax.set_title(title)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 20_000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state_vec: np.ndarray,
        action: int,
        reward: float,
        next_state_vec: np.ndarray,
        terminated: bool,
    ) -> None:
        self.buffer.append((state_vec, action, reward, next_state_vec, float(terminated)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, terminateds = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(terminateds, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


def compute_dqn_loss(
    online_net: nn.Module,
    target_net: nn.Module,
    batch: tuple[torch.Tensor, ...],
    gamma: float = GAMMA,
):
    states, actions, rewards, next_states, terminateds = batch
    q_all = online_net(states)
    q_recorded = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_max = target_net(next_states).max(dim=1).values
        targets = rewards + gamma * (1.0 - terminateds) * next_q_max

    loss = F.mse_loss(q_recorded, targets)
    return loss, q_recorded, targets


def train_dqn(
    env,
    state_encoder,
    input_dim: int,
    output_dim: int,
    total_steps: int = 12_000,
    replay_capacity: int = 20_000,
    batch_size: int = 64,
    warmup_steps: int = 500,
    update_every: int = 4,
    target_sync_every: int = 250,
    lr: float = 1e-3,
    gamma: float = GAMMA,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_frac: float = 0.80,
    seed: int = 7,
):
    set_all_seeds(seed)
    online_net = QNetwork(input_dim, output_dim)
    target_net = QNetwork(input_dim, output_dim)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(online_net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity=replay_capacity)

    decay_steps = int(total_steps * eps_decay_frac)
    state = env.reset()
    state_vec = state_encoder(state)

    ep_return = 0.0
    ep_returns, ep_successes, ep_collisions = [], [], []
    losses = []
    opt_updates = 0

    for step in range(total_steps):
        frac = min(1.0, step / max(1, decay_steps))
        eps = eps_start + frac * (eps_end - eps_start)

        if random.random() < eps:
            action = random.randrange(output_dim)
        else:
            with torch.no_grad():
                q_vals = online_net(torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0))[0]
                max_q = q_vals.max().item()
                best = [i for i in range(output_dim) if abs(q_vals[i].item() - max_q) < 1e-6]
                action = random.choice(best)

        next_state, reward, terminated, truncated, info = env.step(action)
        next_state_vec = state_encoder(next_state)

        replay.push(state_vec, action, reward, next_state_vec, terminated)
        ep_return += reward

        if (step + 1) >= warmup_steps and (step + 1) % update_every == 0 and len(replay) >= batch_size:
            batch = replay.sample(batch_size)
            loss, _, _ = compute_dqn_loss(online_net, target_net, batch, gamma=gamma)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            opt_updates += 1

            if opt_updates % target_sync_every == 0:
                target_net.load_state_dict(online_net.state_dict())

        if terminated or truncated:
            ep_returns.append(ep_return)
            ep_successes.append(int(info.get("success", terminated and not info.get("collision", False))))
            ep_collisions.append(int(info.get("collision", False)))
            state = env.reset()
            state_vec = state_encoder(state)
            ep_return = 0.0
        else:
            state = next_state
            state_vec = next_state_vec

    return online_net, {
        "returns": ep_returns,
        "successes": ep_successes,
        "collisions": ep_collisions,
        "losses": losses,
        "opt_updates": opt_updates,
    }


def evaluate_dqn_greedy(online_net: nn.Module, env, state_encoder, start=None):
    online_net.eval()
    state = env.reset(start=start)
    trajectory = [state]
    actions_taken = []
    total_return = 0.0
    invalids = 0
    collision = False

    with torch.no_grad():
        while True:
            state_vec = torch.tensor(state_encoder(state), dtype=torch.float32).unsqueeze(0)
            q_vals = online_net(state_vec)[0]
            action = int(torch.argmax(q_vals).item())
            next_state, reward, terminated, truncated, info = env.step(action)

            trajectory.append(next_state)
            actions_taken.append(action)
            total_return += reward
            invalids += int(info.get("invalid", info.get("invalid_moves", 0)))
            collision = collision or bool(info.get("collision", False))
            state = next_state

            if terminated or truncated:
                break

    success = bool(info.get("success", terminated and not collision))
    return {
        "start": trajectory[0],
        "success": success,
        "collision": collision,
        "timeout": truncated,
        "steps": env.steps,
        "return": total_return,
        "invalid_moves": invalids,
        "trajectory": trajectory,
        "actions": actions_taken,
    }


START_TWO = ((2, 0), (2, 4))
GOAL_TWO = ((2, 4), (2, 0))


class TwoRobotWarehouse:
    def __init__(
        self,
        start: tuple[tuple[int, int], tuple[int, int]] = START_TWO,
        goals: tuple[tuple[int, int], tuple[int, int]] = GOAL_TWO,
        max_steps: int = MAX_STEPS,
    ):
        self.default_start = start
        self.goal_a, self.goal_b = goals
        self.max_steps = max_steps
        self.pos_a, self.pos_b = start
        self.steps = 0

    def reset(
        self, start: tuple[tuple[int, int], tuple[int, int]] | None = None
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        self.pos_a, self.pos_b = self.default_start if start is None else start
        self.steps = 0
        return (self.pos_a, self.pos_b)

    @staticmethod
    def _propose_move(
        pos: tuple[int, int], goal: tuple[int, int], action: int
    ) -> tuple[tuple[int, int], bool]:
        if pos == goal:
            return pos, False
        r, c = pos
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE) or (nr, nc) in OBSTACLES:
            return pos, True
        return (nr, nc), False

    def step(self, joint_action: int):
        assert 0 <= joint_action < 25, f"Invalid joint action: {joint_action}"
        a_a, a_b = divmod(joint_action, 5)
        old_a, old_b = self.pos_a, self.pos_b
        self.steps += 1

        prop_a, inv_a = self._propose_move(old_a, self.goal_a, a_a)
        prop_b, inv_b = self._propose_move(old_b, self.goal_b, a_b)
        b_invalids = int(inv_a) + int(inv_b)

        same_cell = prop_a == prop_b
        swap = (prop_a == old_b) and (prop_b == old_a)
        collision = same_cell or swap

        if collision:
            self.pos_a, self.pos_b = old_a, old_b
            reward = -10.0
            terminated = True
            success = False
        else:
            self.pos_a, self.pos_b = prop_a, prop_b
            k_newly_arrived = int((old_a != self.goal_a) and (prop_a == self.goal_a)) + int(
                (old_b != self.goal_b) and (prop_b == self.goal_b)
            )
            both_at_goal = int((prop_a == self.goal_a) and (prop_b == self.goal_b))
            reward = -0.1 - b_invalids + 5.0 * k_newly_arrived + 5.0 * both_at_goal
            terminated = bool(both_at_goal)
            success = terminated

        truncated = (self.steps >= self.max_steps) and (not terminated)
        return (
            (self.pos_a, self.pos_b),
            reward,
            terminated,
            truncated,
            {
                "collision": collision,
                "invalid_moves": b_invalids,
                "success": success,
            },
        )


def test_two_robot_step(start_state, a_a: int, a_b: int):
    env = TwoRobotWarehouse()
    env.reset(start=start_state)
    j = 5 * a_a + a_b
    nxt, r, term, trunc, info = env.step(j)
    print(
        f"Old={start_state}, A={ACTION_NAMES[a_a]:<5}, B={ACTION_NAMES[a_b]:<5} -> "
        f"New={nxt}, Reward={r:+.1f}, Term={term}, Collision={info['collision']}, "
        f"Success={info['success']}, Invalids={info['invalid_moves']}"
    )
    return nxt, r, term, trunc, info


def plot_two_robot_trajectories(trajectory, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    grid = np.zeros((GRID_SIZE, GRID_SIZE))
    for r, c in OBSTACLES:
        grid[r, c] = 1.0
    ax.imshow(grid, cmap="Greys", vmin=0, vmax=1.5)
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.set_xticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1)

    path_a = [s[0] for s in trajectory]
    path_b = [s[1] for s in trajectory]

    ax.plot(
        [p[1] - 0.12 for p in path_a],
        [p[0] - 0.12 for p in path_a],
        "-o",
        color="tab:blue",
        linewidth=2,
        label="Robot A: (2,0)->(2,4)",
    )
    ax.plot(
        [p[1] + 0.12 for p in path_b],
        [p[0] + 0.12 for p in path_b],
        "-s",
        color="tab:red",
        linewidth=2,
        label="Robot B: (2,4)->(2,0)",
    )

    labels_a, labels_b = {}, {}
    for t, (pa, pb) in enumerate(trajectory):
        labels_a.setdefault(pa, []).append(str(t))
        labels_b.setdefault(pb, []).append(str(t))
    for (r, c), ts in labels_a.items():
        ax.text(c - 0.18, r - 0.25, "A:" + ",".join(ts), color="navy", fontsize=7, fontweight="bold")
    for (r, c), ts in labels_b.items():
        ax.text(c + 0.02, r + 0.28, "B:" + ",".join(ts), color="darkred", fontsize=7, fontweight="bold")

    ax.set_title(title)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


def status_str(res: dict) -> str:
    if res["success"]:
        return "Success"
    if res.get("collision", False):
        return "Collision"
    if res["timeout"]:
        return "Timeout"
    return "Failed"


def main():
    print("\n=== TASK 4: SINGLE-ROBOT ENVIRONMENT TESTS ===")
    t1 = inspect_single_step((0, 0), 0)
    assert t1[0] == (0, 0) and t1[1] == -1.0 and not t1[2]

    t2 = inspect_single_step((1, 1), 3)
    assert t2[0] == (1, 1) and t2[1] == -1.0 and not t2[2]

    t3 = inspect_single_step((2, 1), 3)
    assert t3[0] == (2, 2) and t3[1] == -0.1 and not t3[2]

    t4 = inspect_single_step((2, 1), 4)
    assert t4[0] == (2, 1) and t4[1] == -0.1 and not t4[2]

    t5 = inspect_single_step((2, 3), 3)
    assert t5[0] == (2, 4) and t5[1] == 10.0 and t5[2]

    env_trunc = SingleRobotWarehouse()
    env_trunc.reset(start=(2, 0))
    for _ in range(40):
        _, _, term, trunc, _ = env_trunc.step(4)
    assert (not term) and trunc and env_trunc.steps == 40
    print("40-step truncation test passed: terminated=False, truncated=True, steps=40.")

    print("\n=== TASK 4: SYNTHETIC Q-LEARNING UPDATE TESTS ===")
    q_test = np.zeros((25, 5))
    q_test[0, 1] = 0.4
    q_test[1, 2] = 2.0
    y_nt, q_nt = q_learning_update(q_test, 0, 1, 1.0, 1, terminated=False, truncated=False)
    assert np.isclose(y_nt, 2.9) and np.isclose(q_nt, 0.9)
    print(f"Non-terminal -> target={y_nt:.4f} (expected 2.9), Q_new={q_nt:.4f} (expected 0.9)")

    q_test = np.zeros((25, 5))
    q_test[0, 1] = 0.4
    q_test[1, 2] = 2.0
    y_term, q_term = q_learning_update(q_test, 0, 1, 5.0, 1, terminated=True, truncated=False)
    assert np.isclose(y_term, 5.0) and np.isclose(q_term, 1.32)
    print(f"Terminal     -> target={y_term:.4f} (expected 5.0), Q_new={q_term:.4f} (expected 1.32)")

    q_test = np.zeros((25, 5))
    q_test[0, 1] = 0.4
    q_test[1, 2] = 2.0
    y_tr, q_tr = q_learning_update(q_test, 0, 1, 1.0, 1, terminated=False, truncated=True)
    assert np.isclose(y_tr, 2.9) and np.isclose(q_tr, 0.9)
    print(f"Truncated    -> target={y_tr:.4f} (expected 2.9), Q_new={q_tr:.4f} (expected 0.9)")

    q_table, q_hist = train_tabular_q(episodes=1500, seed=7)
    q_eval_default = evaluate_tabular_greedy(q_table, start=START_SINGLE)
    rand_eval = evaluate_random_policy(episodes=100, seed=7)

    print("\n=== TASK 5: TABULAR Q-LEARNING vs RANDOM POLICY ===")
    print(
        f"Greedy Q-Policy:  success={q_eval_default['success']}, steps={q_eval_default['steps']}, "
        f"invalid={q_eval_default['invalid_moves']}, return={q_eval_default['return']:.2f}"
    )
    print(f"Greedy Path:      {q_eval_default['trajectory']}")
    print(
        f"Random (100 eps): success_rate={rand_eval['success_rate']:.2%}, "
        f"timeout_rate={rand_eval['timeout_rate']:.2%}, "
        f"mean_success_steps={rand_eval['mean_success_steps']}, "
        f"mean_invalid={rand_eval['mean_invalid_moves']:.2f}"
    )

    for s in (7, 42):
        q_noexp, _ = train_tabular_q(
            episodes=1500, eps_start=0.0, eps_end=0.0, eps_decay_episodes=0, seed=s
        )
        res_noexp = evaluate_tabular_greedy(q_noexp, start=START_SINGLE)
        print(
            f"No-Exploration (eps=0, seed={s}): success={res_noexp['success']}, "
            f"steps={res_noexp['steps']}, invalid={res_noexp['invalid_moves']}"
        )

    window = 50
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(moving_average(q_hist["returns"], window), color="tab:blue")
    axes[0].set_title(f"Tabular Q-Learning: Return ({window}-ep MA)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")

    axes[1].plot(moving_average(q_hist["successes"], window), color="tab:green")
    axes[1].set_title(f"Tabular Q-Learning: Success Rate ({window}-ep MA)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Success Rate")
    axes[1].set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig("part1_qlearning_curves.png", dpi=150)
    plt.show()

    plot_single_robot_trajectory(
        q_eval_default["trajectory"],
        f"Part I: Greedy Tabular Q-Policy ({q_eval_default['steps']} steps)",
        "part1_qlearning_trajectory.png",
    )

    print("\n=== TASK 6: DQN TD-TARGET & LOSS VALIDATION TEST ===")
    test_online = QNetwork(25, 5)
    test_target = QNetwork(25, 5)

    with torch.no_grad():
        for p in test_online.parameters():
            p.zero_()
        for p in test_target.parameters():
            p.zero_()
        test_online.net[-1].bias.copy_(torch.tensor([0.1, 0.4, 0.2, 0.3, 0.0]))
        test_target.net[-1].bias.copy_(torch.tensor([0.5, 2.0, -1.0, 1.0, 0.0]))

    dummy_states = torch.eye(25)[:3]
    dummy_next_states = torch.eye(25)[3:6]
    dummy_actions = torch.tensor([1, 3, 2], dtype=torch.int64)
    dummy_rewards = torch.tensor([1.0, 5.0, 1.0], dtype=torch.float32)
    dummy_terminateds = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

    test_loss, test_q_rec, test_targets = compute_dqn_loss(
        test_online,
        test_target,
        (dummy_states, dummy_actions, dummy_rewards, dummy_next_states, dummy_terminateds),
        gamma=GAMMA,
    )
    test_loss.backward()

    expected_targets = torch.tensor([2.9, 5.0, 2.9])
    expected_loss = ((0.4 - 2.9) ** 2 + (0.3 - 5.0) ** 2 + (0.2 - 2.9) ** 2) / 3.0

    assert torch.allclose(test_targets, expected_targets, atol=1e-5)
    assert torch.allclose(test_q_rec.detach(), torch.tensor([0.4, 0.3, 0.2]), atol=1e-5)
    assert np.isclose(test_loss.item(), expected_loss, atol=1e-5)
    assert all(p.grad is None for p in test_target.parameters())
    assert test_online.net[-1].bias.grad is not None

    print(f"Targets:  {test_targets.tolist()} (expected [2.9, 5.0, 2.9])")
    print(f"Loss:     {test_loss.item():.6f} (expected {expected_loss:.6f})")
    print("Gradient check passed: online_net has grads; target_net grads are None.")

    print("\n=== TASK 6: TRAINING SINGLE-ROBOT DQN (12,000 steps, seed=7) ===")
    single_env_dqn = SingleRobotWarehouse()
    dqn_single_net, dqn_single_hist = train_dqn(
        env=single_env_dqn,
        state_encoder=encode_single_state,
        input_dim=25,
        output_dim=5,
        total_steps=12_000,
        seed=7,
    )
    dqn_single_eval = evaluate_dqn_greedy(
        dqn_single_net, SingleRobotWarehouse(), encode_single_state, start=START_SINGLE
    )
    print(
        f"Single-Robot DQN Greedy: success={dqn_single_eval['success']}, "
        f"steps={dqn_single_eval['steps']}, invalid={dqn_single_eval['invalid_moves']}, "
        f"return={dqn_single_eval['return']:.2f}"
    )
    print(f"DQN Path: {dqn_single_eval['trajectory']}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    w = min(50, max(1, len(dqn_single_hist["returns"]) // 4))
    axes[0].plot(moving_average(dqn_single_hist["returns"], w), color="tab:orange")
    axes[0].set_title(f"Single-Robot DQN: Return ({w}-ep MA)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")

    axes[1].plot(moving_average(dqn_single_hist["successes"], w), color="tab:green")
    axes[1].set_title(f"Single-Robot DQN: Success Rate ({w}-ep MA)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Success Rate")
    axes[1].set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig("part2_dqn_single_curves.png", dpi=150)
    plt.show()

    plot_single_robot_trajectory(
        dqn_single_eval["trajectory"],
        f"Part II: Greedy Single-Robot DQN ({dqn_single_eval['steps']} steps)",
        "part2_dqn_single_trajectory.png",
    )

    print("\n=== TASK 7: TWO-ROBOT COLLISION & GOAL-STAY TESTS ===")
    r1 = test_two_robot_step(((2, 1), (2, 3)), 3, 2)
    assert r1[0] == ((2, 1), (2, 3)) and r1[1] == -10.0 and r1[2] and r1[4]["collision"]

    r2 = test_two_robot_step(((2, 1), (2, 2)), 3, 2)
    assert r2[0] == ((2, 1), (2, 2)) and r2[1] == -10.0 and r2[2] and r2[4]["collision"]

    r3 = test_two_robot_step(((2, 1), (2, 2)), 3, 3)
    assert r3[0] == ((2, 2), (2, 3)) and np.isclose(r3[1], -0.1) and not r3[2]

    r4 = test_two_robot_step(((2, 1), (2, 2)), 0, 4)
    assert r4[0] == ((1, 1), (2, 2)) and np.isclose(r4[1], -0.1) and not r4[2]

    r5 = test_two_robot_step(((2, 4), (1, 1)), 3, 4)
    assert r5[0] == ((2, 4), (1, 1)) and np.isclose(r5[1], -0.1) and not r5[2] and r5[4]["invalid_moves"] == 0

    r6 = test_two_robot_step(((2, 4), (2, 1)), 2, 2)
    assert r6[0] == ((2, 4), (2, 0)) and np.isclose(r6[1], 9.9) and r6[2] and r6[4]["success"]
    print("All two-robot movement, collision, and goal-persistence tests passed.")

    print("\n=== TASK 7: TRAINING TWO-ROBOT DQN (60,000 steps, seed=7) ===")
    two_env = TwoRobotWarehouse()
    dqn_two_net, dqn_two_hist = train_dqn(
        env=two_env,
        state_encoder=encode_two_robot_state,
        input_dim=50,
        output_dim=25,
        total_steps=60_000,
        seed=7,
    )
    dqn_two_eval = evaluate_dqn_greedy(
        dqn_two_net, TwoRobotWarehouse(), encode_two_robot_state, start=START_TWO
    )

    print(
        f"Two-Robot DQN Greedy: success={dqn_two_eval['success']}, "
        f"collision={dqn_two_eval['collision']}, timeout={dqn_two_eval['timeout']}, "
        f"steps={dqn_two_eval['steps']}, invalid={dqn_two_eval['invalid_moves']}, "
        f"return={dqn_two_eval['return']:.2f}"
    )

    print("\nStep | Action A | Action B | Pos A  | Pos B")
    print("-----+----------+----------+--------+-------")
    print(
        f"{0:4d} | {'START':<8} | {'START':<8} | "
        f"{str(dqn_two_eval['trajectory'][0][0]):<6} | {dqn_two_eval['trajectory'][0][1]}"
    )
    for t, j in enumerate(dqn_two_eval["actions"], start=1):
        a_a, a_b = divmod(j, 5)
        pa, pb = dqn_two_eval["trajectory"][t]
        print(f"{t:4d} | {ACTION_NAMES[a_a]:<8} | {ACTION_NAMES[a_b]:<8} | {str(pa):<6} | {pb}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    w2 = min(50, max(1, len(dqn_two_hist["returns"]) // 4))
    axes[0].plot(moving_average(dqn_two_hist["returns"], w2), color="tab:purple")
    axes[0].set_title(f"Two-Robot DQN: Return ({w2}-ep MA)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")

    axes[1].plot(moving_average(dqn_two_hist["successes"], w2), color="tab:green", label="Success")
    axes[1].plot(moving_average(dqn_two_hist["collisions"], w2), color="tab:red", label="Collision")
    axes[1].set_title(f"Two-Robot DQN: Success vs Collision ({w2}-ep MA)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Rate")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("part3_dqn_two_curves.png", dpi=150)
    plt.show()

    plot_two_robot_trajectories(
        dqn_two_eval["trajectory"],
        f"Part III: Two-Robot DQN Greedy ({dqn_two_eval['steps']} steps)",
        "part3_dqn_two_trajectories.png",
    )

    q_alt = evaluate_tabular_greedy(q_table, start=(0, 0))
    dqn1_alt = evaluate_dqn_greedy(dqn_single_net, SingleRobotWarehouse(), encode_single_state, start=(0, 0))
    dqn2_alt = evaluate_dqn_greedy(
        dqn_two_net, TwoRobotWarehouse(), encode_two_robot_state, start=((0, 0), (4, 4))
    )

    print("\n=== TASK 8: CONTROLLER COMPARISON (DEFAULT START) ===")
    print(f"{'Controller':<22} | {'Budget & Seed':<20} | {'Outcome':<10} | {'Steps':<6} | {'Invalids':<8}")
    print("-" * 76)
    rows = [
        ("Q-table, one robot", "1,500 eps, seed=7", q_eval_default),
        ("DQN, one robot", "12,000 steps, seed=7", dqn_single_eval),
        ("DQN, two robots", "60,000 steps, seed=7", dqn_two_eval),
    ]
    for name, budget, res in rows:
        steps_disp = str(res["steps"]) if res["success"] else "-"
        print(f"{name:<22} | {budget:<20} | {status_str(res):<10} | {steps_disp:<6} | {res['invalid_moves']:<8}")

    print("\n=== TASK 8: ADDITIONAL START TESTS (NO RETRAINING) ===")
    print(
        f"Q-table 1-robot from (0,0):        {status_str(q_alt)}, "
        f"steps={q_alt['steps']}, invalid={q_alt['invalid_moves']}, path={q_alt['trajectory'][:10]}..."
    )
    print(
        f"DQN 1-robot from (0,0):            {status_str(dqn1_alt)}, "
        f"steps={dqn1_alt['steps']}, invalid={dqn1_alt['invalid_moves']}, path={dqn1_alt['trajectory'][:10]}..."
    )
    print(
        f"DQN 2-robot from ((0,0),(4,4)):    {status_str(dqn2_alt)}, "
        f"steps={dqn2_alt['steps']}, invalid={dqn2_alt['invalid_moves']}"
    )


if __name__ == "__main__":
    main()
