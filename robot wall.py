from dataclasses import dataclass
from typing import Set, Tuple
import matplotlib.pyplot as plt

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


@dataclass
class GridEnv:
    width: int
    height: int
    wall_cells: Set[Tuple[int, int]]
    lava_cells: Set[Tuple[int, int]]
    goal: Tuple[int, int]
    agent_pos: Tuple[int, int] = (1, 1)
    agent_dir: int = 0  # 0:north, 1:east, 2:south, 3:west
    done: bool = False

    def reset(self):
        """Reset environment to initial state"""
        self.agent_pos = (1, 1)
        self.agent_dir = 0
        self.done = False
        return self.get_symbolic_state()

    def get_symbolic_state(self) -> Set[Tuple]:
        """Return symbolic state as a set of logical facts"""
        sx, sy = self.agent_pos
        facts = {
            ("at", "agent", sx, sy),
            ("facing", "agent", self.agent_dir)
        }
        for (x, y) in self.wall_cells:
            facts.add(("wall", x, y))
        for (x, y) in self.lava_cells:
            facts.add(("lava", x, y))
        gx, gy = self.goal
        facts.add(("goal", gx, gy))
        return facts

    def step(self, action: int):
        """Take one action and advance the simulation"""
        if self.done:
            return self.get_symbolic_state(), self.done

        if action == 1:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == 2:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == 0:
            dx, dy = DIRS[self.agent_dir]
            nx = self.agent_pos[0] + dx
            ny = self.agent_pos[1] + dy
            if (nx, ny) not in self.wall_cells and 0 <= nx < self.height and 0 <= ny < self.width:
                self.agent_pos = (nx, ny)

        if self.agent_pos in self.lava_cells:
            self.done = True
        if self.agent_pos == self.goal:
            self.done = True

        return self.get_symbolic_state(), self.done

    def render_text(self):
        """Text-based rendering for debugging"""
        for i in range(self.height):
            line = []
            for j in range(self.width):
                if (i, j) in self.wall_cells:
                    line.append("#")
                elif (i, j) in self.lava_cells:
                    line.append("~")
                elif (i, j) == self.goal:
                    line.append("G")
                elif (i, j) == self.agent_pos:
                    line.append("@")
                else:
                    line.append(".")
            print("".join(line))


def count_fn_fp(predicted_facts: Set[Tuple], true_facts: Set[Tuple]):
    """
    Compute false positives and false negatives between predicted and true state
    FP: predicted fact not in true state
    FN: true fact missing from prediction
    """
    fp = predicted_facts - true_facts
    fn = true_facts - predicted_facts
    return len(fp), len(fn), fp, fn


def predict_next_state(current_state: Set[Tuple], action: int, env: GridEnv):
    """Simple hand-coded world model predictor"""
    # extract current agent info
    at_fact = [f for f in current_state if f[0] == "at"][0]
    facing_fact = [f for f in current_state if f[0] == "facing"][0]
    x, y = at_fact[2], at_fact[3]
    dir_idx = facing_fact[2]

    new_x, new_y = x, y
    new_dir = dir_idx

    if action == 1:
        new_dir = (dir_idx - 1) % 4
    elif action == 2:
        new_dir = (dir_idx + 1) % 4
    elif action == 0:
        dx, dy = DIRS[dir_idx]
        nx = x + dx
        ny = y + dy
        if (nx, ny) not in env.wall_cells and 0 <= nx < env.height and 0 <= ny < env.width:
            new_x, new_y = nx, ny

    # static facts never change
    static_facts = {f for f in current_state if f[0] in {"wall", "lava", "goal"}}
    dynamic_facts = {("at", "agent", new_x, new_y), ("facing", "agent", new_dir)}
    return static_facts | dynamic_facts


if __name__ == "__main__":
    env = GridEnv(
        width=8,
        height=8,
        wall_cells={(3, 2), (3, 3), (3, 4)},
        lava_cells={(5, 3), (5, 4), (5, 5)},
        goal=(7, 6)
    )
    s = env.reset()

    step_list = []
    fp_list = []
    fn_list = []

    # simple action sequence: forward, forward, turn right, forward
    action_sequence = [0, 0, 2, 0]

    for step_idx, act in enumerate(action_sequence):
        pred_state = predict_next_state(s, act, env)
        s_true, terminal = env.step(act)

        fp_num, fn_num, _, _ = count_fn_fp(pred_state, s_true)

        print(f"\n--- Step {step_idx}, action {act} ---")
        print(f"FP: {fp_num}, FN: {fn_num}")

        step_list.append(step_idx)
        fp_list.append(fp_num)
        fn_list.append(fn_num)

        s = s_true
        if terminal:
            print("Episode terminated.")
            break

    # plot FP, FN curve
    plt.plot(step_list, fp_list, label="FP")
    plt.plot(step_list, fn_list, label="FN")
    plt.xlabel("Step")
    plt.ylabel("Error count")
    plt.legend()
    plt.title("Prediction error (FP / FN) over steps")
    plt.show()




