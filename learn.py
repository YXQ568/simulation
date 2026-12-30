from dataclasses import dataclass
from typing import Set, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Direction: north, east, south, west
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


@dataclass
class GridEnv:
    width: int
    height: int
    wall_cells: Set[Tuple[int, int]]
    lava_cells: Set[Tuple[int, int]]
    goal: Tuple[int, int]
    agent_pos: Tuple[int, int] = (2, 3)
    agent_dir: int = 2  # 2 = facing south
    done: bool = False

    def reset(self):
        """Reset environment to the initial configuration"""
        self.agent_pos = (2, 3)
        self.agent_dir = 2
        self.done = False
        return self.get_symbolic_state()

    def get_symbolic_state(self) -> Set[Tuple]:
        """Return the set of symbolic state facts"""
        x, y = self.agent_pos
        facts = {
            ("at", "agent", x, y),
            ("facing", "agent", self.agent_dir)
        }
        for wall in self.wall_cells:
            facts.add(("wall", wall[0], wall[1]))
        for lava in self.lava_cells:
            facts.add(("lava", lava[0], lava[1]))
        gx, gy = self.goal
        facts.add(("goal", gx, gy))
        return facts

    def step(self, action: int):
        """
        Action definition:
        0: move forward
        1: turn left
        2: turn right
        """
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
        return self.get_symbolic_state(), self.done


def count_fp_fn(predicted_facts: Set[Tuple], true_facts: Set[Tuple]):
    """Count FP and FN between predicted state and ground truth state"""
    fp = predicted_facts - true_facts
    fn = true_facts - predicted_facts
    return len(fp), len(fn), fp, fn


class SimpleRuleLearner:
    def __init__(self):
        self.know_wall_rule = False

    def predict(self, current_state: Set[Tuple], action: int):
        """Predict next symbolic state given current state and action"""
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
            if self.know_wall_rule:
                # Extract wall facts from the state instead of reading env attribute
                wall_positions = {(f[1], f[2]) for f in current_state if f[0] == "wall"}
                if (nx, ny) not in wall_positions and 0 <= nx < 8 and 0 <= ny < 8:
                    new_x, new_y = nx, ny
                else:
                    new_x, new_y = x, y
            else:
                new_x, new_y = nx, ny

        static_facts = {f for f in current_state if f[0] in {"wall", "lava", "goal"}}
        dynamic_facts = {("at", "agent", new_x, new_y), ("facing", "agent", new_dir)}
        return static_facts | dynamic_facts

    def learn_from_error(self):
        """Acquire the wall constraint rule after observing prediction error"""
        self.know_wall_rule = True


if __name__ == "__main__":
    env = GridEnv(
        width=8,
        height=8,
        wall_cells={(3, 2), (3, 3), (3, 4)},
        lava_cells={(5, 3), (5, 4), (5, 5)},
        goal=(7, 6)
    )
    s = env.reset()
    learner = SimpleRuleLearner()

    step_list = []
    fp_list = []
    fn_list = []

    # Action sequence: forward(hit wall & learn), turn right, forward(clear space)
    action_sequence = [0, 2, 0]

    for step_idx, act in enumerate(action_sequence):
        pred_state = learner.predict(s, act)
        s_true, terminal = env.step(act)

        fp_num, fn_num, _, _ = count_fp_fn(pred_state, s_true)
        print(f"\n--- Step {step_idx}, action {act} ---")
        print(f"FP: {fp_num}, FN: {fn_num}")

        if fp_num > 0 or fn_num > 0:
            learner.learn_from_error()
            print("-----> Learner detected error, learns wall constraint rule!")

        step_list.append(step_idx)
        fp_list.append(fp_num)
        fn_list.append(fn_num)
        s = s_true
        if terminal:
            break

    plt.plot(step_list, fp_list, label="FP")
    plt.plot(step_list, fn_list, label="FN")
    plt.xlabel("Step")
    plt.ylabel("Error count")
    plt.legend()
    plt.title("Prediction error: learning the wall constraint")
    plt.savefig("learning_curve.png", dpi=300)
    print("\nSaved learning_curve.png")


