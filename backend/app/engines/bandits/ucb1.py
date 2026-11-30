import math
from typing import Any


class UCB1Bandit:
    """Upper Confidence Bound (UCB1) multi-armed bandit policy."""

    def __init__(self, arm_names: list[str], ucb_c: float = 1.0) -> None:
        if len(arm_names) < 2:
            raise ValueError("UCB1Bandit requires at least 2 arms.")
        self.arm_names = list(arm_names)
        self.ucb_c = float(ucb_c)
        self.pulls = {name: 0 for name in self.arm_names}
        self.rewards = {name: 0 for name in self.arm_names}
        self.total_pulls = 0

    def select_arm(self) -> tuple[str, float]:
        # Initial exploration: pull every unvisited arm once
        for name in self.arm_names:
            if self.pulls[name] == 0:
                return name, 1.0

        log_n = math.log(max(self.total_pulls, 1))
        best_arm = self.arm_names[0]
        best_score = -1.0

        for name in self.arm_names:
            n_k = self.pulls[name]
            mean_k = self.rewards[name] / n_k
            bonus_k = self.ucb_c * math.sqrt((2.0 * log_n) / n_k)
            ucb_score = mean_k + bonus_k
            if ucb_score > best_score:
                best_score = ucb_score
                best_arm = name

        # Deterministic argmax given history -> propensity = 1.0
        return best_arm, 1.0

    def update(self, arm_name: str, reward: int) -> None:
        if reward not in (0, 1):
            raise ValueError(f"Binary reward must be 0 or 1; got {reward}.")
        self.total_pulls += 1
        self.pulls[arm_name] += 1
        self.rewards[arm_name] += int(reward)

    def arm_summaries(self, total_pulls: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        log_n = math.log(max(total_pulls, 1))
        for name in self.arm_names:
            n = self.pulls[name]
            r = self.rewards[name]
            mean_k = r / n if n > 0 else 0.0
            bonus = self.ucb_c * math.sqrt((2.0 * log_n) / n) if n > 0 and total_pulls > 0 else None
            out.append(
                {
                    "arm": name,
                    "pulls": n,
                    "rewards": r,
                    "empirical_reward_rate": round(mean_k, 6),
                    "allocation_pct": round((n / total_pulls) * 100.0, 2) if total_pulls > 0 else 0.0,
                    "ucb_exploration_bonus": round(bonus, 6) if bonus is not None else None,
                    "ucb_score": round(mean_k + bonus, 6) if bonus is not None else None,
                }
            )
        return out
