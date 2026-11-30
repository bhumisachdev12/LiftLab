from typing import Any

import numpy as np


class ThompsonSamplingBandit:
    """Beta-Bernoulli Thompson Sampling policy with posterior-win propensity estimation."""

    def __init__(
        self,
        arm_names: list[str],
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        propensity_mc_draws: int = 150,
    ) -> None:
        if len(arm_names) < 2:
            raise ValueError("ThompsonSamplingBandit requires at least 2 arms.")
        self.arm_names = list(arm_names)
        self.alphas = {name: float(prior_alpha) for name in self.arm_names}
        self.betas = {name: float(prior_beta) for name in self.arm_names}
        self.pulls = {name: 0 for name in self.arm_names}
        self.rewards = {name: 0 for name in self.arm_names}
        self.propensity_mc_draws = propensity_mc_draws

    def select_arm(self, rng: np.random.Generator) -> tuple[str, float]:
        alpha_vec = np.array([self.alphas[a] for a in self.arm_names], dtype=float)
        beta_vec = np.array([self.betas[a] for a in self.arm_names], dtype=float)

        # Single posterior sample per arm for action selection
        samples = rng.beta(alpha_vec, beta_vec)
        chosen_idx = int(np.argmax(samples))
        chosen_arm = self.arm_names[chosen_idx]

        # Monte Carlo estimate of posterior win probability P(theta_k = max_j theta_j)
        mc_draws = rng.beta(
            alpha_vec[:, None],
            beta_vec[:, None],
            size=(len(self.arm_names), self.propensity_mc_draws),
        )
        winners = np.argmax(mc_draws, axis=0)
        propensity = float(np.mean(winners == chosen_idx))
        propensity = max(1.0 / (self.propensity_mc_draws + 1), min(1.0, propensity))
        return chosen_arm, round(propensity, 4)

    def update(self, arm_name: str, reward: int) -> None:
        if reward not in (0, 1):
            raise ValueError(f"Binary reward must be 0 or 1; got {reward}.")
        self.pulls[arm_name] += 1
        self.rewards[arm_name] += int(reward)
        if reward == 1:
            self.alphas[arm_name] += 1.0
        else:
            self.betas[arm_name] += 1.0

    def arm_summaries(self, total_pulls: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name in self.arm_names:
            n = self.pulls[name]
            r = self.rewards[name]
            a = self.alphas[name]
            b = self.betas[name]
            out.append(
                {
                    "arm": name,
                    "pulls": n,
                    "rewards": r,
                    "empirical_reward_rate": round(r / n, 6) if n > 0 else 0.0,
                    "allocation_pct": round((n / total_pulls) * 100.0, 2) if total_pulls > 0 else 0.0,
                    "posterior_alpha": round(a, 2),
                    "posterior_beta": round(b, 2),
                    "posterior_mean": round(a / (a + b), 6),
                }
            )
        return out
