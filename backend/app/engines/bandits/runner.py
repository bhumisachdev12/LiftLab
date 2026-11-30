from datetime import datetime, timezone
from typing import Any, Callable, Optional
from uuid import uuid4

import numpy as np
import pandas as pd

from app.engines.bandits.thompson import ThompsonSamplingBandit
from app.engines.bandits.ucb1 import UCB1Bandit
from app.engines.bandits.validator import validate_bandit_dataset
from app.schemas.bandit import BanditAlgorithm

ProgressCallback = Optional[Callable[[int, str], None]]

OBSERVED_REPLAY_WARNING = (
    "Offline observed-log replay uses unweighted rejection sampling when logged propensities "
    "are unavailable, assuming historical arm assignments were logged uniformly/stationarily. "
    "Adaptive or non-uniform historical policies can introduce selection bias; oracle regret is omitted."
)


def _sample_trajectory(points: list[dict[str, Any]], max_points: int = 60) -> list[dict[str, Any]]:
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
    return [points[int(i)] for i in indices]


def _run_policy_simulation(
    algorithm_key: str,
    arm_names: list[str],
    reward_table: dict[str, np.ndarray],
    true_rates: dict[str, float],
    rounds: int,
    prior_alpha: float,
    prior_beta: float,
    ucb_c: float,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    best_true_rate = max(true_rates.values())
    oracle_best_arms = [a for a, p in true_rates.items() if p == best_true_rate]

    if algorithm_key == "thompson_sampling":
        policy = ThompsonSamplingBandit(arm_names, prior_alpha=prior_alpha, prior_beta=prior_beta)
    else:
        policy = UCB1Bandit(arm_names, ucb_c=ucb_c)

    cum_reward = 0
    cum_regret = 0.0
    events: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []

    for t in range(1, rounds + 1):
        if isinstance(policy, ThompsonSamplingBandit):
            arm, propensity = policy.select_arm(rng)
        else:
            arm, propensity = policy.select_arm()

        reward = int(reward_table[arm][t - 1])
        policy.update(arm, reward)

        cum_reward += reward
        step_regret = best_true_rate - true_rates[arm]
        cum_regret += step_regret

        allocs = {
            a: round((policy.pulls[a] / t) * 100.0, 2) for a in arm_names
        }
        now = datetime.now(timezone.utc)

        events.append(
            {
                "id": uuid4(),
                "algorithm": algorithm_key,
                "pull_number": t,
                "selected_arm": arm,
                "reward": reward,
                "propensity": propensity,
                "cumulative_reward": cum_reward,
                "cumulative_regret": round(cum_regret, 6),
                "arm_allocations_json": allocs,
                "event_timestamp": now,
            }
        )
        trajectory.append(
            {
                "round": t,
                "cumulative_reward": cum_reward,
                "cumulative_regret": round(cum_regret, 4),
                "allocations": allocs,
            }
        )

    arm_summary = policy.arm_summaries(rounds)
    for item in arm_summary:
        arm_name = item["arm"]
        item["true_conversion_rate"] = round(float(true_rates[arm_name]), 6)
        item["observed_conversion_rate"] = item["empirical_reward_rate"]
        item["estimated_conversion_rate"] = (
            item["posterior_mean"]
            if algorithm_key == "thompson_sampling"
            else item["empirical_reward_rate"]
        )
    empirical_best = max(arm_summary, key=lambda x: x["empirical_reward_rate"])["arm"]
    best_oracle_arm = oracle_best_arms[0]
    best_arm_alloc = next(a["allocation_pct"] for a in arm_summary if a["arm"] == best_oracle_arm)
    uniform_mean_rate = float(np.mean(list(true_rates.values())))
    uniform_expected_regret = rounds * (best_true_rate - uniform_mean_rate)

    summary = {
        "algorithm": algorithm_key,
        "total_pulls": rounds,
        "total_reward": cum_reward,
        "overall_reward_rate": round(cum_reward / rounds, 6),
        "best_performing_arm_empirical": empirical_best,
        "oracle_best_arm": best_oracle_arm,
        "best_arm_allocation_pct": best_arm_alloc,
        "regret_available": True,
        "regret_basis": "simulated_known_oracle",
        "cumulative_regret": round(cum_regret, 4),
        "uniform_random_expected_regret": round(uniform_expected_regret, 4),
        "uniform_random_baseline": {
            "allocation_pct_per_arm": round(100.0 / len(arm_names), 2),
            "expected_reward_rate": round(uniform_mean_rate, 6),
            "expected_total_reward": round(rounds * uniform_mean_rate, 4),
            "expected_cumulative_regret": round(uniform_expected_regret, 4),
        },
        "regret_reduction_vs_uniform_pct": (
            round((1.0 - cum_regret / uniform_expected_regret) * 100.0, 2)
            if uniform_expected_regret > 0
            else 0.0
        ),
        "arms": arm_summary,
        "trajectory": _sample_trajectory(trajectory),
    }
    return summary, events


def _run_policy_observed_replay(
    algorithm_key: str,
    df: pd.DataFrame,
    arm_column: str,
    reward_column: str,
    arm_names: list[str],
    prior_alpha: float,
    prior_beta: float,
    ucb_c: float,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate policy on logged observed dataset via unbiased offline replay (no oracle probabilities)."""
    if algorithm_key == "thompson_sampling":
        policy = ThompsonSamplingBandit(arm_names, prior_alpha=prior_alpha, prior_beta=prior_beta)
    else:
        policy = UCB1Bandit(arm_names, ucb_c=ucb_c)

    logged_arms = df[arm_column].tolist()
    logged_rewards = df[reward_column].tolist()

    cum_reward = 0
    accepted_pulls = 0
    events: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []

    for logged_arm, logged_reward in zip(logged_arms, logged_rewards):
        if isinstance(policy, ThompsonSamplingBandit):
            chosen_arm, propensity = policy.select_arm(rng)
        else:
            chosen_arm, propensity = policy.select_arm()

        if chosen_arm != logged_arm:
            continue

        accepted_pulls += 1
        r_int = int(logged_reward)
        policy.update(chosen_arm, r_int)
        cum_reward += r_int

        allocs = {
            a: round((policy.pulls[a] / accepted_pulls) * 100.0, 2) for a in arm_names
        }
        events.append(
            {
                "id": uuid4(),
                "algorithm": algorithm_key,
                "pull_number": accepted_pulls,
                "selected_arm": chosen_arm,
                "reward": r_int,
                "propensity": propensity,
                "cumulative_reward": cum_reward,
                "cumulative_regret": None,
                "arm_allocations_json": allocs,
                "event_timestamp": datetime.now(timezone.utc),
            }
        )
        trajectory.append(
            {
                "round": accepted_pulls,
                "cumulative_reward": cum_reward,
                "cumulative_regret": None,
                "allocations": allocs,
            }
        )

    arm_summary = policy.arm_summaries(accepted_pulls)
    empirical_best = (
        max(arm_summary, key=lambda x: x["empirical_reward_rate"])["arm"]
        if accepted_pulls > 0
        else arm_names[0]
    )

    summary = {
        "algorithm": algorithm_key,
        "total_pulls": accepted_pulls,
        "total_reward": cum_reward,
        "overall_reward_rate": round(cum_reward / accepted_pulls, 6) if accepted_pulls > 0 else 0.0,
        "best_performing_arm_empirical": empirical_best,
        "oracle_best_arm": None,
        "best_arm_allocation_pct": next(
            (a["allocation_pct"] for a in arm_summary if a["arm"] == empirical_best), 0.0
        ),
        "regret_available": False,
        "regret_basis": "unknown_in_real_observed_data",
        "cumulative_regret": None,
        "uniform_random_expected_regret": None,
        "regret_reduction_vs_uniform_pct": None,
        "warnings": [OBSERVED_REPLAY_WARNING],
        "arms": arm_summary,
        "trajectory": _sample_trajectory(trajectory),
    }
    return summary, events


def run_bandit_experiment(
    source_label: str,
    study_design: str,
    algorithm: BanditAlgorithm = BanditAlgorithm.BOTH,
    reward_metric: str = "converted",
    arms_config: Optional[list[dict[str, Any]]] = None,
    rounds: int = 1000,
    df: Optional[pd.DataFrame] = None,
    arm_column: str = "arm",
    reward_column: str = "reward",
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    ucb_c: float = 1.0,
    random_state: int = 42,
    progress_cb: ProgressCallback = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    def report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, stage)

    algos_to_run = (
        ["thompson_sampling", "ucb1"]
        if algorithm == BanditAlgorithm.BOTH
        else [algorithm.value]
    )

    all_events: list[dict[str, Any]] = []
    algo_results: dict[str, dict[str, Any]] = {}

    if arms_config is not None:
        report(15, "generating_stationary_arm_rewards")
        rng_env = np.random.default_rng(random_state)
        arm_names = [a["name"].strip() for a in arms_config]
        true_rates = {a["name"].strip(): float(a["true_reward_rate"]) for a in arms_config}
        reward_table = {
            name: rng_env.binomial(1, rate, size=rounds)
            for name, rate in true_rates.items()
        }

        for idx, algo_key in enumerate(algos_to_run):
            pct = 45 if idx == 0 else 75
            report(pct, f"running_{algo_key}")
            algo_rng = np.random.default_rng(random_state + 100 + idx)
            summary, events = _run_policy_simulation(
                algorithm_key=algo_key,
                arm_names=arm_names,
                reward_table=reward_table,
                true_rates=true_rates,
                rounds=rounds,
                prior_alpha=prior_alpha,
                prior_beta=prior_beta,
                ucb_c=ucb_c,
                rng=algo_rng,
            )
            algo_results[algo_key] = summary
            all_events.extend(events)

        evaluation_mode = "simulation"
        replay_warnings: list[str] = []
        regret_note = (
            "Oracle cumulative regret computed against known simulated reward probabilities."
        )
    elif df is not None:
        report(15, "validating_bandit_dataset")
        work = validate_bandit_dataset(df, arm_column=arm_column, reward_column=reward_column)
        arm_names = sorted(work[arm_column].unique().tolist())

        for idx, algo_key in enumerate(algos_to_run):
            pct = 45 if idx == 0 else 75
            report(pct, f"replaying_{algo_key}_on_observed_data")
            algo_rng = np.random.default_rng(random_state + 100 + idx)
            summary, events = _run_policy_observed_replay(
                algorithm_key=algo_key,
                df=work,
                arm_column=arm_column,
                reward_column=reward_column,
                arm_names=arm_names,
                prior_alpha=prior_alpha,
                prior_beta=prior_beta,
                ucb_c=ucb_c,
                rng=algo_rng,
            )
            algo_results[algo_key] = summary
            all_events.extend(events)

        evaluation_mode = "observed_replay"
        replay_warnings = [OBSERVED_REPLAY_WARNING]
        regret_note = (
            "True counterfactual arm probabilities are unknown in observed data; "
            "oracle regret is intentionally omitted. "
            + OBSERVED_REPLAY_WARNING
        )
    else:
        raise ValueError("Either arms_config or df must be provided.")

    report(92, "comparing_bandit_policies")
    comparison = None
    if "thompson_sampling" in algo_results and "ucb1" in algo_results:
        ts = algo_results["thompson_sampling"]
        ucb = algo_results["ucb1"]
        winner = (
            "Thompson Sampling"
            if ts["total_reward"] >= ucb["total_reward"]
            else "UCB1"
        )
        comparison = {
            "winner_by_total_reward": winner,
            "thompson_sampling_total_reward": ts["total_reward"],
            "ucb1_total_reward": ucb["total_reward"],
            "thompson_sampling_reward_rate": ts["overall_reward_rate"],
            "ucb1_reward_rate": ucb["overall_reward_rate"],
            "thompson_sampling_regret": ts["cumulative_regret"],
            "ucb1_regret": ucb["cumulative_regret"],
            "thompson_sampling_best_arm_alloc_pct": ts["best_arm_allocation_pct"],
            "ucb1_best_arm_alloc_pct": ucb["best_arm_allocation_pct"],
        }

    primary_algo = "thompson_sampling" if "thompson_sampling" in algo_results else "ucb1"
    result_json = {
        "project": "LiftLab",
        "module": "multi_armed_bandits",
        "framing": "traffic_optimization",
        "framing_notice": (
            "Traffic Optimization (Multi-Armed Bandit): dynamically routes traffic toward "
            "higher-reward arms; distinct from fixed-horizon hypothesis testing."
        ),
        "dataset": source_label,
        "study_design": study_design,
        "evaluation_mode": evaluation_mode,
        "regret_note": regret_note,
        "warnings": replay_warnings,
        "reward_metric": reward_metric,
        "primary_algorithm": primary_algo,
        "algorithms": algo_results,
        "comparison": comparison,
        "total_events_persisted": len(all_events),
    }
    return result_json, all_events
