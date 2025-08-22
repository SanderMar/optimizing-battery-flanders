import numpy as np

from .baselines import run_naive, run_nothing, run_peak_shaving


def evaluate(test_envs: list, soc_levels: list[float], run_f):
    out = {"environments": [], "total": 0.0}
    # We want to calculate the total cost over the test sets,
    # where the starting soc is kept constant for each test set.
    totals = [0] * len(soc_levels)
    usages = [0] * len(soc_levels)
    capacity = [0] * len(soc_levels)
    cycli = [0] * len(soc_levels)
    for test_env in test_envs:
        # We want to calculate the total average cost for the current test set.
        env_total, env_usage, env_cap, env_cycli = [], 0, 0, []
        for soc_i, soc in enumerate(soc_levels):
            run_t, run_u, run_c, run_cy = run_f(test_env, soc)
            env_total.append(run_t)
            env_cycli.append(run_cy)
            env_usage += run_u
            env_cap += run_c
            totals[soc_i] += run_t
            usages[soc_i] += run_u
            capacity[soc_i] += run_c
            cycli[soc_i] += run_cy
        # Calculate and save averages for over the month
        out["environments"].append(
            {
                "total": float(np.mean(env_total)),
                "std": float(np.std(env_total)),
                "usage": env_usage / len(soc_levels),
                "capacity": env_cap / len(soc_levels),
                "cycli": float(np.mean(env_cycli)),
                "cycli_std": float(np.std(env_cycli)),
            }
        )
    out["total"] = float(np.mean(totals))
    out["std"] = float(np.std(totals))
    out["usage"] = float(np.mean(usages))
    out["capacity"] = float(np.mean(capacity))
    out["cycli"] = float(np.mean(cycli))
    out["cycli_std"] = float(np.std(cycli))
    return out


def print_evaluation(
    evaluation: dict, per_env: bool = True, env_names: list[str] | None = None, name=""
):
    if name:
        print(f"--- Results for {name} ---")
    if per_env:
        print("Test environment results:")
        for i, env in enumerate(evaluation["environments"]):
            e_name = env_names[i] if env_names else f"Env {env['id']}"
            print(
                f"{e_name}:\tAvg total: {env['total']:5.2f} ± {env['std']:4.2f};\t"
                f"Usage: {env['usage']:5.2f}; Capacity: {env['capacity']:5.2f}"
            )
            if "median" in env:
                print(f"\tMedian:    {env['median']:5.2f}")
            if "cycli" in env:
                print(f"\tCycli:     {env['cycli']:5.2f} ± {env['cycli_std']:4.2f}")
        print("-" * 3)
    print("Total results:")
    print(
        f"Avg:\t{evaluation['total']:6.2f} ± {evaluation['std']:4.2f};\t"
        f"Usage: {evaluation['usage']:6.2f}; Capacity: {evaluation['capacity']:6.2f}"
    )
    if "median" in evaluation:
        print(f"Median:\t{evaluation['median']:6.2f}")
    if "cycli" in evaluation:
        print(f"Cycli:\t{evaluation['cycli']:6.2f} ± {evaluation['cycli_std']:4.2f}")
    print("-" * 9)


def run_baselines(
    test_data,
    soc_list,
    cost,
    battery,
    test_month_names: list[str] | None = None,
    per_env: bool = True,
):
    # Run baseline for no battery
    eval = evaluate(test_data, soc_list, lambda d, _: run_nothing(d, cost))
    print_evaluation(eval, per_env, test_month_names, "no battery")
    best_total = eval["total"]
    # Run naive battery usage baseline
    eval = evaluate(
        test_data, soc_list, lambda d, soc: run_naive(d, cost, battery, soc)
    )
    print_evaluation(eval, per_env, test_month_names, "naive")
    best_total = min(best_total, eval["total"])
    # Run peak shaving baseline
    eval = evaluate(
        test_data, soc_list, lambda d, soc: run_peak_shaving(d, cost, battery, soc)
    )
    print_evaluation(eval, per_env, test_month_names, "peak shaving")
    best_total = min(best_total, eval["total"])
    return best_total


def results_to_dict(
    total: list[float],
    usage: list[float],
    capacity: list[float],
    cycli: list[float] = [],
) -> dict[str, float | list]:
    """Create a dictionary containing the aggregated results."""
    res = {
        "total": float(np.mean(total)),
        "std": float(np.std(total)),
        "median": float(np.median(total)),
        "usage": float(np.mean(usage)),
        "capacity": float(np.mean(capacity)),
    }
    if cycli:
        res["cycli"] = float(np.mean(cycli))
        res["cycli_std"] = float(np.std(cycli))
    return res  # pyright: ignore[reportReturnType]
