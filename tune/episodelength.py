# Script to find the optimal episode length for the models. This is done by
# training multiple models for each episode length and using the average
# evaluation results of the models for each episode length.
#
# This is the first step of the hyperparameter tuning process.
#
# The other hyperparameters use the default values.

import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3 import DQN

from hems.environment import Battery, Home, NetCost
from hems.helper import evaluate, loading
from hems.helper.training import eval_model

sns.set_theme(font_scale=1.2)
colors = sns.color_palette()

SEED = 20251000

SHOW = False
PROG = False
BASELINES = False

TB_LOGS = "out/logs/tb/days/"
FIG_NAME = "training/days_tuning.png"

TRAIN_DAYS = [1, 4, 7, 10, 14, 31, 62]

config = loading.load_config()
not_tuned_cfg = loading.load_config("config_not_tuned.json")
not_tuned_training = not_tuned_cfg["training"]
config["training"]["model"] = not_tuned_training["model"]
config["training"]["environment"] = not_tuned_training["environment"]
data = loading.setup(config)

train_cfg = config["training"]
runs = train_cfg["runs"]

cost: NetCost = data["cost"]
battery: Battery = data["battery"]
soc_list = data["soc_list"]

train_data = data["train_data"]
test_data = data["test_data"]["data"]
test_names = data["test_data"]["names"]

test_envs = [Home(test_month, battery, cost) for test_month in test_data]

best = None
if BASELINES:
    print("Baselines")
    best = evaluate.run_baselines(test_data, soc_list, cost, battery, test_names, True)

print("Results:")
seed = SEED  # A new seed is used for each run
day_results = []
for days in TRAIN_DAYS:
    # Setup the training environment with the correct amount of training days
    train_cfg["environment"]["train_days"] = days
    train_env = Home(train_data, battery, cost, **train_cfg["environment"])

    # Keep track of the results in total and per environment
    month_results = [
        {"id": id, "total": [], "usage": [], "capacity": []} for id in test_names
    ]
    total, usage, capacity = [], [], []
    for r in range(runs):
        # Do multiple runs for each configuration to account for variations
        model = DQN(
            env=train_env, seed=seed, tensorboard_log=TB_LOGS, **train_cfg["model"]
        )
        model.learn(
            progress_bar=PROG,
            tb_log_name=f"days_{days:02}_run_{r:02}",
            **train_cfg["learn"],
        )
        eval = evaluate.evaluate(
            test_envs, soc_list, lambda d, soc: eval_model(model, d, soc)
        )
        if seed is not None:
            seed += 1  # Increment the seed for the next run

        # Save the results for each test environment
        for idx, m_eval in enumerate(eval["environments"]):
            month_results[idx]["total"].append(m_eval["total"])
            month_results[idx]["usage"].append(m_eval["usage"])
            month_results[idx]["capacity"].append(m_eval["capacity"])
        # Save the total results
        total.append(eval["total"])
        usage.append(eval["usage"])
        capacity.append(eval["capacity"])

    # Calculate averages and standard deviations for each test environment
    month_results = [
        evaluate.results_to_dict(m_env["total"], m_env["usage"], m_env["capacity"])
        for m_env in month_results
    ]
    # Calculate averages and standard deviations for the total results
    results = evaluate.results_to_dict(total, usage, capacity)
    results["environments"] = month_results
    day_results.append(results)
    evaluate.print_evaluation(results, True, test_names, f"{days} days")

total = [r["total"] for r in day_results]
median = [r["median"] for r in day_results]
lower = [r["total"] - r["std"] for r in day_results]
upper = [r["total"] + r["std"] for r in day_results]

fig = plt.figure(figsize=(9, 6))
plt.plot(TRAIN_DAYS, total, "o--", color=colors[0], label="Gemiddelde")
plt.fill_between(TRAIN_DAYS, lower, upper, color=colors[0], alpha=0.2, label="±1 SD")
plt.plot(TRAIN_DAYS, median, "o--", color=colors[1], label="Mediaan")
if best is not None:
    # Plot line at value of the best baseline
    plt.hlines(
        best,
        TRAIN_DAYS[0],
        TRAIN_DAYS[-1],
        colors=colors[7],
        linestyles="--",
        label="Beste baseline",
    )
plt.xlabel("Episode lengte (dagen)")
plt.ylabel("Totale kosten (€)")
plt.legend()
plt.tight_layout(pad=0.4)
if FIG_NAME:
    fig.savefig(config["fig_dir"] + FIG_NAME, dpi=300)
if SHOW:
    plt.show()
