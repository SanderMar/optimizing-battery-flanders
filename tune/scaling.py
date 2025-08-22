# Script to find the optimal usage scaling factor for the models. This is done
# by training multiple models for each usage factor and using the average
# evaluation results of the models for each usage factor.
#
# This is the second step in the hyperparameter tuning process. Episode length
# should already be tuned before.
#
# The other hyperparameters use the default values, except for the episode
# length which uses the found optimal value from the previous step.

import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3 import DQN

from hems.environment import Battery, Home, NetCost
from hems.helper import evaluate, loading
from hems.helper.training import eval_model

sns.set_theme(font_scale=1.2)
colors = sns.color_palette()

SEED = 20254000

SHOW = False
PROG = False
BASELINES = False

TB_LOGS = "out/logs/tb/scaling/"
FIG_NAME = "training/scaling_tuning.png"

usage_factors = [0, 1, 5, 10, 15, 20, 25]

# Load and setup the configuration and the data
config = loading.load_config()
not_tuned_cfg = loading.load_config("config_not_tuned.json")
not_tuned_training = not_tuned_cfg["training"]
config["training"]["model"] = not_tuned_training["model"]
config["training"]["environment"] = not_tuned_training["environment"]
data = loading.setup(config)

# Extract some of the configuration data for easier access
train_cfg = config["training"]
runs = train_cfg["runs"]
# Setup training environment configuration
env_cfg = train_cfg["environment"]
env_cfg["capacity_factor"] = 1

# Retrieve environment objects and data
cost: NetCost = data["cost"]
battery: Battery = data["battery"]
soc_list = data["soc_list"]

train_data = data["train_data"]
test_data = data["test_data"]["data"]
test_names = data["test_data"]["names"]
# Setup the testing environments
test_envs = [Home(test_month, battery, cost) for test_month in test_data]

if BASELINES:
    # Run baselines is specified
    print("Baselines")
    evaluate.run_baselines(test_data, soc_list, cost, battery, test_names, True)

seed = SEED
total_avgs, total_stds, total_medians = [], [], []
# Evaluate the model with different usage factors
for u_factor in usage_factors:
    as_str = f"usage_{u_factor:02}"
    # Setup the environment with defaults and current usage factor
    env_cfg["usage_factor"] = u_factor
    train_env = Home(train_data, battery, cost, **env_cfg)

    # Keep track of the results in total and per test environment
    month_results = [
        {"id": id, "total": [], "usage": [], "capacity": []} for id in test_names
    ]
    env_total, env_usage, env_capacity = [], [], []
    for r in range(runs):
        # Do multiple runs for each configuration to account for variations
        model = DQN(
            env=train_env, seed=seed, tensorboard_log=TB_LOGS, **train_cfg["model"]
        )
        model.learn(
            progress_bar=PROG, tb_log_name=f"{as_str}_run_{r:02}", **train_cfg["learn"]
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
        env_total.append(eval["total"])
        env_usage.append(eval["usage"])
        env_capacity.append(eval["capacity"])

    # Calculate averages and standard deviations for each test environment
    month_results = [
        evaluate.results_to_dict(m_env["total"], m_env["usage"], m_env["capacity"])
        for m_env in month_results
    ]
    results = evaluate.results_to_dict(env_total, env_usage, env_capacity)
    results["environments"] = month_results
    # Save for easier plotting
    total_avgs.append(results["total"])
    total_stds.append(results["std"])
    total_medians.append(results["median"])

    evaluate.print_evaluation(results, True, test_names, as_str)

fig = plt.figure(figsize=(9, 6))
# Based on: https://stackoverflow.com/a/7558990
lower, upper = zip(
    *[(avg - std, avg + std) for avg, std in zip(total_avgs, total_stds)]
)
plt.plot(usage_factors, total_avgs, "o--", color=colors[0], label="Gemiddelde")
plt.fill_between(usage_factors, lower, upper, color=colors[0], alpha=0.2, label="±1 SD")
plt.plot(usage_factors, total_medians, "o--", label="Mediaan", color=colors[1])

plt.xlabel("Verbruiksfactor")
plt.ylabel("Totale kosten (€)")
plt.legend()
plt.tight_layout(pad=0.4)
if FIG_NAME:
    plt.savefig(config["fig_dir"] + FIG_NAME, dpi=300)
if SHOW:
    plt.show()
