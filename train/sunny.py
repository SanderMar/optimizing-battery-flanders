# Script to train DQN models for the HEMS environment using only months with
# high solar production. Novermber to February are excluded from the training.
#
# 10 models are trained, each using a different seed. The best parameter values
# of each model are saved in the `out/models/sunny/` directory using the format
# `XX.zip` where XX is the zero padded model number.

from os import path as osp

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from stable_baselines3 import DQN

from hems.environment import Battery, Home, NetCost
from hems.helper import evaluate, loading
from hems.helper.callback import EvalCallback

sns.set_theme(font_scale=1.2)
colors = sns.color_palette()

SEED = 20254000

SHOW = False
PROG = False

MODEL_PATH = "out/models/sunny/"
TB_LOGS = "out/logs/tb/sunny/"
FIG_NAME = "training/sunny/training.png"

TOTAL_STEPS = 2_500_000


def step_func(current_step: int) -> int:
    if current_step < 250_000:
        return 50_000
    return 250_000


config = loading.load_config()
sunny_conf = loading.load_config("config_sunny.json")
config["training"]["train_months"] = sunny_conf["training"]["train_months"]
config["training"]["test_months"] = sunny_conf["training"]["test_months"]
data = loading.setup(config)

fig_path = osp.join(config["fig_dir"], FIG_NAME if FIG_NAME else "")

train_cfg = config["training"]
runs = train_cfg["runs"]

cost: NetCost = data["cost"]
battery: Battery = data["battery"]
soc_list = data["soc_list"]

train_data = data["train_data"]
test_data = data["test_data"]["data"]
test_names = data["test_data"]["names"]

train_env = Home(train_data, battery, cost, **train_cfg["environment"])
test_envs = [Home(test_month, battery, cost) for test_month in test_data]

seed = SEED
evaluation_steps = []
totals_per_run = []
usage_per_run = []
capacity_per_run = []
for r in range(runs):
    if seed is not None:
        seed += 1
    callback = EvalCallback(
        test_envs,
        soc_list,
        eval_schedule=step_func,
        model_path=osp.join(MODEL_PATH, f"{r + 1:02}"),
    )
    model = DQN(env=train_env, seed=seed, tensorboard_log=TB_LOGS, **train_cfg["model"])
    model.learn(
        TOTAL_STEPS, progress_bar=PROG, tb_log_name=f"run_{r + 1:02}", callback=callback
    )

    evaluation_steps = callback.evaluation_steps
    totals_per_run.append(callback.evaluation_totals)
    usage_per_run.append(callback.evaluation_usages)
    capacity_per_run.append(callback.evaluation_capacities)


totals_per_steps = list(zip(*totals_per_run))
usage_per_steps = list(zip(*usage_per_run))
capacity_per_steps = list(zip(*capacity_per_run))

totals = [np.mean(totals) for totals in totals_per_steps]
stds = [np.std(totals) for totals in totals_per_steps]
lower = [mean - std for mean, std in zip(totals, stds)]
upper = [mean + std for mean, std in zip(totals, stds)]
medians = [np.median(totals) for totals in totals_per_steps]

print("Results:")
for i, step_cnt in enumerate(evaluation_steps):
    eval = {
        "total": totals[i],
        "std": stds[i],
        "median": medians[i],
        "usage": np.mean(usage_per_steps[i]),
        "capacity": np.mean(capacity_per_steps[i]),
    }
    evaluate.print_evaluation(eval, False, name=f"steps: {step_cnt}")

# Plot training results per run
fig = plt.figure()
for r, r_totals in enumerate(totals_per_run):
    plt.plot(evaluation_steps, r_totals, color=colors[r], label=f"Model {r + 1}")
    min_idx = r_totals.index(min(r_totals))
    plt.plot(evaluation_steps[min_idx], r_totals[min_idx], "*", color=colors[r])
plt.xlabel("Trainingsstappen")
plt.ylabel("Totale kosten (€)")
plt.legend(loc="upper right")
plt.tight_layout(pad=0.4)
if FIG_NAME:
    fig.savefig(fig_path.replace(".png", "-runs.png"))

# Plot aggregated training results
fig = plt.figure()
plt.plot(evaluation_steps, totals, label="Gemiddelde", color=colors[0])
plt.fill_between(
    evaluation_steps, lower, upper, color=colors[0], alpha=0.2, label="±1 SD"
)
plt.plot(evaluation_steps, medians, label="Mediaan", color=colors[1])
plt.xlabel("Trainingsstappen")
plt.ylabel("Totale kosten (€)")
plt.legend()
plt.tight_layout(pad=0.4)
if FIG_NAME:
    fig.savefig(fig_path)

if SHOW:
    plt.show()
