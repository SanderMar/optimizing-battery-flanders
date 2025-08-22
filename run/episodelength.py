# Script to evaluate the effect of episode length on results.
#
# The script goes over different episode lengths, trains multiple DQN models
# for each value and plots the combined evaluation results for the different
# lengths.

from os import path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from stable_baselines3 import DQN

from hems.environment import Battery, Home, NetCost
from hems.helper import loading
from hems.helper.callback import EvalCallback

sns.set_theme(font_scale=1.2)
colors = sns.color_palette()

SEED = 20251000

FIG_NAME = "trained/episode_length.png"

EPISODE_LENGTHS = [1, 4, 7, 10, 14, 31, 62]

config = loading.load_config()
config["training"]["learn"]["total_timesteps"] = 1_000_000
data = loading.setup(config)

train_cfg = config["training"]
env_cfg = train_cfg["environment"]
runs = 5

cost: NetCost = data["cost"]
battery: Battery = data["battery"]
soc_list = data["soc_list"]

train_data = data["train_data"]
test_data = data["test_data"]["data"]

test_envs = [Home(test_month, battery, cost) for test_month in test_data]

seed = SEED
totals, medians, lower, upper = [], [], [], []
for ep_length in EPISODE_LENGTHS:
    env_cfg["train_days"] = ep_length
    train_env = Home(train_data, battery, cost, **env_cfg)

    run_totals = []
    for _ in range(runs):
        callback = EvalCallback(test_envs, soc_list, eval_freq=100_000)
        model = DQN(env=train_env, seed=seed, **train_cfg["model"])
        model.learn(callback=callback, **train_cfg["learn"])
        run_totals.append(callback.best_total)
        seed += 1

    # Save results for current episode length
    total_avg = float(np.mean(run_totals))
    total_std = float(np.std(run_totals))
    totals.append(total_avg)
    medians.append(float(np.median(run_totals)))
    lower.append(total_avg - total_std)
    upper.append(total_avg + total_std)

fig = plt.figure()
plt.plot(EPISODE_LENGTHS, totals, "o--", label="Gemiddelde", color=colors[0])
plt.fill_between(
    EPISODE_LENGTHS, lower, upper, alpha=0.2, color=colors[0], label="±1 SD"
)
plt.plot(EPISODE_LENGTHS, medians, "o--", label="Mediaan", color=colors[1])

plt.xlabel("Episode lengte (dagen)")
plt.ylabel("Totale kosten (€)")
plt.legend()
plt.tight_layout(pad=0.4)
fig.savefig(path.join(config["fig_dir"], FIG_NAME))
