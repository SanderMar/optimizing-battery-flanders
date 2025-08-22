# Script to evaluate the effect of scaling the reward components on the results.
#
# The script goes over different scaling factors for the usage component, while
# the capacity component is kept constant. Multiple DQN models are trained for
# each factor and the average results are plotted for the different factors.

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

SEED = 20254000

FIG_NAME = "trained/scaling_factors.png"

USAGE_FACTORS = [0, 1, 5, 10, 15, 20, 25]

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
for u_factor in USAGE_FACTORS:
    env_cfg["usage_factor"] = u_factor
    train_env = Home(train_data, battery, cost, **env_cfg)

    run_totals = []
    for _ in range(runs):
        callback = EvalCallback(test_envs, soc_list, eval_freq=100_000)
        model = DQN(env=train_env, seed=seed, **train_cfg["model"])
        model.learn(callback=callback, **train_cfg["learn"])
        run_totals.append(callback.best_total)
        seed += 1

    run_avg = float(np.mean(run_totals))
    run_std = float(np.std(run_totals))
    totals.append(run_avg)
    medians.append(float(np.median(run_totals)))
    lower.append(run_avg - run_std)
    upper.append(run_avg + run_std)

fig = plt.figure()
plt.plot(USAGE_FACTORS, totals, "o--", label="Gemiddelde", color=colors[0])
plt.fill_between(USAGE_FACTORS, lower, upper, alpha=0.2, label="±1 SD", color=colors[0])
plt.plot(USAGE_FACTORS, medians, "o--", label="Mediaan", color=colors[1])

plt.xlabel("Verbruiksfactor")
plt.ylabel("Totale kosten (€)")
plt.legend()
plt.tight_layout(pad=0.4)
fig.savefig(path.join(config["fig_dir"], FIG_NAME))
