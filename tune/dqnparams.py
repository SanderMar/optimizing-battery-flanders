# Script to find the optimal DQN hyperparameters. This is done using Optuna.
# For each trial, multiple models are trained and the average evaluation
# results are used to evaluate the trial.
#
# This is the third and final step of the hyperparameter tuning process. Both
# the episode length and the usage scaling factor should already be tuned. The
# tuned values for both these parameters are used.


import numpy as np
import optuna
from stable_baselines3 import DQN

from hems.environment import Battery, Home, NetCost
from hems.helper import evaluate, loading
from hems.helper.training import eval_model

SEED = 20252000


net_arch = [[64, 64], [128, 128], [256, 256]]


def get_params(trial: optuna.Trial) -> dict:
    net_arch_i = trial.suggest_categorical("net_arch", [0, 1, 2])
    return {
        "gamma": trial.suggest_float("gamma", 0.8, 0.9999),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "exploration_fraction": trial.suggest_float("exploration_fraction", 0.1, 0.5),
        "exploration_final_eps": trial.suggest_float(
            "exploration_final_eps", 0.01, 0.1
        ),
        # "train_freq": trial.suggest_categorical("train_freq", [1, 4, 8, 96]),
        "batch_size": trial.suggest_int("batch_size", 16, 256, log=True),
        "buffer_size": trial.suggest_int("buffer_size", 10_000, 1_000_000, log=True),
        "target_update_interval": trial.suggest_int(
            "target_update_interval", 250, 25_000, log=True
        ),
        "policy_kwargs": {
            "net_arch": net_arch[net_arch_i],
        },
    }


config = loading.load_config()
data = loading.setup(config)

train_cfg = config["training"]
# Reduced number of runs for tuning, offset by more trials
runs = 5

cost: NetCost = data["cost"]
battery: Battery = data["battery"]
soc_list = data["soc_list"]

train_data = data["train_data"]
test_data = data["test_data"]["data"]
test_names = data["test_data"]["names"]

train_env = Home(train_data, battery, cost, **train_cfg["environment"])
test_envs = [Home(test_month, battery, cost) for test_month in test_data]


def objective(trial: optuna.Trial) -> float:
    global SEED
    params = get_params(trial)
    params["policy"] = train_cfg["model"]["policy"]
    params["device"] = train_cfg["model"]["device"]
    totals = []
    for _ in range(runs):
        if SEED is not None:
            SEED += 1
        model = DQN(env=train_env, seed=SEED, **params)
        model.learn(**train_cfg["learn"])
        eval = evaluate.evaluate(
            test_envs, soc_list, lambda d, soc: eval_model(model, d, soc)
        )
        totals.append(eval["total"])
    return float(np.mean(totals))


sampler = optuna.samplers.TPESampler(seed=SEED)
study = optuna.create_study(direction="minimize", sampler=sampler)
try:
    study.optimize(objective, n_trials=50)
except KeyboardInterrupt:
    print("Optimization interrupted.")


top_trials = sorted(study.trials, key=lambda t: t.value if t.value else float("inf"))[
    :5
]
for i, trial in enumerate(top_trials):
    print(f"Top {i + 1} trial:")
    print(f"\tValue: {trial.value}")
    print("\tParams:")
    for key, value in trial.params.items():
        print(f"\t\t{key}: {value}")

print("\nBest parameters found:")
print(f"Value: {study.best_value}")
for key, value in study.best_params.items():
    print(f"{key}: {value}")
