from datetime import timedelta
from os import makedirs
from os import path as osp

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from stable_baselines3 import DQN

from hems.environment import Home
from hems.helper import loading
from hems.helper.baselines import run_naive, run_peak_shaving
from hems.helper.evaluate import evaluate, print_evaluation, run_baselines
from hems.helper.training import eval_model


class Runner:
    def __init__(self, config, models_base, fig_subdir="", env_class=Home):
        sns.set_theme(font_scale=1.2)

        self.models_path = models_base

        self.runs = config["training"]["runs"]
        self.fig_dir = osp.join(config["fig_dir"], fig_subdir)

        data = loading.setup(config)

        self.cost = data["cost"]
        self.battery = data["battery"]
        self.soc_list = data["soc_list"]

        self.test_data = data["test_data"]["data"]
        self.test_names = data["test_data"]["names"]
        self.test_envs = [
            env_class(test_month, self.battery, self.cost)
            for test_month in self.test_data
        ]

    def run(self, device="cpu", include_weeks=False, model_num=10):
        """
        Run the evaluation of the trained models and baselines.

        Any figures are stored in the `fig_subdir` subdirectory of the
        configured figure directory.

        Parameters
        ----------
        device : str, optional
            The device to run the models on.
        include_weeks : bool, optional
            Whether to include a simulation of the first week of each month
            with the specified model.
        model_num : int, optional
            The number of the model to use for the simulations of the weeks.
        """
        self.run_baselines()
        self.run_trained(device)
        if include_weeks:
            self.run_weeks(model_num, device)

    def run_baselines(self):
        print("-=- Baselines -=-")
        print("Reported `SD` is over different start SOC values.")
        run_baselines(
            self.test_data, self.soc_list, self.cost, self.battery, self.test_names
        )

    def run_trained(self, device="cpu"):
        print("-=- Trained models -=-")
        print("Reported `SD` is over the different trained models.")

        evals = []
        for i in range(1, self.runs + 1):
            model = DQN.load(f"{self.models_path}{i:02}.zip", device=device)
            eval = evaluate(
                self.test_envs, self.soc_list, lambda e, soc: eval_model(model, e, soc)
            )
            evals.append(eval)

        keys = ["total", "usage", "capacity", "cycli"]

        vals_per_key = {key: [e[key] for e in evals] for key in keys}
        aggregated = {key: float(np.mean(vals)) for key, vals in vals_per_key.items()}
        aggregated["std"] = float(np.std(vals_per_key["total"]))
        aggregated["cycli_std"] = float(np.std(vals_per_key["cycli"]))
        env_aggregated = []
        for i in range(len(self.test_envs)):
            vals_per_key_at_i = {
                key: [e["environments"][i][key] for e in evals] for key in keys
            }
            i_aggregated = {
                key: float(np.mean(vals)) for key, vals in vals_per_key_at_i.items()
            }
            i_aggregated["std"] = float(np.std(vals_per_key_at_i["total"]))
            i_aggregated["cycli_std"] = float(np.std(vals_per_key_at_i["cycli"]))
            env_aggregated.append(i_aggregated)
        aggregated["environments"] = env_aggregated  # pyright: ignore

        print_evaluation(
            aggregated, per_env=True, env_names=self.test_names, name="Trained Models"
        )

    def run_weeks(self, model_num=10, device="cpu"):
        if not osp.exists(self.fig_dir):
            makedirs(self.fig_dir)
        for month, name in zip(self.test_data, self.test_names):
            first_monday = month.index[0]
            for i in month.index:
                if i.weekday() == 0:
                    first_monday = i
                    break
            second_monday = first_monday + timedelta(days=7) - timedelta(seconds=1)
            first_week = month.loc[first_monday:second_monday]

            env = Home(first_week, self.battery, self.cost)
            model = DQN.load(f"{self.models_path}{model_num:02}.zip", device=device)
            eval_model(model, env, 0, plot=True)
            plt.savefig(osp.join(self.fig_dir, f"{name}-dqn.png"))
            run_naive(first_week, self.cost, self.battery, 0, plot=True)
            plt.savefig(osp.join(self.fig_dir, f"{name}-naive.png"))
            run_peak_shaving(first_week, self.cost, self.battery, 0, plot=True)
            plt.savefig(osp.join(self.fig_dir, f"{name}-shaving.png"))
        plt.close()
