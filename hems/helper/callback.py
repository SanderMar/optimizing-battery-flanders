from collections.abc import Callable

from stable_baselines3.common.callbacks import BaseCallback

from hems.environment import Home

from .evaluate import evaluate
from .training import eval_model


class EvalCallback(BaseCallback):
    """
    A custom callback for evaluation during the training period.
    """

    def __init__(
        self,
        eval_env: Home | list,
        soc_levels: list[float],
        eval_freq: int | None = 1000,
        eval_schedule: Callable[[int], int] | None = None,
        model_path: str | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        if eval_freq is None and eval_schedule is None:
            raise ValueError(
                "Either eval_freq or eval_schedule must be provided for evaluation."
            )
        if not isinstance(eval_env, list):
            eval_env = [eval_env]
        self.eval_env = eval_env
        self.soc_levels = soc_levels

        self.eval_freq = eval_freq
        self.eval_schedule = eval_schedule

        self.evaluation_totals = []
        self.evaluation_usages = []
        self.evaluation_capacities = []
        self.evaluation_steps = []

        self.best_steps = 0
        self.best_total = float("inf")
        self.model_path = model_path

        # Create the log directory if it doesn't exist
        # if self.log_path is not None:
        #     os.makedirs(self.log_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.eval_schedule is not None:
            self.eval_freq = self.eval_schedule(self.num_timesteps)
        elif self.eval_freq is None:
            return True
        if self.n_calls % self.eval_freq == 0:
            # Perform evaluation using your custom function
            eval = evaluate(
                self.eval_env,
                self.soc_levels,
                lambda d, soc: eval_model(self.model, d, soc),
            )
            total = eval["total"]
            self.evaluation_totals.append(total)  # Current result
            self.evaluation_usages.append(eval["usage"])
            self.evaluation_capacities.append(eval["capacity"])
            self.evaluation_steps.append(self.num_timesteps)  # Current step

            if self.verbose > 0:
                print(
                    f"Eval at step {self.num_timesteps}: Mean Custom Cost = {eval['total']:.2f}"
                )
            if total < self.best_total:
                self.best_total = total
                self.best_steps = self.num_timesteps
                if self.model_path is not None:
                    self.model.save(self.model_path)
        return True  # Continue training
