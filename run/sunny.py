# Script to run the testing scenario with models trained only on the sunny
# months (November to Februari excluded from training and evaluation).
#
# Models should be trained with the `train/sunny.py` script and saved in the
# `out/models/sunny/` directory with the format `XX.zip`.

from hems.helper import loading
from .utils.runner import Runner

models = "out/models/sunny/"

config = loading.load_config()
sunny_conf = loading.load_config("config_sunny.json")
config["training"]["train_months"] = sunny_conf["training"]["train_months"]
config["training"]["test_months"] = sunny_conf["training"]["test_months"]

runner = Runner(config, models, "trained/sunny/")
runner.run(include_weeks=False)
