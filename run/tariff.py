# Script to run the testing scenario with modified capacity tariff price.
#
# Models should be trained with the `train/base.py` script and saved in the
# `out/models` directory with the format `base-XX.zip`.

from hems.helper import loading

from .utils.runner import Runner

models = "out/models/base-"

config = loading.load_config()

# NOTE: Change capacity tariff to 53 eur/kWh/year.
#       Different tested scenario for the paper.
config["price"]["cost"]["capacity_tariff"] = 53

runner = Runner(config, models, "trained/tariff/")
runner.run(include_weeks=True)
