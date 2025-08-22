# Script to run the base testing scenario.
#
# Models should be trained with the `train/base.py` script and saved in the
# `out/models` directory with the format `base-XX.zip`.

from hems.helper import loading

from .utils.runner import Runner

models = "out/models/base-"

config = loading.load_config()

runner = Runner(config, models, "trained/base/")
runner.run(include_weeks=True)
