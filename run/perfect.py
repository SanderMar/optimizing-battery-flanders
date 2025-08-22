# Script to run the testing scenario with models trained using perfect
# knowledge of the interval for which the action is chosen. This means that
# these models know the exact usage and production for said interval.
#
# Models should be trained with the `train/perfect.py` script and saved in the
# `out/models/perfect/` directory with the format `XX.zip`.

from hems.environment import PerfectHome
from hems.helper import loading
from .utils.runner import Runner

models = "out/models/perfect/"

config = loading.load_config()

runner = Runner(config, models, "trained/perfect/", env_class=PerfectHome)
runner.run(include_weeks=False)
