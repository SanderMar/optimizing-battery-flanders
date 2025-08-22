# Script to run the testing scenario with modified battery specifications.
#
# Models should be trained with the `train/base.py` script and saved in the
# `out/models` directory with the format `base-XX.zip`.

from hems.helper import loading

from .utils.runner import Runner

models = "out/models/base-"

config = loading.load_config()

config["battery"] = {
    "capacity": 10.6,  # kWh
    "max_input": 5.5,  # kW
    "max_output": 5.5,  # kW
    "efficiency": 0.985,  # sqrt(0.975) = sqrt(roundtrip efficiency)
}

runner = Runner(config, models, "trained/battery/")
runner.run(include_weeks=True)
