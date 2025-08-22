import calendar
import json
from os import path as os_path

from hems.data import PriceLoader, ElectricityLoader
from hems.environment import Battery, NetCost


def load_config(filename: str = "config.json", dir: str = "configs"):
    """Load the specified configuration file."""
    with open(os_path.join(dir, filename), "r") as file:
        config = json.load(file)
    return config


def setup(config: dict):
    """Setup environment objects and data using the provided configuration."""
    # Specific configuration sections for easy access
    data_cfg = config["data"]
    price_cfg = config["price"]
    train_cfg = config["training"]

    # Load in the electricity and price data
    data_loader = ElectricityLoader(data_cfg["file"])
    data_loader.load_processed()
    price_loader = PriceLoader(price_cfg["file"])
    price_loader.load_processed()

    # Some environment configuration
    battery = Battery(**config["battery"])
    cost = NetCost(price_loader.get_data(), **price_cfg["cost"])
    # List of start state of charge values for the evaluation. The list depends
    # on the battery capacity. Start percentages are given in the
    # configuration.
    soc_list = list(map(lambda x: x * battery.cap, train_cfg["soc_percentages"]))

    year = None
    if "year" in data_cfg:
        # We might want to use a specific year for the data
        year = data_cfg["year"]

    train_data = data_loader.get_months(train_cfg["train_months"], year)
    # Test months are kept separate to allow evaluating per test month.
    test_data_months = []
    test_data_names = []
    for month in train_cfg["test_months"]:
        test_data_months.append(data_loader.get_months([month], year))
        test_data_names.append(calendar.month_abbr[month])

    return {
        "train_data": train_data,
        "test_data": {"data": test_data_months, "names": test_data_names},
        "battery": battery,
        "cost": cost,
        "soc_list": soc_list,
    }
