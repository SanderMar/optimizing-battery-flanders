import datetime

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pandas import DataFrame

from .battery import Battery
from .cost import NetCost


def to_cyclic(value, max_value):
    # https://www.sciencedirect.com/science/article/pii/S2352152X24001567
    angle = 2 * np.pi * value / max_value
    return np.sin(angle), np.cos(angle)


class Home(gym.Env):
    """
    A model of a home with a battery and electricity costs consiting of dynamic
    market prices and a capacity tariff.
    """

    def __init__(
        self,
        data: DataFrame,
        battery: Battery,
        net_costs: NetCost,
        train_days: int = 7,
        day_interval: int = 96,
        usage_factor: float = 1,
        capacity_factor: float = 1,
    ) -> None:
        """
        A model of a home with a battery and electricity costs consiting of
        dynamic market prices and a capacity tariff.

        Parameters
        ----------
        data: DataFrame
            DataFrame with date as index a fist column with the electricity demand
            in kWh and a second column with the electricity production in kWh.
        battery: Battery
            The battery to be used in the home.
        net_costs: NetCost
            The cost model to calculate the electricity costs.
        train_days: int, default=7
            The number of days to train the model for; the episode length.
        day_interval: int, default=96
            The number of intervals the data is divided into per day. Assumes
            a default of 15-minute intervals.
        usage_factor: float, default=1
            Factor to scale the usage costs in the reward.
        capacity_factor: float, default=1
            Factor to scale the capacity costs in the reward.
        """
        assert len(data) > 0, "data must not be empty"
        assert train_days > 0, "train_days must be greater than 0"
        assert day_interval > 0, "day_interval must be greater than 0"
        super(Home, self).__init__()

        # Save how many intervals there are in a day.
        self.inter_per_day = day_interval
        # Time between intervals in hours
        self.time_delta = 24 / self.inter_per_day
        self.train_days = train_days

        self.data = data.to_numpy()  # [0] = demand, [1] = production
        self.dates: list[datetime.datetime] = list(data.index)
        self.cost: NetCost = net_costs
        self.battery: Battery = battery

        self.peak_min = 2.5  # kW

        self.u_factor = usage_factor
        self.c_factor = capacity_factor

        # Actions space takes steps of 0.25 from -1 to 1.
        # Negative actions discharge the battery, positive actions charge it.
        self.action_space = spaces.Discrete(9)

        self.state_dim = 11
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float64
        )

    def reset(self, seed=None, options=None, soc=None, random=True):  # pyright: ignore
        # Be sure to seed the random generator
        super().reset(seed=seed)
        # Reset the monthly peak. A minimum of 2.5 kW is always used.
        self.monthly_peak = self.peak_min
        self.cur_month = -1
        if random:
            self._rand_reset()
        else:
            self._start_reset(soc)
        return self._new_state(), {}

    def _rand_reset(self):
        # Get the seeded random generator
        rng = self.np_random
        max_charge = self.battery.cap

        # Start episode at a random day and SoC.
        # Always start at the beginning of the day, for some reason.
        self.cur_soc = rng.choice([0, max_charge / 2, max_charge])
        start_day = rng.integers(
            0, (len(self.data) // self.inter_per_day) - self.train_days + 1
        )
        self.cur_idx = start_day * self.inter_per_day
        # Calculate where the episode should end.
        # Should train for `train_days` days.
        self.stop_idx = self.cur_idx + self.train_days * self.inter_per_day

    def _start_reset(self, soc: float | None):
        if soc is None:
            soc = self.battery.cap
        self.cur_soc = soc
        self.cur_idx = 0
        self.stop_idx = len(self.data)

    def step(self, action):  # pyright: ignore
        # NOTE: Make assumption that solar energy is used first, when available.
        #       Usage order: solar -> battery -> grid
        row = self.data[self.cur_idx]
        # We can use the actual usage data of the current interval to calculate
        # the reward. Otherwise, the reward would contain errors based on the predictions.
        demand = row[0]
        prod = row[1]
        net_load = demand - prod

        # Rescale action to be between -1 and 1 so that it indicates a
        # percentage of the allowed charge/discharge power.
        space_middle = (self.action_space.n - 1) / 2  # type: ignore
        action = (action - space_middle) / space_middle
        # Update SoC using action
        if action != 0:
            to_use = self.battery.get_power(action) * self.time_delta
            self.cur_soc, e_used = self.battery.meet_load(
                self.cur_soc, to_use, self.time_delta
            )
            net_load += e_used

        reward = self._reward(net_load)

        date = self.dates[self.cur_idx]
        # Advance time to go te next state.
        self.cur_idx += 1
        # Train for the set amount of days. There are 96 15-minute intervals per day.
        done = self.cur_idx >= self.stop_idx
        info = {
            "date": date,
            "net-load": net_load,
            "reward": reward,
            "soc": self.cur_soc,
        }
        return self._new_state(), reward, bool(done), False, info

    def _reward(self, load: float, penalty: float = 0) -> float:
        date = self.dates[self.cur_idx]
        usage_costs = self.cost.calc_cost(load, date) * self.u_factor

        # We have the load in kWh, but the capacity tariff is in kW.
        # Calculate the average power draw over the interval.
        # kWh / hour delta = kW
        net_power_draw = load / self.time_delta

        # Give full capacity tariff costs when the peak is increased.
        capacity_costs = 0
        new_peak = max(self.monthly_peak, net_power_draw)
        if new_peak > self.monthly_peak:
            self.monthly_peak = new_peak
            capacity_costs = (
                self.cost.calc_capacity_tariff(self.monthly_peak) * self.c_factor
            )

        return -usage_costs - capacity_costs - penalty

    def _new_state(self):
        if self.cur_idx >= len(self.data):
            state = np.zeros(self.state_dim)
            state[0] = self.cur_soc
            return state

        month = self.dates[self.cur_idx].month
        if month != self.cur_month:
            self.cur_month = month
            self.monthly_peak = self.peak_min

        prev_idx = self.cur_idx - 1
        if prev_idx < 0:
            prev_idx = 0
        # Use data of the previous interval.
        # Otherwise we are leaking information from the future.
        prev_row = self.data[prev_idx]

        time = self.dates[self.cur_idx]
        # Time information gets converted to a cyclic representation to more
        # clearly represent the periodicity of time. This may make it easier for
        # the model to learn daily and weekly patterns.
        # Gotten from: https://www.sciencedirect.com/science/article/pii/S2352152X24001567
        weekday = time.weekday()
        month = time.month
        # First, calculate the interval size in minutes given the amount of intervals per day.
        # Next, calculate how many intervals fit within an hour.
        inter_size = 60 * self.time_delta
        inter_in_hour = 1 / self.time_delta
        # Calculate the interval index in the day.
        min_interval = int(time.hour * inter_in_hour + time.minute // inter_size)

        return np.array(
            [
                self.cur_soc,
                self.monthly_peak,
                # Convert the previous row's demand and production to kW
                prev_row[0] / self.time_delta,
                prev_row[1] / self.time_delta,
                self.cost.get_price(time),
                *to_cyclic(min_interval, self.inter_per_day),  # 2 features
                *to_cyclic(weekday, 7),  # 2 features
                *to_cyclic(month, 12),  # 2 features
            ]
        )


class PerfectHome(Home):
    def _new_state(self):
        state = super()._new_state()
        if self.cur_idx >= len(self.data):
            return state
        cur_row = self.data[self.cur_idx]
        state[2] = cur_row[0] / self.time_delta  # Demand in kW
        state[3] = cur_row[1] / self.time_delta  # Production in kW
        return state
