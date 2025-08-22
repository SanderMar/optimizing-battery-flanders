from datetime import datetime, timedelta

import numpy as np
import pandas as pd


class NetCost:
    """
    A model to calculate the cost of using the grid at specific times based on
    the market prices for energy and the capacity tariff.

    The usage and injection prices are calculated based on the market prices
    using the formula `(A * Spot) + B`. The parameters `A` and `B` can differ
    between usage and injection. For injection, `B` will be subtracted from the
    price instead of added.
    """

    def __init__(
        self,
        market_prices: pd.DataFrame,
        capacity_tariff: float,
        usage_scale: float = 1.0,
        usage_fixed: float = 0.0,
        injection_scale: float = 1.0,
        injection_fixed: float = 0.0,
    ) -> None:
        """
        A model to calculate the cost of using the grid at specific times based
        on the market prices for energy and the capacity tariff.

        The usage and injection prices are calculated based on the market
        prices using the formula `(A * Spot) + B`. The parameters `A` and `B`
        can differ between usage and injection prices. For injection, `B` will
        be subtracted from the price instead of added.

        Parameters
        ----------
        market_prices: pd.DataFrame
            DataFrame with date as index and a column `price` with the market
            prices for energy in €/MWh.
        capacity_tariff: float
            The capacity tariff for the grid in €/kW/year.
        usage_scale: float, default=1.0
            The scale factor for the usage price.
            Parameter `A` in the formula.
        usage_fixed: float, default=0.0
            The fixed cost added to the usage price in €cent/kWh.
            Parameter `B` in the formula.
        injection_scale: float, default=1.0
            The scale factor for the injection price.
            Parameter `A` in the formula.
        injection_fixed: float, default=0.0
            The fixed cost subtracted from the injection price in €cent/kWh.
            Parameter `B` in the formula.
        """
        self.start_date = market_prices.index[0]

        self.usage_scale = usage_scale
        self.usage_fixed = usage_fixed
        self.injection_scale = injection_scale
        self.injection_fixed = injection_fixed

        self.usage: np.ndarray = self._calc_usage(market_prices["price"].to_numpy())
        self.injection: np.ndarray = self._calc_injection(
            market_prices["price"].to_numpy()
        )
        self.capacity_tariff = capacity_tariff

    def _calc_usage(self, prices: np.ndarray) -> np.ndarray:
        """
        Calculate the price for using energy from the grid.

        Parameters
        ----------
        prices: np.ndarray
            Numpy array with the market prices for energy in €/MWh.

        Returns
        -------
        np.ndarray
            Numpy array with the prices for using energy from the grid in €/kWh.
        """
        # Usage cost is calculated using the formula:
        # (A * Spot) + B
        # where A scales the spot price and B is an added fixed cost.
        # First convert prices from €/MWh to €cent/kWh, add the fixed cost,
        # convert to €/kWh.
        return ((self.usage_scale * prices / 10) + self.usage_fixed) / 100

    def _calc_injection(self, prices: np.ndarray) -> np.ndarray:
        """
        Calculate the price for injecting energy into the grid.

        Parameters
        ----------
        prices: np.ndarray
            Numpy array with the market prices for energy in €/MWh.

        Returns
        -------
        np.ndarray
            Numpy array with the prices for injecting energy into the grid in
            €/kWh.
        """
        # Injection price is calculated using the formula:
        # (A * Spot) - B
        # where A scales the spot price and B is a subtracted fixed cost.
        return ((self.injection_scale * prices / 10) - self.injection_fixed) / 100

    def _resample(self, data: np.ndarray) -> np.ndarray:
        """
        Resample the data to 15 minute intervals.
        """
        return data.repeat(4)

    def calc_capacity_tariff(self, monthly_peak: float) -> float:
        """
        Calculate the capacity tariff cost for a month.

        Parameters
        ----------
        monthly_peak: float
            The monthly peak in kW.

        Returns
        -------
        float
            The cost of the capacity tariff for the month.
        """
        return monthly_peak * self.capacity_tariff / 12

    def calc_capacity_tariff_inter(
        self, max_power: float, day_intervals: int = 96
    ) -> float:
        """
        Calculate something resembling the capacity tariff.
        Redistributes the cost over the different intervals in the day.

        Parameters
        ----------
        max_power: float
            The maximum average power used in kW.
        day_intervals: int, default=96
            The number of intervals in a day.

        Returns
        -------
        float
            The cost of the capacity tariff.
        """
        cost = max_power * (self.capacity_tariff / (365 * day_intervals))
        return cost

    def get_prices_15min(self):
        """
        Get the usage and injection prices per 15 minute interval in €/kWh.
        """
        return self._resample(self.usage), self._resample(self.injection)

    def calc_cost_i(self, load: float, i: int) -> float:
        """
        Calculate the cost for using the grid at a specific time index.

        Parameters
        ----------
        load: float
            The load on the grid at the time in kWh.
        i: int
            The index of the time to calculate the cost for.

        Returns
        -------
        float
            The cost of using the grid at the time in €.
        """
        price = self.usage[i] if load > 0 else self.injection[i]
        return price * load

    def calc_cost(self, load: float, d: datetime) -> float:
        """
        Calculate the cost for using the grid at a specific time.

        Parameters
        ----------
        load: float
            The load on the grid at the time in kWh.
        d: datetime
            The time to calculate the cost for.

        Returns
        -------
        float
            The cost of using the grid at the time in €.
        """
        return self.calc_cost_i(load, self._date_idx(d))

    def get_price(self, d: datetime) -> float:
        """Get the usage price for the specified datetime."""
        return self.usage[self._date_idx(d)]

    def get_prices(self, dates: list[datetime], scale: float = 10.0) -> list[float]:
        """Get the usage prices for the specified dates, scaled by the given factor."""
        return [self.usage[self._date_idx(d)] * scale for d in dates]

    def _date_idx(self, d: datetime) -> int:
        """
        Calculate the index in the price list for the given date.

        Parameters
        ----------
        d: datetime
            The date for which to calculate the index.

        Returns
        -------
        int
            The index of the date in the price list.
        """
        d = d.replace(minute=0, second=0, microsecond=0)
        # Price list contains a price per hour.
        # We thus need to find the difference in hours between the date and the
        # first date in the price list (assume ascending 'continuous' price list).
        return int((d - self.start_date) / timedelta(hours=1))
