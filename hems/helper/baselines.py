import pandas as pd

from hems.environment import Battery, NetCost

from .training import calc_accumulated_cost, calc_cycli, plot_run


def run_nothing(data: pd.DataFrame, cost: NetCost):
    loads = data["demand"] - data["production"]
    dates = data.index

    t_cost, u_cost, c_cost, _ = calc_accumulated_cost(dates, loads, cost)  # pyright: ignore
    return t_cost, u_cost, c_cost, 0


def run_naive(
    data: pd.DataFrame, cost: NetCost, battery: Battery, start_soc=0.0, plot=False
):
    loads = []
    soc = start_soc
    soc_list = [soc]
    for _, row in data.iterrows():
        demand = row["demand"]
        prod = row["production"]
        net_load = demand - prod

        if net_load > 0:
            # Discharge battery
            soc, e_received = battery.discharge(soc, net_load)
            net_load -= e_received
        elif net_load < 0:
            # Charge battery
            soc, e_charge = battery.charge(soc, abs(net_load))
            net_load += e_charge
        loads.append(net_load)
        soc_list.append(soc)

    price_list = cost.get_prices(data.index)  # pyright: ignore
    t_cost, u_cost, c_cost, u_hist = calc_accumulated_cost(data.index, loads, cost)  # pyright: ignore
    cycli = calc_cycli(soc_list, battery.cap)

    if plot:
        plot_run(
            data.index,
            soc_list,
            price_list,
            loads,
            accumulated_cost=u_hist,
        )
    return t_cost, u_cost, c_cost, cycli


def run_peak_shaving(
    data: pd.DataFrame, cost: NetCost, battery: Battery, start_soc=0.0, plot=False
):
    loads = []
    soc = start_soc
    soc_list = [soc]

    cur_month = data.index[0].month  # pyright: ignore
    cur_peak = 2.5
    for date, row in data.iterrows():
        demand = row["demand"]
        prod = row["production"]
        net_load = demand - prod
        power_draw: float = net_load / 0.25  # pyright: ignore

        if net_load < 0:
            # Putting energy on the grid
            # Charge battery
            soc, e_charge = battery.charge(soc, abs(net_load))
            net_load += e_charge
        elif net_load > 0:
            # Taking energy from the grid
            # Try to limit the peak to the current maximum peak using the battery
            # Update current peak if it gets increased
            this_month = date.month  # pyright: ignore
            if this_month != cur_month:
                # Reset if new month
                cur_peak = 2.5
                cur_month = this_month

            # Calculate how much we are over the peak
            exceeding = power_draw - cur_peak
            if exceeding > 0:
                # The power draw exceeds the current peak, try to shave it
                exceeding_energy = exceeding * 0.25
                # Discharge battery to try to limit the peak
                soc, e_received = battery.discharge(soc, exceeding_energy)
                # Update the net load using the battery received energy
                net_load -= e_received
                # This results in a new peak
                # Update the current peak if we exceed it
                new_peak: float = net_load / 0.25  # pyright: ignore
                if new_peak > cur_peak:
                    cur_peak = new_peak
        loads.append(net_load)
        soc_list.append(soc)

    price_list = cost.get_prices(data.index)  # pyright: ignore
    t_cost, u_cost, c_cost, u_hist = calc_accumulated_cost(data.index, loads, cost)  # pyright: ignore
    cycli = calc_cycli(soc_list, battery.cap)

    if plot:
        plot_run(
            data.index,
            soc_list,
            price_list,
            loads,
            accumulated_cost=u_hist,
        )
    return t_cost, u_cost, c_cost, cycli
