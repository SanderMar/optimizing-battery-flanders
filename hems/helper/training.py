from datetime import datetime
import seaborn as sns

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from hems.environment import Home, NetCost


def eval_model(model, env: Home, start_soc=0, title=None, plot=False):
    soc_list, load_list, date_list = simulate(model, env, start_soc)
    price_list = env.cost.get_prices(date_list)
    t_cost, u_cost, c_cost, u_hist = calc_accumulated_cost(
        date_list, load_list, env.cost, env.time_delta
    )
    cycli = calc_cycli(soc_list, env.battery.cap)

    if plot:
        plot_run(
            date_list, soc_list, price_list, load_list, env.time_delta, u_hist, title
        )
    return t_cost, u_cost, c_cost, cycli


def simulate(model, env: Home, start_soc=0):
    # Setup the environment
    state, _ = env.reset(soc=start_soc, random=False)
    done = False
    # Some lists to store useful data
    soc_list = [state[0]]
    load_list = []
    date_list = []
    # Do a run through the data
    while not done:
        # Choose an action and step through the environment
        action, _ = model.predict(state, deterministic=True)
        state, _, done, _, info = env.step(action)
        # Save the data
        soc_list.append(state[0])
        load_list.append(info["net-load"])
        date_list.append(info["date"])

    return (
        soc_list,
        load_list,
        date_list,
    )


def calc_cycli(soc_list: list[float], battery_cap: float):
    """
    Calculate the number of discharge cycles based from the state of charge
    (SoC) history of the battery.

    Parameters
    ----------
    soc_list : list[float]
        History of the state of charge, in kWh, of the battery per time step.
    battery_cap : float
        The capacity of the battery in kWh.

    Returns
    -------
    float
        The number of discharge cycles that took place.
    """
    total_discharge = sum(i - j for i, j in zip(soc_list, soc_list[1:]) if i > j)
    return total_discharge / battery_cap if battery_cap > 0 else 0


def calc_accumulated_cost(
    dates: list[datetime], usages: list, cost_m: NetCost, time_delta: float = 0.25
):
    """
    Calculate the accumulated cost of the loads over the given dates.
    Includes usage cost and capacity tariff.

    Parameters
    ----------
    dates : list
        List of dates for each energy usage point.
        Should be in the same order as the usage list.
    usages : list
        List of energy usage for each date in kWh.
        Should be in the same order as the dates.
    cost_m : NetCost
        The cost model to use. Should include usage costs for the given dates.
    time_delta : float
        The time delta between the dates in hours.
        Default is 0.25 (15 minutes).

    Returns
    -------
    float
        The total cost of the given energy usage.
    float
        The usage component of the cost.
    float
        The capacity tariff component of the cost.
    list[float]
        The accumulating history of the usage costs.
    """
    # Keep track of usage costs and capacity tariff separately.
    usage_costs = []  # History of usage costs
    usage_cost = 0
    capacity_cost = 0

    # Keep track of monthly peak for capacity tariff.
    cur_m = dates[0].month
    month_peak = 2.5
    for date, usage in zip(dates, usages):
        if date.month != cur_m:
            # A new month!
            # Capacity tariff for the previous month is calculated
            # and the monthly peak is reset for the new month.
            capacity_cost += cost_m.calc_capacity_tariff(month_peak)
            month_peak = 2.5  # Minimum monthly peak is 2.5 kW
            cur_m = date.month  # Update current month

        # Update the monthly peak if necessary.
        # Needs to be converted from kWh to kW (P[kW] = E[kWh] / T[h]).
        power_draw = usage / time_delta
        month_peak = max(month_peak, power_draw)

        # Calculate the costs for the energy usage.
        usage_cost += cost_m.calc_cost(usage, date)
        usage_costs.append(usage_cost)

    # The capacity tariff for the current month has not yet been added.
    # We do this here.
    capacity_cost += cost_m.calc_capacity_tariff(month_peak)

    total_cost = usage_cost + capacity_cost
    return total_cost, usage_cost, capacity_cost, usage_costs


def plot_run(
    index,
    soc_list,
    price_list,
    load_list,
    time_delta=0.25,
    accumulated_cost=[],
    title=None,
):
    fig, ax = plt.subplots()
    colors = sns.color_palette()

    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    ax.plot(
        index,
        price_list,
        label="Prijs (€/kWh $\\times 10$)",
        linestyle="--",
        color=colors[1],
    )
    peak_indices, peaks = extract_peaks(index, load_list, time_delta)
    ax.plot(
        peak_indices,
        peaks,
        label="Piek (kW)",
        marker="*",
        linestyle="None",
        color=colors[3],
    )
    if accumulated_cost:
        ax.plot(
            index,
            accumulated_cost,
            label="Geaccumuleerde verbruikskosten (€)",
            linestyle="--",
            color=colors[4],
        )
    ax.plot(index, load_list, label="Net lading (kWh)", linestyle="-", color=colors[2])
    ax.plot(index, soc_list[:-1], label="SOC", color=colors[0])
    ax.set_xlabel("Tijd")
    ax.legend(loc="upper left")
    if title:
        fig.suptitle(title)
    fig.tight_layout(pad=0.4)


def extract_peaks(index: list[datetime], load_list: list[float], time_delta=0.25):
    indices = []
    peaks = []
    cur_m = index[0].month
    peak_date = index[0]
    cur_peak = 2.5
    for date, load in zip(index, map(lambda x: x / time_delta, load_list)):
        if date.month != cur_m:
            indices.append(peak_date)
            peaks.append(cur_peak)
            cur_m = date.month
            peak_date = date
            cur_peak = max(2.5, load)
        elif load > cur_peak:
            peak_date = date
            cur_peak = load
    indices.append(peak_date)
    peaks.append(cur_peak)
    return indices, peaks
