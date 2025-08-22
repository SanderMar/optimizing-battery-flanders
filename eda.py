import calendar

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from hems.data import ElectricityLoader


YEAR = 2024

LOW_Q = 0.25
HIGH_Q = 0.75

sns.set_theme(font_scale=1.2)
colors_m = sns.color_palette("husl", 12)
colors = sns.color_palette()

loader = ElectricityLoader("./data/electricity-data.csv")
loader.load_processed()

data = loader.get_data()
# Select only 2024 data
data: pd.DataFrame = data[data.index.year == YEAR]  # type: ignore
del loader

######
# Some capacity tarif calculations
total_demand = data["demand"].sum()
total_prod = data["production"].sum()
print(f"Total usage:\t\t{total_demand:.2f} kWh")
print(f"Total production:\t{total_prod:.2f} kWh")
print(f"Difference:\t\t{total_demand - total_prod:.2f} kWh")
print()

######
# Data setup
data = data / 0.25
data["time"] = data.index.time  # type: ignore
data["month"] = data.index.month  # type: ignore
data["weekend"] = data.index.weekday >= 5  # type: ignore
# data = data[data.index.month > 4]  # type: ignore

########
# Common Data
times_15min = [x / 4 for x in range(96)]
xticks = list(range(0, 25, 2))

######
# Plot averages for all months together
grouped = (
    data[["demand", "production", "time", "month"]]
    .groupby(["month", "time"])
    .mean()
    .unstack(level=0)
)

fig_d = plt.figure(1, figsize=(8, 5.50))
ax_d = fig_d.add_subplot(111)
fig_p = plt.figure(2, figsize=(8, 5.50))
ax_p = fig_p.add_subplot(111)

for month in grouped.columns.levels[1]:  # type: ignore
    color = colors_m[month - 1]
    label = calendar.month_abbr[month]
    ax_d.plot(times_15min, grouped["demand"][month], color=color, label=label)
    ax_p.plot(times_15min, grouped["production"][month], color=color, label=label)

ax_d.set_ylabel("Vraag (kW)")
ax_d.set_xlabel("Uur")
ax_d.set_xticks(xticks)
ax_p.set_ylabel("Productie (kW)")
ax_p.set_xlabel("Uur")
ax_p.set_xticks(xticks)

# fig.legend()
ax_d.legend(loc="upper left", ncol=2)
fig_d.tight_layout(pad=0.4)
fig_d.savefig("./out/figures/eda/demand_profile_per_month.png", dpi=300)
ax_p.legend(loc="upper left", ncol=2)
fig_p.tight_layout(pad=0.4)
fig_p.savefig("./out/figures/eda/prod_profile_per_month.png", dpi=300)

######
# Plot averages by day type
grouped = data[["demand", "time", "weekend"]].groupby(["weekend", "time"])
means = grouped.mean().unstack(level=0)
stds = grouped.std().unstack(level=0)  # type:ignore
low_std = means - stds
high_std = means + stds

fig = plt.figure(figsize=(8, 5.50))
# Plot means and stds
for day_type in means.columns.levels[1]:  # type: ignore
    type_str = "Weekend" if day_type else "Weekdag"
    plt.plot(
        times_15min,
        means["demand"][day_type],
        color=colors[day_type],
        label=f"{type_str} gemiddelde",
    )
    plt.fill_between(
        times_15min,
        low_std["demand"][day_type],
        high_std["demand"][day_type],
        color=colors[day_type],
        alpha=0.3,
        label="±1 SD",
    )

# Plot median and quantiles
# medians = grouped.median().unstack(level=0)
# p_low = grouped.quantile(LOW_Q).unstack(level=0)  # Use median with this
# p_high = grouped.quantile(HIGH_Q).unstack(level=0)
# for day_type in means.columns.levels[1]:  # type: ignore
#     type_str = "Weekend" if day_type else "Weekdag"
#     plt.plot(
#         times_15min,
#         medians["demand"][day_type],
#         color=colors[day_type],
#         label=f"{type_str} mediaan",
#     )
#     plt.fill_between(
#         times_15min,
#         p_low["demand"][day_type],
#         p_high["demand"][day_type],
#         color=colors[day_type],
#         alpha=0.3,
#         label="Q1-Q3",
#     )

plt.xlabel("Uur")
plt.xticks(xticks)
plt.ylabel("kW")
plt.legend()
plt.tight_layout(pad=0.4)
plt.savefig("./out/figures/eda/dayprofile_per_weekday.png", dpi=300)

plt.show()
