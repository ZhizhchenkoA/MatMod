"""Орбита по полному TLE из условия и даты имеющихся наборов элементов."""

import csv
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime


folder = Path(__file__).resolve().parent
with (folder / "tle_57171.txt").open(encoding="utf-8") as file:
    lines = file.read().splitlines()
satellite = Satrec.twoline2rv(lines[1], lines[2])
epoch = sat_epoch_datetime(satellite)
period = 2 * np.pi / satellite.no_kozai * 60  # с

# Два витка, симметрично относительно эпохи TLE. SGP4 выдаёт TEME и км.
times = np.linspace(-period, period, 1501)
positions = []
for seconds in times:
    error, position, velocity = satellite.sgp4(
        satellite.jdsatepoch, satellite.jdsatepochF + seconds / 86400
    )
    if error:
        raise ValueError(f"Ошибка SGP4 {error} при t = {seconds:.0f} с")
    positions.append(position)
positions = np.array(positions)
point = positions[len(times) // 2]

with (folder / "orbit_57171.csv").open(encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))
rows.sort(key=lambda row: row["epoch_utc"])
history_time = [datetime.fromisoformat(row["epoch_utc"]) for row in rows]
height = [float(row["height_km"]) for row in rows]

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
fig = plt.figure(figsize=(14, 9), constrained_layout=True)
ax = fig.add_subplot(2, 2, 1, projection="3d")
longitude = np.linspace(0, 2 * np.pi, 60)
latitude = np.linspace(-np.pi / 2, np.pi / 2, 30)
lon, lat = np.meshgrid(longitude, latitude)
radius = 6378.135
ax.plot_surface(radius * np.cos(lat) * np.cos(lon),
                radius * np.cos(lat) * np.sin(lon), radius * np.sin(lat),
                color="steelblue", alpha=0.25, linewidth=0)
ax.plot(*positions.T, color="tab:orange", linewidth=1.6, label="SGP4: два витка")
ax.scatter(*point, color="red", s=55, label="Эпоха заданного TLE", depthshade=False)
ax.set(xlabel="X TEME, км", ylabel="Y TEME, км", zlabel="Z TEME, км",
       title="Орбита вокруг Земли")
ax.set_box_aspect((1, 1, 1))
ax.legend(loc="upper left")

for index, (i, j, name) in enumerate([(0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ")], start=2):
    ax = fig.add_subplot(2, 2, index)
    ax.add_patch(plt.Circle((0, 0), radius, color="steelblue", alpha=0.18))
    ax.plot(positions[:, i], positions[:, j], color="tab:orange", linewidth=1.4)
    ax.scatter(point[i], point[j], color="red", s=40, zorder=5)
    ax.annotate("Эпоха TLE", (point[i], point[j]), xytext=(5, 6),
                textcoords="offset points", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{name[0]} TEME, км")
    ax.set_ylabel(f"{name[1]} TEME, км")
    ax.set_title(f"Проекция {name}")
fig.suptitle("RASSVET-1.3: орбита по TLE на 08.12.2026 22:35:51 UTC", fontsize=14)

fig2, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
ax.plot(history_time, height, ".-", color="tab:blue", markersize=4, linewidth=1)
ax.scatter([epoch], [height[-1]], color="red", s=65, zorder=5,
           label="Эпоха полного TLE из условия")
ax.set_title("Эпохи доступных наборов средних элементов TLE")
ax.set_xlabel("Дата в 2026 году, UTC")
ax.set_ylabel("Высота по СОНИКС, км")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
ax.legend()
ax.grid(True, alpha=0.3)

output = folder / "thrust_plots"
output.mkdir(exist_ok=True)
with PdfPages(output / "orbits.pdf") as pdf:
    pdf.savefig(fig)
    pdf.savefig(fig2)
fig.savefig(output / "orbits.png", dpi=180)
fig2.savefig(output / "tle_epochs.png", dpi=180)
plt.close("all")
print("Эпоха TLE:", epoch)
print("Положение на эпоху TLE (TEME, км):", np.round(point, 3))
print("Период (мин):", round(period / 60, 2))
print("Графики:", output / "orbits.pdf")
