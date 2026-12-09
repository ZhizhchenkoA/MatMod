"""Оценка возможной тяги RASSVET-1.3 по изменениям средних элементов TLE.

Пример: python 5/thrust.py --mass 10
Масса 10 кг здесь лишь пример: подставьте известную массу спутника.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


# Параметры на эпоху TLE из условия. В формулах ниже все величины в СИ.
MU = 398600.8e9
MEAN_MOTION = 15.26633493 * 2 * np.pi / 86400
A_REFERENCE = (MU / MEAN_MOTION**2)**(1 / 3)
MAX_GAP_DAYS = 2
HEIGHT_ROUNDING_M = 1  # Максимальный вклад округления двух значений до 1 м.


def load_history(filename):
    with filename.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: row["epoch_utc"])
    time = np.array([datetime.fromisoformat(row["epoch_utc"]) for row in rows])
    height = np.array([float(row["height_km"]) * 1000 for row in rows])
    error_t = np.array([float(row["error_t_km"]) if row["error_t_km"] else np.nan
                        for row in rows])
    return time, height, error_t


def segment_plot(ax, time, values, valid, **kwargs):
    """Показать средние значения только на интервалах с данными."""
    first = True
    for k in range(len(values)):
        if valid[k] and np.isfinite(values[k]):
            options = kwargs.copy()
            if not first:
                options.pop("label", None)
            ax.plot(time[k:k + 2], [values[k], values[k]], **options)
            first = False


def format_time(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.set_xlabel("Дата в 2026 году, UTC")
    ax.grid(True, alpha=0.3)


def main():
    parser = argparse.ArgumentParser(description="Оценка возможной тяги по средним элементам TLE")
    parser.add_argument("--mass", type=float, default=1.0,
                        help="Предполагаемая масса спутника, кг (по умолчанию 1 кг для масштабирования)")
    args = parser.parse_args()
    if args.mass <= 0:
        parser.error("Масса должна быть положительной")

    folder = Path(__file__).resolve().parent
    time, height, error_t = load_history(folder / "orbit_57171.csv")
    seconds = np.array([t.timestamp() for t in time])
    dt = np.diff(seconds)
    if len(time) < 3 or np.any(dt <= 0):
        raise ValueError("Нужно как минимум три записи с разными эпохами")

    # Из dE/dt = v*a_t для почти круговой орбиты: a_t = v/(2a) * da/dt.
    speed = np.sqrt(MU / A_REFERENCE)
    factor = speed / (2 * A_REFERENCE)
    total_acc = factor * np.diff(height) / dt
    valid = dt <= MAX_GAP_DAYS * 86400
    if not np.any(valid):
        raise ValueError("Нет интервалов между соседними TLE короче двух суток")

    # Это три условные постоянные модели сопротивления, а не измеренный drag.
    # Они специально показывают неоднозначность отделения тяги от остальных сил.
    drag_models = np.percentile(total_acc[valid], [25, 50, 75])
    drag = drag_models[1]
    residual_acc = total_acc - drag
    rounding_acc = factor * HEIGHT_ROUNDING_M / dt
    force_mn = args.mass * residual_acc * 1000
    rounding_mn = args.mass * rounding_acc * 1000
    gaps = ~valid

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                         "figure.figsize": (12, 4.5)})
    figures = []

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    axes[0].plot(time, height / 1000, ".-", color="tab:blue", markersize=3)
    axes[0].set_ylabel("Высота по СОНИКС, км")
    axes[0].set_title("История большой полуоси, рассчитанная из TLE")
    axes[1].plot(time, error_t, ".-", color="tab:purple", markersize=3)
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_ylabel("Расхождение вдоль орбиты, км")
    axes[1].set_title("Сравнение соседних прогнозов SGP4 (не измерение тяги)")
    for ax in axes:
        for k in np.flatnonzero(gaps):
            ax.axvspan(time[k], time[k + 1], color="lightgray", alpha=0.55)
        format_time(ax)
    figures.append(("01_orbit", fig))

    fig, ax = plt.subplots(constrained_layout=True)
    segment_plot(ax, time, total_acc * 1e6, valid, color="tab:blue", linewidth=2,
                 label="Суммарное эффективное ускорение")
    for value, label, style in zip(drag_models, ["25-й процентиль", "медиана", "75-й процентиль"],
                                   [":", "--", ":"]):
        ax.axhline(value * 1e6, linestyle=style, linewidth=1.2, label=f"Фон: {label}")
    ax.axhline(0, color="black", linewidth=0.7)
    for k in np.flatnonzero(gaps):
        ax.axvspan(time[k], time[k + 1], color="lightgray", alpha=0.55)
    ax.set_title("Эффективное ускорение и условные модели сопротивления")
    ax.set_ylabel("Ускорение, мкм/с²")
    format_time(ax)
    ax.legend(ncol=2)
    figures.append(("02_acceleration", fig))

    fig, ax = plt.subplots(constrained_layout=True)
    for background, label, color in zip(drag_models,
                                         ["Фон: 25-й процентиль", "Фон: медиана", "Фон: 75-й процентиль"],
                                         ["tab:green", "tab:blue", "tab:orange"]):
        segment_plot(ax, time, args.mass * (total_acc - background) * 1000, valid,
                     color=color, linewidth=1.5, label=label)
    ax.axhline(0, color="black", linewidth=0.8)
    for k in np.flatnonzero(gaps):
        ax.axvspan(time[k], time[k + 1], color="lightgray", alpha=0.55)
    ax.set_title(f"Гипотетическая проекция силы при массе {args.mass:g} кг")
    ax.set_ylabel("Остаточная сила вдоль орбиты, мН")
    format_time(ax)
    ax.legend()
    figures.append(("03_force_models", fig))

    fig, ax = plt.subplots(constrained_layout=True)
    segment_plot(ax, time, force_mn, valid, color="tab:blue", linewidth=2,
                 label="Остаток после вычитания медианного фона")
    segment_plot(ax, time, rounding_mn, valid, color="tab:red", linestyle="--",
                 label="± вклад округления высоты до 1 м")
    segment_plot(ax, time, -rounding_mn, valid, color="tab:red", linestyle="--")
    ax.axhline(0, color="black", linewidth=0.8)
    for k in np.flatnonzero(gaps):
        ax.axvspan(time[k], time[k + 1], color="lightgray", alpha=0.55)
    ax.set_title("Сравнение остатка с ограничением разрешения исходных данных")
    ax.set_ylabel(f"Сила при массе {args.mass:g} кг, мН")
    format_time(ax)
    ax.legend()
    figures.append(("04_resolution", fig))

    output = folder / "thrust_plots"
    output.mkdir(exist_ok=True)
    with PdfPages(output / "graphs.pdf") as pdf:
        for name, figure in figures:
            pdf.savefig(figure, bbox_inches="tight")
            figure.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
            plt.close(figure)

    print(f"Записей: {len(time)}, интервал: {time[0]} — {time[-1]}")
    print(f"Расчётная масса: {args.mass:g} кг; измените её параметром --mass")
    print(f"Фон по медиане: {drag * 1e6:+.3f} мкм/с²")
    print(f"Остаток: от {np.min(force_mn[valid]):+.6f} до {np.max(force_mn[valid]):+.6f} мН")
    print(f"Исключено интервалов более {MAX_GAP_DAYS} суток: {gaps.sum()}")
    print(f"Графики: {output / 'graphs.pdf'} и PNG-файлы в той же папке")
    print("Это остаточная проекция силы при выбранной модели, а не доказанная тяга двигателя.")
    print("Округление — только часть неопределённости; ошибки орбиты и фона не известны.")


if __name__ == "__main__":
    main()
