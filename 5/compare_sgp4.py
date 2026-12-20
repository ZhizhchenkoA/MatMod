"""Сравнение соседних полных TLE: прогноз SGP4 и уточнённое состояние.

Пример: python 5/compare_sgp4.py --mass 10
Результат — оценка остатка относительно SGP4, не измеренная тяга двигателя.
"""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime

MU = 398600.8  # км³/с²; WGS-72, стандарт SGP4
MAX_DAYS = 2
folder = Path(__file__).resolve().parent


def state(sat, jd, fraction):
    error, r, v = sat.sgp4(jd, fraction)
    if error:
        raise ValueError(f'Ошибка SGP4 {error}')
    return np.array(r), np.array(v)


def load_tle(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    result = []
    for i, line in enumerate(lines):
        if line.startswith('1 ') and i + 1 < len(lines) and lines[i + 1].startswith('2 '):
            satellite = Satrec.twoline2rv(line, lines[i + 1])
            if satellite.satnum != 57171:
                raise ValueError('В файле присутствует другой объект NORAD')
            result.append(satellite)
    result.sort(key=sat_epoch_datetime)
    if len(result) < 2:
        raise ValueError('Нужны хотя бы два полных TLE')
    return result


def fmt(ax):
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m'))
    ax.set_xlabel('Дата, UTC')


def steps(ax, times, values, valid, **options):
    first = True
    for k in range(len(values)):
        if valid[k]:
            opts = options.copy()
            if not first:
                opts.pop('label', None)
            ax.plot(times[k:k + 2], [values[k], values[k]], **opts)
            first = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mass', type=float, default=1.0, help='Предполагаемая масса спутника, кг')
    args = parser.parse_args()
    if args.mass <= 0:
        parser.error('Масса должна быть положительной')
    satellites = load_tle(folder / 'tle_history_57171.txt')
    times = [sat_epoch_datetime(sat) for sat in satellites]
    dt = np.diff([t.timestamp() for t in times])
    if np.any(dt <= 0):
        raise ValueError('Эпохи TLE должны различаться')

    position_residual = []
    velocity_residual = []
    equivalent_dv = []
    for before, after in zip(satellites[:-1], satellites[1:]):
        jd, fr = after.jdsatepoch, after.jdsatepochF
        r_pred, v_pred = state(before, jd, fr)
        r_new, v_new = state(after, jd, fr)

        # Базис RTN строим по новому прогнозу в тот же момент времени.
        radial = r_new / np.linalg.norm(r_new)
        normal = np.cross(r_new, v_new)
        normal /= np.linalg.norm(normal)
        transverse = np.cross(normal, radial)
        basis = np.array([radial, transverse, normal])
        position_residual.append(basis @ (r_new - r_pred))
        velocity_residual.append(basis @ (v_new - v_pred) * 1000)  # м/с

        # Энергетически эквивалентный тангенциальный Δv при малом отклонении.
        # Разность энергий рассчитана для двух разных r и v: это не измеренный импульс.
        e_pred = np.dot(v_pred, v_pred) / 2 - MU / np.linalg.norm(r_pred)
        e_new = np.dot(v_new, v_new) / 2 - MU / np.linalg.norm(r_new)
        equivalent_dv.append((e_new - e_pred) / np.linalg.norm(v_pred) * 1000)

    dr = np.array(position_residual)
    dv = np.array(velocity_residual)
    dv_energy = np.array(equivalent_dv)
    acceleration = dv_energy / dt
    force_mn = args.mass * acceleration * 1000
    valid = dt <= MAX_DAYS * 86400
    end_times = times[1:]
    output = folder / 'sgp4_comparison'
    output.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})
    figures = []

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for k, (ax, label) in enumerate(zip(axes, ['R — радиальное', 'T — вдоль орбиты', 'N — нормальное'])):
        ax.plot(end_times, dr[:, k], '.-', markersize=4)
        ax.axhline(0, color='black', linewidth=0.7)
        ax.set_ylabel(label + ', км')
        fmt(ax)
    axes[0].set_title('Новое состояние минус прогноз предыдущего TLE: положение')
    figures.append(('01_position', fig))

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for k, (ax, label) in enumerate(zip(axes, ['R — радиальное', 'T — вдоль орбиты', 'N — нормальное'])):
        ax.plot(end_times, dv[:, k], '.-', color='tab:orange', markersize=4)
        ax.axhline(0, color='black', linewidth=0.7)
        ax.set_ylabel(label + ', м/с')
        fmt(ax)
    axes[0].set_title('Новое состояние минус прогноз предыдущего TLE: скорость')
    figures.append(('02_velocity', fig))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    axes[0].plot(end_times, dv_energy, '.', color='tab:purple', label='Энергетически эквивалентное Δv')
    axes[0].axhline(0, color='black', linewidth=0.7)
    axes[0].set_ylabel('Δv, м/с')
    axes[0].set_title('Остаток орбитальной энергии и условная сила')
    axes[0].legend()
    steps(axes[1], times, force_mn, valid, color='tab:blue', linewidth=1.8,
          label=f'Энергетическая оценка при массе {args.mass:g} кг')
    axes[1].axhline(0, color='black', linewidth=0.7)
    for k in np.flatnonzero(~valid):
        axes[1].axvspan(times[k], times[k + 1], color='lightgray', alpha=0.6)
    axes[1].set_ylabel('Условная сила, мН')
    axes[1].legend()
    for ax in axes:
        fmt(ax)
    figures.append(('03_energy_force', fig))

    # Сопоставление прогнозируемой и уточнённой траектории для интервала с
    # наибольшим расхождением положения среди интервалов не более двух суток.
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        raise ValueError('Нет интервалов не длиннее двух суток')
    selected = candidates[np.argmax(np.linalg.norm(dr[valid], axis=1))]
    old, new = satellites[selected], satellites[selected + 1]
    fraction = np.linspace(-0.15, 0.15, 400)
    track_old = np.array([state(old, new.jdsatepoch, new.jdsatepochF + f)[0] for f in fraction])
    track_new = np.array([state(new, new.jdsatepoch, new.jdsatepochF + f)[0] for f in fraction])
    r_old, _ = state(old, new.jdsatepoch, new.jdsatepochF)
    r_new, _ = state(new, new.jdsatepoch, new.jdsatepochF)
    fig = plt.figure(figsize=(11, 6), constrained_layout=True)
    ax = fig.add_subplot(111, projection='3d')
    a, b = np.meshgrid(np.linspace(0, 2*np.pi, 40), np.linspace(-np.pi/2, np.pi/2, 20))
    ax.plot_surface(6378.135*np.cos(b)*np.cos(a), 6378.135*np.cos(b)*np.sin(a),
                    6378.135*np.sin(b), color='steelblue', alpha=.18, linewidth=0)
    ax.plot(*track_old.T, label='Прогноз по предыдущему TLE', linewidth=1.4)
    ax.plot(*track_new.T, label='Орбита по следующему TLE', linewidth=1.4, linestyle='--')
    ax.scatter(*r_old, color='tab:blue', s=45, label='Прогноз на эпоху следующего TLE')
    ax.scatter(*r_new, color='red', s=35, label='Положение по следующему TLE')
    ax.set(xlabel='X TEME, км', ylabel='Y TEME, км', zlabel='Z TEME, км',
           title=f'Пример сравнения: {times[selected+1]:%d.%m.%Y %H:%M} UTC')
    ax.set_box_aspect((1, 1, 1))
    ax.legend(loc='upper left', fontsize=9)
    figures.append(('04_orbits', fig))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    axes[0].plot(end_times, np.linalg.norm(dr, axis=1), ".-", label="|Δr|, все пары")
    axes[0].scatter(np.array(end_times)[~valid], np.linalg.norm(dr[~valid], axis=1),
                    color="red", label="Интервал больше двух суток", zorder=5)
    axes[0].set_ylabel("Расхождение положения, км")
    axes[0].set_title("Полное расхождение положения и скорости")
    axes[0].legend()
    axes[1].plot(end_times, np.linalg.norm(dv, axis=1), ".-", color="tab:orange")
    axes[1].set_ylabel("Расхождение скорости, м/с")
    for ax in axes:
        fmt(ax)
    figures.append(("05_difference_norms", fig))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, values, label in [(axes[0], np.linalg.norm(dr, axis=1), "|Δr|, км"),
                              (axes[1], np.linalg.norm(dv, axis=1), "|Δv|, м/с")]:
        ax.scatter(dt[valid] / 3600, values[valid], label="До двух суток", alpha=.8)
        ax.scatter(dt[~valid] / 3600, values[~valid], color="red", label="Более двух суток")
        ax.set_xlabel("Интервал между TLE, часы")
        ax.set_ylabel(label)
        ax.grid(True, alpha=.3)
        ax.legend()
    fig.suptitle("Как расхождение связано с интервалом прогноза")
    figures.append(("06_gap_scatter", fig))

    # Локальная увеличенная картина: начало координат движется с новым прогнозом,
    # а базис RTN фиксируется на его конечной эпохе.
    old, new = satellites[selected], satellites[selected + 1]
    r_ref, v_ref = state(new, new.jdsatepoch, new.jdsatepochF)
    radial = r_ref / np.linalg.norm(r_ref)
    normal = np.cross(r_ref, v_ref)
    normal /= np.linalg.norm(normal)
    basis = np.array([radial, np.cross(normal, radial), normal])
    hours = np.linspace(-min(dt[selected] / 3600, 6), 0, 300)
    local = []
    for hour in hours:
        r_old, _ = state(old, new.jdsatepoch, new.jdsatepochF + hour / 24)
        r_new, _ = state(new, new.jdsatepoch, new.jdsatepochF + hour / 24)
        local.append(basis @ (r_new - r_old))
    local = np.array(local)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for k, (ax, label) in enumerate(zip(axes, ["R", "T", "N"])):
        ax.plot(hours, local[:, k], color="tab:blue")
        ax.scatter([0], [local[-1, k]], color="red", zorder=5, label="Эпоха второго TLE")
        ax.axhline(0, color="black", linewidth=.7)
        ax.set_ylabel(f"Δ{label}, км")
        ax.grid(True, alpha=.3)
    axes[0].set_title(f"Увеличенное расхождение траекторий: эпоха {times[selected+1]:%d.%m %H:%M} UTC")
    axes[0].legend()
    axes[-1].set_xlabel("Часы до эпохи второго TLE")
    figures.append(("07_zoomed_residual", fig))

    fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    largest = candidates[np.argsort(np.linalg.norm(dr[valid], axis=1))[-10:]][::-1]
    labels = [times[k+1].strftime("%d.%m %H:%M") for k in largest]
    ax.barh(labels[::-1], np.linalg.norm(dr[largest], axis=1)[::-1], color="tab:blue")
    ax.set_xlabel("Модуль расхождения положения, км")
    ax.set_ylabel("Эпоха следующего TLE, UTC")
    ax.set_title("Десять наибольших расхождений среди интервалов до двух суток")
    ax.grid(True, axis="x", alpha=.3)
    figures.append(("08_top_residuals", fig))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    distance = np.linalg.norm(dr, axis=1)
    for ax, mask, title in [(axes[0], np.ones(len(dt), dtype=bool), "Все пары TLE"),
                            (axes[1], valid, "Интервалы до двух суток")]:
        x = dt[mask] / 3600
        y = distance[mask]
        correlation = np.corrcoef(x, y)[0, 1]
        ax.scatter(x, y, alpha=.8, color="tab:blue")
        if len(x) > 1 and np.ptp(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            line_x = np.linspace(x.min(), x.max(), 100)
            ax.plot(line_x, slope * line_x + intercept, color="tab:orange",
                    label="Линейная аппроксимация")
        ax.set_title(f"{title}\nПирсон r = {correlation:.3f}; N = {len(x)}")
        ax.set_xlabel("Время между соседними TLE, ч")
        ax.set_ylabel("Модуль расхождения положения, км")
        ax.grid(True, alpha=.3)
        ax.legend()
    fig.suptitle("Корреляция расхождения с интервалом прогноза")
    figures.append(("09_correlation", fig))
    print("Корреляция Пирсона |Δr| и интервала, все пары: %.3f" %
          np.corrcoef(dt, distance)[0, 1])
    print("Корреляция Пирсона |Δr| и интервала до двух суток: %.3f" %
          np.corrcoef(dt[valid], distance[valid])[0, 1])

    with PdfPages(output / 'graphs.pdf') as pdf:
        for name, figure in figures:
            pdf.savefig(figure, bbox_inches='tight')
            figure.savefig(output / f'{name}.png', dpi=180, bbox_inches='tight')
            plt.close(figure)

    print(f'TLE: {len(satellites)}; пар: {len(dt)}; интервал: {times[0]} — {times[-1]}')
    print(f'Пар на интервале до {MAX_DAYS} суток: {sum(valid)}; длиннее: {sum(~valid)}')
    print('Максимальный интервал: %.2f суток' % (max(dt) / 86400))
    print('Максимум |Δr| для коротких интервалов: %.3f км' % max(np.linalg.norm(dr[valid], axis=1)))
    print('Медиана |Δr| для коротких интервалов: %.3f км' % np.median(np.linalg.norm(dr[valid], axis=1)))
    print('Медиана |Δv энергии| для коротких интервалов: %.5f м/с' % np.median(abs(dv_energy[valid])))
    print('Диапазон силы при массе %.2f кг: %+.6f … %+.6f мН' %
          (args.mass, np.min(force_mn[valid]), np.max(force_mn[valid])))
    print('Выбранный пример:', times[selected], '—', times[selected+1])
    print('Графики:', output / 'graphs.pdf')


if __name__ == '__main__':
    main()
