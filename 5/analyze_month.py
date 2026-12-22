"""Месячный анализ TLE, поиск кандидатов в манёвры и подготовка отчёта."""
from pathlib import Path
import subprocess

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from sgp4.conveniences import sat_epoch_datetime

from compare_sgp4 import load_tle, state

FOLDER = Path(__file__).resolve().parent
MU = 398600.8
SIGMA_LIMIT = 3.0


def statistical_fit(hours, values):
    """Линейный тренд, среднее и выборочное стандартное отклонение остатков."""
    if len(values) < 3 or np.ptp(hours) == 0:
        raise ValueError('Недостаточно данных с разными интервалами')
    slope, intercept = np.polyfit(hours, values, 1)
    fitted = slope * hours + intercept
    residual = values - fitted
    center = np.mean(residual)
    spread = np.std(residual, ddof=1)
    if spread <= np.finfo(float).eps:
        raise ValueError('Нулевой разброс остатков')
    score = abs(residual-center) / spread
    return fitted, residual, center, spread, score


def main():
    source_file = FOLDER / 'tle_57171_2026-11.txt'
    sats = load_tle(source_file)
    times = [sat_epoch_datetime(s) for s in sats]
    if any(t.year != 2026 or t.month != 11 for t in times):
        raise ValueError('В анализе должны быть только эпохи ноября 2026 года')
    dt = np.diff([t.timestamp() for t in times])
    valid = (dt >= 1800) & (dt <= 2 * 86400)
    mean_a = np.array([(MU / (s.no_kozai / 60)**2)**(1/3) for s in sats])
    ecc = np.array([s.ecco for s in sats])
    inc = np.degrees([s.inclo for s in sats])
    node = np.degrees(np.unwrap([s.nodeo for s in sats]))
    perigee = np.degrees(np.unwrap([s.argpo for s in sats]))
    motion = np.array([s.no_kozai * 1440 / (2*np.pi) for s in sats])
    bstar = np.array([s.bstar for s in sats])
    dr, dv, energy_dv = [], [], []
    for old, new in zip(sats[:-1], sats[1:]):
        r0, v0 = state(old, new.jdsatepoch, new.jdsatepochF)
        r1, v1 = state(new, new.jdsatepoch, new.jdsatepochF)
        er = r1 / np.linalg.norm(r1)
        en = np.cross(r1, v1)
        en /= np.linalg.norm(en)
        basis = np.array([er, np.cross(en, er), en])
        dr.append(basis @ (r1-r0))
        dv.append(basis @ (v1-v0) * 1000)
        e0 = np.dot(v0, v0)/2 - MU/np.linalg.norm(r0)
        e1 = np.dot(v1, v1)/2 - MU/np.linalg.norm(r1)
        energy_dv.append((e1-e0)/np.linalg.norm(v0)*1000)
    dr, dv, energy_dv = np.array(dr), np.array(dv), np.array(energy_dv)
    distance = np.linalg.norm(dr, axis=1)
    # Сначала учитываем обычную зависимость расхождения от времени прогноза.
    hours = dt[valid] / 3600
    channels = [dr[valid, 1], energy_dv[valid]]
    fits = [statistical_fit(hours, values) for values in channels]
    n = sum(valid)
    scores = np.column_stack([fit[4] for fit in fits])
    score_pair = np.full(len(dt), np.nan)
    score_pair[valid] = np.max(scores, axis=1)
    detected = valid & (score_pair > SIGMA_LIMIT)
    selected = np.flatnonzero(detected)
    output = FOLDER / 'monthly_plots'
    output.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': .3})
    figures = []

    def format_time(ax):
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m'))
        ax.grid(True, alpha=.3)
        for k in selected:
            ax.axvspan(times[k], times[k+1], color='tab:red', alpha=.18)

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    for ax, values, label in zip(axes.flat, [mean_a, ecc, inc, node, perigee, motion],
                                 ['Кеплерова a по среднему движению, км', 'Эксцентриситет e',
                                  'Наклонение i, градусы', 'Долгота узла Ω, градусы',
                                  'Аргумент перигея ω, градусы', 'Среднее движение, об/сутки']):
        ax.plot(times, values, '.-', markersize=4)
        ax.set_title(label)
        ax.set_xlabel('Дата, UTC')
        format_time(ax)
    figures.append(('01_elements', fig))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    axes[0].plot(times, bstar, '.-')
    axes[0].set_ylabel('BSTAR, 1/радиус Земли')
    axes[0].set_title('Параметр сопротивления SGP4 и шаг архива')
    axes[1].plot(times[1:], dt/3600, '.-')
    axes[1].axhline(48, linestyle='--', color='red', label='Граница применяемого критерия')
    axes[1].set_ylabel('Интервал между TLE, ч')
    axes[1].legend()
    for ax in axes:
        format_time(ax)
        ax.set_xlabel('Дата, UTC')
    figures.append(('02_sampling_drag', fig))

    # На каждом участке прогноз идёт по последнему доступному TLE.
    # В длинных пробелах непрерывная траектория не восстанавливается.
    track_time, track_r, track_v = [], [], []
    for k, s in enumerate(sats[:-1]):
        if dt[k] > 2*86400:
            track_time.append(times[k]); track_r.append([np.nan]*3); track_v.append([np.nan]*3)
            continue
        for offset in np.arange(0, dt[k], 60):
            from datetime import timedelta
            r, v = state(s, s.jdsatepoch, s.jdsatepochF+offset/86400)
            track_time.append(times[k]+timedelta(seconds=float(offset)))
            track_r.append(r); track_v.append(v)
    track_r, track_v = np.array(track_r), np.array(track_v)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for ax, values, label in [(axes[0], np.linalg.norm(track_r, axis=1), 'Расстояние от центра Земли, км'),
                              (axes[1], np.linalg.norm(track_v, axis=1), 'Скорость, км/с')]:
        ax.plot(track_time, values, linewidth=.5)
        ax.set_ylabel(label)
        format_time(ax)
        ax.set_xlabel('Дата, UTC')
    axes[0].set_title('Восстановление по последнему доступному TLE; шаг 60 с')
    figures.append(('03_states', fig))

    fig = plt.figure(figsize=(10, 7), constrained_layout=True)
    ax = fig.add_subplot(111, projection='3d')
    lon, lat = np.meshgrid(np.linspace(0, 2*np.pi, 40), np.linspace(-np.pi/2, np.pi/2, 20))
    ax.plot_surface(6378.135*np.cos(lat)*np.cos(lon), 6378.135*np.cos(lat)*np.sin(lon),
                    6378.135*np.sin(lat), color='steelblue', alpha=.2, linewidth=0)
    period = 2*np.pi/sats[0].no_kozai*60
    orbit = np.array([state(sats[0], sats[0].jdsatepoch, sats[0].jdsatepochF+t/86400)[0]
                      for t in np.linspace(0, 10*period, 3000)])
    ax.plot(*orbit.T, linewidth=.8, label='Первые 10 витков по начальному TLE')
    points = np.array([state(s, s.jdsatepoch, s.jdsatepochF)[0] for s in sats])
    ax.scatter(*points.T, color='red', s=12, label='Состояния на эпохи TLE')
    ax.set(xlabel='X TEME, км', ylabel='Y TEME, км', zlabel='Z TEME, км', title='Орбита и эпохи TLE')
    ax.set_box_aspect((1,1,1)); ax.legend(fontsize=9)
    figures.append(('04_orbits', fig))

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for k, ax in enumerate(axes):
        ax.plot(times[1:], dr[:, k], '.-')
        ax.set_ylabel(['ΔR, км', 'ΔT, км', 'ΔN, км'][k])
        format_time(ax)
    axes[0].set_title('Новое состояние минус прогноз по предыдущему TLE')
    axes[-1].set_xlabel('Дата, UTC')
    figures.append(('05_residuals', fig))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for ax, score, title in zip(axes, scores.T,
                    ['Поперечное расхождение ΔT', 'Энергетический эквивалент ΔvE']):
        values = np.full(len(dt), np.nan)
        values[valid] = score
        ax.plot(times[1:], values, '.-')
        ax.axhline(SIGMA_LIMIT, color='red', linestyle='--', label='Граница 3s')
        ax.set_ylabel('|Остаток − среднее| / s')
        ax.set_title(title)
        format_time(ax); ax.legend(fontsize=9)
        ax.set_xlabel('Дата, UTC')
    figures.append(('06_detection', fig))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].scatter(dt[valid]/3600, distance[valid], label='До двух суток')
    axes[0].scatter(dt[~valid]/3600, distance[~valid], color='gray', label='Длинный пробел')
    axes[0].set(xlabel='Интервал, ч', ylabel='Модуль расхождения, км', title='Горизонт прогноза и расхождение')
    axes[0].legend()
    limits = [2, 3, 4]
    counts = [sum(valid & (score_pair > limit)) for limit in limits]
    axes[1].bar([str(limit) for limit in limits], counts)
    axes[1].set(xlabel='Граница в стандартных отклонениях', ylabel='Число кандидатов', title='Чувствительность к границе')
    figures.append(('07_sensitivity', fig))

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row, (values, fit, title) in enumerate(zip(channels, fits, ['ΔT, км', 'ΔvE, м/с'])):
        order = np.argsort(hours)
        axes[row, 0].scatter(hours, values)
        axes[row, 0].plot(hours[order], fit[0][order], color='tab:orange')
        axes[row, 0].set(xlabel='Интервал, ч', ylabel=title, title='Линейная зависимость от времени')
        axes[row, 1].hist(fit[1], bins=10, color='tab:blue', alpha=.7)
        axes[row, 1].axvline(fit[2], color='black', label='Среднее')
        for bound in [fit[2]-SIGMA_LIMIT*fit[3], fit[2]+SIGMA_LIMIT*fit[3]]:
            axes[row, 1].axvline(bound, color='red', linestyle='--')
        axes[row, 1].set(title='Гистограмма остатков, границы ±3s', xlabel='Остаток', ylabel='Число интервалов')
        axes[row, 2].scatter(fit[0], fit[1])
        axes[row, 2].axhline(fit[2], color='black', linewidth=.7)
        axes[row, 2].set(xlabel='Прогноз линейного тренда', ylabel='Остаток', title='Зависимость разброса от прогноза')
    figures.append(('08_diagnostics', fig))
    with PdfPages(output / 'graphs.pdf') as pdf:
        for name, fig in figures:
            pdf.savefig(fig)
            fig.savefig(output / (name+'.png'), dpi=160)
            plt.close(fig)

    lines = []
    for k in selected:
        lines.append(f'{times[k]:%d.%m %H:%M} -- {times[k+1]:%d.%m %H:%M} & '
                     f'{dt[k]/3600:.2f} & {distance[k]:.3f} & {energy_dv[k]:+.4f} & '
                     f'{(mean_a[k+1]-mean_a[k])*1000:+.1f} & {score_pair[k]:.2f} ' + r'\\')
    if not lines:
        lines = [r'\multicolumn{6}{c}{При выбранной границе кандидаты не выявлены.} \\']
    (FOLDER/'maneuver_table.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    summaries = [f'{times[0]} — {times[-1]}', f'TLE {len(sats)}, пар {len(dt)}, пригодно {n}, кандидатов {sum(detected)}',
                 f'Граница: {SIGMA_LIMIT:g} стандартных отклонения',
                 f'Границы {limits}: {counts}']
    for fit, label in zip(fits, ['ΔT', 'ΔvE']):
        summaries.append(f'{label}: среднее остатков={fit[2]:.8f}; s={fit[3]:.8f}')
    (FOLDER/'monthly_results.txt').write_text('\n'.join(summaries)+'\n'+'\n'.join(lines), encoding='utf-8')
    print('\n'.join(summaries))
    make_report(times, valid, detected, counts, mean_a, ecc, inc, fits)
    for _ in range(2):
        result = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'report.tex'],
                                cwd=FOLDER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout.decode(errors='replace')[-3000:])
    print('Отчёт:', FOLDER/'report.pdf')


def make_report(times, valid, detected, counts, mean_a, ecc, inc, fits):
    source = (FOLDER/'tle_57171_2026-11.source.txt').read_text(encoding='utf-8').splitlines()[0]
    source = source.replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')
    text = r'''\documentclass[12pt,a4paper]{article}
\usepackage[T2A]{fontenc}\usepackage[utf8]{inputenc}\usepackage[russian]{babel}
\usepackage{amsmath,graphicx,geometry,hyperref,longtable}
\geometry{margin=20mm}\setlength{\emergencystretch}{3em}
\graphicspath{{monthly_plots/}}
\title{Задание 5. Поиск предполагаемых манёвров RASSVET-1.3}
\author{}\date{Ноябрь 2026 года}
\begin{document}\maketitle
\section{Исходные данные}
Спутник: 2023-091F, NORAD 57171. Календарное окно: с 1 ноября 2026 г., 00:00 UTC до 1 декабря 2026 г., 00:00 UTC, правая граница исключена.
'''
    text += f'Источник: {source}\n\n'
    text += (f'Доступно {len(times)} TLE от {times[0]:%d.%m %H:%M} до {times[-1]:%d.%m %H:%M} UTC, '
             f'{len(valid)} соседних пар. Для критерия пригодно {sum(valid)} интервалов.\n\n')
    if not source.startswith('Space-Track, прямой'):
        text += r'''Прямой вход в Space-Track при подготовке этой версии не выполнен. В текущем архиве отсутствует начало ноября. Для прямой загрузки с собственной учётной записью предусмотрена команда \texttt{python 5/download\_month.py --source spacetrack}; затем нужно повторно запустить анализ. Выводы относятся к фактически доступному покрытию.
'''
    text += r'''
\section{Восстановление движения}
SGP4 распространяет последний доступный TLE с шагом 60 с до следующей эпохи. При переходе на новый набор прогноз уточняется. Через пробелы более двух суток непрерывная траектория не проводится. Все векторы заданы в TEME; на границах наборов возможны скачки оценок.

На графиках показаны средние элементы TLE. Приближённая большая полуось определяется по среднему движению: $a_K=(\mu/n^2)^{1/3}$, $\mu=398600{,}8$ км$^3$/с$^2$, $n$ в рад/с. Узел и аргумент перигея развёрнуты без скачков на $360^\circ$. Красные области обозначают интервалы-кандидаты. BSTAR является параметром эффективного сопротивления SGP4.

\section{Критерий на основе среднего и стандартного отклонения}
\subsection{Какие отклонения анализируются}
Предыдущий TLE распространяется до эпохи следующего и сравнивается с состоянием SGP4 по новому набору. Разности равны новому состоянию минус предсказанное. Сопоставляются две оценки орбиты, а не прогноз и независимо известная истинная траектория.

Используются поперечная компонента $\Delta T$ разности положений в базисе RTN и энергетический эквивалент $\Delta v_E$:
\[
 \varepsilon=v^2/2-\mu/r,\qquad
 \Delta v_E=\frac{\varepsilon_{\rm new}-\varepsilon_{\rm pred}}{v_{\rm pred}}.
\]
Поперечная разность чувствительна к расхождению орбитальной фазы, энергетический показатель --- к изменению энергии. $\Delta v_E$ выражен в м/с и не является измеренным импульсом двигателя. Все компоненты RTN и модуль расхождения дополнительно показаны на графиках; выбранные два канала могут пропускать чисто нормальные воздействия.

\subsection{Как учитывается разное время прогноза}
Длительный прогноз обычно допускает большее расхождение. Поэтому для каждого показателя отдельно строится простая прямая методом наименьших квадратов:
\[
 \hat y_i=a+b\Delta t_i,\qquad r_i=y_i-\hat y_i.
\]
В программе $\Delta t$ выражено в часах. Прямая описывает обычную зависимость расхождения от горизонта; остаток $r_i$ показывает отличие от этой зависимости. Это приближённая модель, а не физический закон. Модель не гарантирует постоянного разброса: его зависимость от прогноза проверяется визуально.

Рассматриваются интервалы от 30 минут до 48 часов. Длинные пробелы дают менее определённый прогноз и плохо локализуют воздействие; очень короткие интервалы не включены, чтобы не смешивать существенно разные режимы обновления TLE. Эти границы являются рабочим ограничением анализа, а не характеристикой двигателя.

\subsection{Среднее, разброс и правило трёх стандартных отклонений}
Для остатков каждого канала вычисляются обычное среднее и выборочное стандартное отклонение:
\[
 \bar r=\frac{1}{N}\sum_{i=1}^{N}r_i,\qquad
 s=\sqrt{\frac{\sum_{i=1}^{N}(r_i-\bar r)^2}{N-1}}.
\]
Здесь $s$ --- описательная характеристика разброса полученных остатков. Это не оценка известной погрешности TLE и не специальная оценка дисперсии регрессионной модели с поправкой на число параметров. После подгонки прямой с константой среднее остатков обычно близко к нулю, но в коде оно вычисляется явно.

Интервал считается кандидатом, если хотя бы в одном канале
\[
 |r_i-\bar r|>3s,\qquad
 Z_i=\frac{|r_i-\bar r|}{s}>3.
\]
Иными словами, ищется отклонение от обычного поведения, которое по величине превышает три типичных масштаба разброса. Для интервала берётся максимум $Z$ двух каналов. Это простое правило предварительного отбора: его легко вычислить, показать на графике и объяснить.

Число 3 --- распространённая рабочая граница для поиска крупных выбросов, а не доказанная граница манёвра или оптимальное значение именно для данного архива. Проверяется чувствительность к границам $2s$, $3s$, $4s$. В этой версии нет p-значений, t-критерия, поправок на число проверок или заявления о заданной вероятности ложной тревоги.
'''
    for fit, label, unit in zip(fits, [r'$\Delta T$', r'$\Delta v_E$'], ['км','м/с']):
        text += f'Для {label}: $\\bar r={fit[2]:.8f}$ {unit}, $s={fit[3]:.8f}$ {unit}; граница $3s={3*fit[3]:.8f}$ {unit}.\\par\n'
    text += f'При границах 2; 3; 4 стандартных отклонения выделено {", ".join(map(str,counts))} интервалов соответственно.\n'
    text += r'''
\subsection{Что ограничивает достоверность}
Среднее и стандартное отклонение вычисляются по той же выборке, которую проверяем. Несколько крупных выбросов способны увеличить $s$ и скрыть часть аномалий. Ошибки TLE могут быть зависимыми, иметь асимметричное распределение и разный разброс при разных горизонтах. Поэтому правило трёх стандартных отклонений не задаёт надёжной частоты ложных тревог; при просмотре многих интервалов случайные превышения также возможны. Гистограммы и остатки против прогноза помогают оценить эти ограничения визуально.

Кандидат означает необычное расхождение с SGP4. Его причиной могут быть управление, уточнение орбиты или ошибки моделирования сопротивления и наблюдений. Ни один флаг не подтверждает тягу без дополнительных данных. Отсутствие флага не исключает слабый манёвр или воздействие в пробеле архива.

\section{Предполагаемые интервалы и характеристики изменений}
Даты указаны в UTC. $\Delta a_K$ включает естественное изменение средних элементов между TLE; $\Delta v_E$ --- энергетический остаток относительно прогноза. Последний столбец --- максимальная нормированная величина остатка в двух каналах. Все строки являются неподтверждёнными кандидатами.
\begin{center}\small\begin{longtable}{lrrrrr}\hline
Интервал & $\Delta t$, ч & $|\Delta r|$, км & $\Delta v_E$, м/с & $\Delta a_K$, м & $Z_{\max}$\\\hline
'''
    text += (FOLDER/'maneuver_table.tex').read_text(encoding='utf-8')
    text += r'''\hline\end{longtable}\end{center}\section{Графики}
'''
    names = ['01_elements','02_sampling_drag','03_states','04_orbits','05_residuals','06_detection','07_sensitivity','08_diagnostics']
    captions = ['Средние элементы орбиты.', 'BSTAR и интервалы между TLE.', 'Восстановленное движение с шагом 60 с.',
                'Десять витков и расчётные состояния на эпохи TLE.', 'Расхождения в базисе RTN.',
                'Поиск кандидатов по правилу трёх стандартных отклонений.', 'Горизонт прогноза и чувствительность к границе.',
                'Линейный тренд, гистограммы и разброс остатков.']
    for name, caption in zip(names,captions):
        text += '\\begin{figure}[p]\\centering\\includegraphics[width=.95\\textwidth,height=.82\\textheight,keepaspectratio]{'+name+'.png}\\caption{'+caption+'}\\end{figure}\n'
    text += r'''\clearpage\section{Выводы}
Критерий основан на простых характеристиках выборки: линейной зависимости от горизонта, среднем остатке и его стандартном отклонении. Выделяются интервалы с необычно большим остатком хотя бы в одном канале.
'''
    text += (f'При границе 3s получено {sum(detected)} интервалов-кандидатов. '
             f'За покрытый интервал $a_K$ изменилась на {mean_a[-1]-mean_a[0]:+.3f} км, '
             f'$e$ на {ecc[-1]-ecc[0]:+.7f}, $i$ на {inc[-1]-inc[0]:+.4f} градуса.\n')
    text += r'''Плавное изменение энергии согласуется с сопротивлением атмосферы, а прецессия узла и перигея ожидаема в несферическом поле Земли. Для выделенных интервалов следует проверить исходные TLE, последующие наборы и независимые наблюдения. Правило не определяет точное время включения, направление или силу тяги. Неполное покрытие месяца ограничивает выводы.
\end{document}
'''
    (FOLDER/'report.tex').write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
