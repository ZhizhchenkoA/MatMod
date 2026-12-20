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
THRESHOLD = 6.0


def robust_score(values, valid):
    center = np.median(values[valid])
    scale = 1.4826 * np.median(abs(values[valid] - center))
    if scale <= np.finfo(float).eps:
        raise ValueError('Недостаточный разброс для статистического критерия')
    return abs(values - center) / scale, center, scale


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
    # Нормирование на время уменьшает влияние разных горизонтов прогноза.
    q = distance / (dt/3600)        # км/час, диагностический показатель
    w = energy_dv / dt * 1e6       # мкм/с², энергетический остаток
    zq, cq, sq = robust_score(q, valid)
    zw, cw, sw = robust_score(w, valid)
    score = np.maximum(zq, zw)
    detected = valid & (score > THRESHOLD)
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
    for ax, values, label in [(axes[0], zq, 'Отклонение нормированного расхождения положения'),
                              (axes[1], zw, 'Отклонение энергетического остатка')]:
        ax.plot(times[1:], np.where(valid, values, np.nan), '.-', label='Пригодные интервалы')
        ax.scatter(np.array(times[1:])[detected], values[detected], color='red', label='Кандидаты')
        ax.axhline(THRESHOLD, color='red', linestyle='--', label='Порог 6')
        ax.set_ylabel('Робастная оценка Z')
        ax.set_title(label)
        format_time(ax); ax.legend(fontsize=9)
        ax.set_xlabel('Дата, UTC')
    figures.append(('06_detection', fig))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].scatter(dt[valid]/3600, distance[valid], label='До двух суток')
    axes[0].scatter(dt[~valid]/3600, distance[~valid], color='gray', label='Длинный пробел')
    axes[0].set(xlabel='Интервал, ч', ylabel='Модуль расхождения, км', title='Длительность прогноза и расхождение')
    axes[0].legend()
    thresholds = [3, 4.5, 6, 8]
    counts = [sum(valid & (score > threshold)) for threshold in thresholds]
    axes[1].bar([str(t) for t in thresholds], counts)
    axes[1].set(xlabel='Порог Z', ylabel='Число кандидатов', title='Чувствительность к порогу')
    figures.append(('07_sensitivity', fig))
    with PdfPages(output / 'graphs.pdf') as pdf:
        for name, fig in figures:
            pdf.savefig(fig)
            fig.savefig(output / (name+'.png'), dpi=160)
            plt.close(fig)

    lines = []
    for k in selected:
        lines.append(f'{times[k]:%d.%m %H:%M} -- {times[k+1]:%d.%m %H:%M} & '
                     f'{dt[k]/3600:.2f} & {distance[k]:.3f} & {energy_dv[k]:+.4f} & '
                     f'{(mean_a[k+1]-mean_a[k])*1000:+.1f} & {score[k]:.1f} \\\\')
    if not lines:
        lines = [r'\multicolumn{6}{c}{При выбранном пороге кандидаты не выявлены.} \\']
    (FOLDER/'maneuver_table.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    summaries = [f'{times[0]} — {times[-1]}', f'TLE {len(sats)}, пар {len(dt)}, пригодно {sum(valid)}, кандидатов {sum(detected)}',
                 f'Δa = {mean_a[-1]-mean_a[0]:.4f} км; Δe = {ecc[-1]-ecc[0]:+.7f}; Δi = {inc[-1]-inc[0]:+.5f}°',
                 f'q: median {cq:.6f}, scale {sq:.6f}; w: median {cw:.6f}, scale {sw:.6f}',
                 f'Пороги {thresholds}: {counts}']
    (FOLDER/'monthly_results.txt').write_text('\n'.join(summaries)+'\n'+'\n'.join(lines), encoding='utf-8')
    print('\n'.join(summaries))
    make_report(times, valid, detected, cq, sq, cw, sw, counts, mean_a, ecc, inc)
    for _ in range(2):
        result = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'report.tex'],
                                cwd=FOLDER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout.decode(errors='replace')[-3000:])
    print('Отчёт:', FOLDER/'report.pdf')


def make_report(times, valid, detected, cq, sq, cw, sw, counts, mean_a, ecc, inc):
    source = (FOLDER/'tle_57171_2026-11.source.txt').read_text(encoding='utf-8').splitlines()[0]
    source = source.replace('&', r'\&').replace('_', r'\_').replace('%', r'\%')
    header = r'''\documentclass[12pt,a4paper]{article}
\usepackage[T2A]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[russian]{babel}
\usepackage{amsmath,graphicx,geometry,hyperref,longtable}
\geometry{margin=20mm}
\setlength{\emergencystretch}{3em}
\graphicspath{{monthly_plots/}}
\title{Задание 5. Поиск предполагаемых манёвров RASSVET-1.3}
\author{}\date{Ноябрь 2026 года}
\begin{document}\maketitle
\section{Исходные данные и охват анализа}
Выбран спутник 2023-091F, NORAD 57171. Календарный интервал исследования: с 1 ноября 2026 г., 00:00 UTC до 1 декабря 2026 г., 00:00 UTC (правая граница исключена).
'''
    text = header + f'Источник: {source}\n\n'
    text += (f'В доступной выборке {len(times)} наборов, от {times[0]:%d.%m.%Y %H:%M} '
             f'до {times[-1]:%d.%m.%Y %H:%M} UTC. '
             f'Пригодно для критерия {sum(valid)} из {len(valid)} интервалов.\n\n')
    text += r'''Полный месяц пока не обеспечен: в сохранённом архиве нет начала ноября и есть внутренние пробелы. Это ограничивает выводы указанным покрытием. Для буквального выполнения требования получить архив на сайте Space-Track необходимо выполнить прямую загрузку с собственной учётной записью: \texttt{python 5/download\_month.py --source spacetrack}. Получение данных прямым входом в Space-Track при подготовке этой версии не выполнено. Скрипт анализа рассчитан на повторный запуск после загрузки без ручного изменения таблиц и графиков.

\section{Восстановление движения и параметры орбиты}
Внутри каждого интервала состояние TEME рассчитывается SGP4 с шагом 60 с по последнему доступному TLE; после новой эпохи используется новый набор. Через пробелы более двух суток непрерывная траектория не проводится. Это последовательность уточняемых прогнозов, а не единая непрерывная динамическая траектория; на границах возможны скачки.

Графики элементов показывают средние параметры TLE, а не оскулирующие элементы. Большая полуось приближённо определяется из среднего движения: $a_K=(\mu/n^2)^{1/3}$, $\mu=398600{,}8$ км$^3$/с$^2$, $n$ в рад/с. Углы узла и перигея развёрнуты без скачков на $360^\circ$. Красные области на временных графиках показывают интервалы-кандидаты. Параметр BSTAR характеризует эффективное сопротивление в SGP4 и не является измеренной тягой.

\section{Способ обнаружения и выбор критериев}
Каждый предыдущий TLE распространяется до эпохи следующего. В тот же момент рассчитывается состояние нового TLE. Разности $\Delta\mathbf r$ и $\Delta\mathbf v$ равны новому состоянию минус предсказанное. Оба состояния заданы в TEME; для иллюстрации разность положения проектируется на радиальное, поперечное и нормальное направления нового состояния (RTN).

Для уменьшения влияния неодинаковых интервалов используем $q=\lVert\Delta\mathbf r\rVert/\Delta t$ в км/ч. Дополнительный диагностический показатель определяется через разность двухтельных удельных энергий:
\[
 \varepsilon=v^2/2-\mu/r,\qquad
 w=\frac{\varepsilon_{\rm new}-\varepsilon_{\rm pred}}{v_{\rm pred}\Delta t}.
\]
В программе $w$ выражен в мкм/с$^2$. Это энергетический остаток относительно SGP4; по нему нельзя однозначно восстановить тягу или длительность включения двигателя.

Для каждого показателя на интервалах от 30 минут до 48 часов вычисляем медиану $c$ и робастный масштаб $s=1{,}4826\,\operatorname{median}|x-c|$. Далее $Z=|x-c|/s$. Интервал объявляем кандидатом, если $\max(Z_q,Z_w)>6$. Большие пробелы исключены из классификации: они дают неопределённое время воздействия и повышенную ошибку прогноза. Слишком короткие интервалы усиливают шум при делении на время.

Порог 6 выбран как консервативный поисковый критерий для выделения сильных отклонений относительно фона именно этой выборки. Он не задаёт вероятность манёвра или уровень статистической значимости: независимость, нормальность ошибок и точность TLE не установлены. Два показателя также не независимы. На графике чувствительности показано, как число кандидатов меняется при порогах 3; 4,5; 6 и 8. Нормирование по времени приближённое: ошибка SGP4 не обязана расти линейно.
'''
    text += (f'Для $q$: $c={cq:.6f}$ км/ч, $s={sq:.6f}$ км/ч. '
             f'Для $w$: $c={cw:.6f}$ мкм/с$^2$, $s={sw:.6f}$ мкм/с$^2$. '
             f'Число кандидатов при порогах 3; 4,5; 6; 8: {", ".join(map(str,counts))}.\n')
    text += r'''\section{Таблица предполагаемых интервалов}
Начало и конец --- эпохи соседних TLE в UTC. $\Delta a_K$ --- разность средних параметров соседних наборов; она включает естественный дрейф. $\Delta v_E$ --- эквивалент разности энергий, а не измеренный импульс двигателя. Все строки являются \textbf{неподтверждёнными кандидатами}.
\begin{center}\small
\begin{longtable}{lrrrrr}
\hline
Интервал, UTC & $\Delta t$, ч & $|\Delta r|$, км & $\Delta v_E$, м/с & $\Delta a_K$, м & $Z_{\max}$\\\hline
\input{maneuver_table.tex}
\hline
\end{longtable}\end{center}
\section{Графики}
'''
    captions = ['Средние элементы орбиты и их изменение.', 'BSTAR и интервалы между наборами TLE.',
                'Декартово движение: расстояние от центра Земли и скорость.',
                'Десять витков по начальному TLE и состояния на эпохи всех TLE. Красные точки --- расчётные положения, а не места измерений.',
                'Расхождения прогноза и следующего набора в RTN.',
                'Результаты критерия поиска предполагаемых манёвров.',
                'Влияние горизонта прогноза и чувствительность к порогу.']
    names = ['01_elements', '02_sampling_drag', '03_states', '04_orbits', '05_residuals', '06_detection', '07_sensitivity']
    for name, caption in zip(names, captions):
        text += '\\begin{figure}[p]\\centering\\includegraphics[width=0.95\\textwidth,height=0.82\\textheight,keepaspectratio]{'+name+'.png}\\caption{'+caption+'}\\end{figure}\n'
    text += r'''\clearpage\section{Выводы}
Изменения узла и аргумента перигея ожидаемы в несферическом поле Земли; плавное уменьшение большой полуоси согласуется с атмосферным сопротивлением. У почти круговой орбиты аргумент перигея чувствителен к малым изменениям эксцентриситета. Поэтому сами по себе эти изменения не доказывают управление.
'''
    text += (f'За фактический интервал выборки большая полуось изменилась на {mean_a[-1]-mean_a[0]:+.3f} км, '
             f'эксцентриситет на {ecc[-1]-ecc[0]:+.7f}, наклонение на {inc[-1]-inc[0]:+.4f} градуса. '
             f'Выделено {sum(detected)} интервалов-кандидатов по формальному критерию. ')
    text += r'''Их границы приведены в таблице: точный момент воздействия внутри интервала по TLE не восстанавливается. Кандидаты могут объясняться манёвром, уточнением орбиты, ошибкой сопротивления или изменением качества исходных наблюдений. Ни один кандидат не считается подтверждённым включением двигателя. Обнаружение требует дополнительной проверки по независимым наблюдениям или телеметрии.

Пропуски в архиве и выбранные пороги ограничивают чувствительность метода: отсутствие флага не исключает слабый или кратковременный манёвр. Полный прямой архив Space-Track за календарный месяц необходим для завершения проверки требования к источнику и покрытию данных. После его получения все оценки следует пересчитать.
\end{document}
'''
    if source.startswith('Space-Track, прямой'):
        left = text.index('Полный месяц пока не обеспечен:')
        right = text.index(r'\section{Восстановление', left)
        text = text[:left] + ('Архив получен прямым запросом Space-Track за календарный месяц. '
                              'Даты первых и последних доступных эпох приведены выше; '
                              'пропуски между опубликованными наборами показаны на графике.\n\n') + text[right:]
        left = text.index('Полный прямой архив Space-Track за календарный месяц необходим')
        right = text.index(r'\end{document}', left)
        text = text[:left] + text[right:]
    text = text.replace(r'\input{maneuver_table.tex}', (FOLDER/'maneuver_table.tex').read_text(encoding='utf-8'))
    (FOLDER/'report.tex').write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
