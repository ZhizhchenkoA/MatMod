"""Архив за ноябрь 2026: прямой Space-Track или его копия в СОНИКС."""
import argparse
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path

import requests
from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime

FOLDER = Path(__file__).resolve().parent
START = datetime(2026, 11, 1, tzinfo=timezone.utc)
STOP = datetime(2026, 12, 1, tzinfo=timezone.utc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=['mirror', 'spacetrack', 'cached'], default='mirror')
    args = parser.parse_args()
    output = FOLDER / 'tle_57171_2026-11.txt'
    records = []
    if args.source == 'spacetrack':
        query = ('https://www.space-track.org/basicspacedata/query/class/gp_history/'
                 'NORAD_CAT_ID/57171/EPOCH/2026-11-01--2026-12-01/'
                 'orderby/EPOCH%20asc/format/tle')
        with requests.Session() as session:
            response = session.post('https://www.space-track.org/ajaxauth/login',
                                    data={'identity': input('Space-Track email: '),
                                          'password': getpass('Space-Track password: ')}, timeout=60)
            response.raise_for_status()
            response = session.get(query, timeout=120)
            response.raise_for_status()
            lines = response.text.splitlines()
            for k, line in enumerate(lines[:-1]):
                if line.startswith('1 ') and lines[k+1].startswith('2 '):
                    records.append((line, lines[k+1], ''))
        origin = 'Space-Track, прямой запрос gp_history; ' + query
    elif args.source == 'cached':
        lines = (FOLDER / 'tle_history_57171.txt').read_text(encoding='utf-8').splitlines()
        records = [(line, lines[k+1], '') for k, line in enumerate(lines[:-1]) if line.startswith('1 ')]
        origin = 'Сохранённые TLE CelesTrak через СОНИКС из предыдущего расчёта. Прямой вход в Space-Track не выполнен.'
    else:
        url = 'https://sonik.space/api/tles/?satellite_norad=57171'
        while url:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            page = response.json()
            for item in page['results']:
                if item['tle_source'] in ['Space-Track.org', 'SpaceTrack']:
                    records.append((item['tle1'], item['tle2'], item['updated']))
            if page['results'] and datetime.fromisoformat(page['results'][-1]['updated'].replace('Z', '+00:00')) < START:
                break
            url = page['next']
        origin = ('Копия Space-Track из СОНИКС; https://sonik.space/api/tles/?satellite_norad=57171; '
                  'tle_source = Space-Track.org / SpaceTrack. Прямой вход в Space-Track не выполнен.')
    selected = {}
    for line1, line2, updated in records:
        epoch = sat_epoch_datetime(Satrec.twoline2rv(line1, line2))
        if START <= epoch < STOP:
            # API идёт от новых загрузок к старым; оставляем последнюю версию эпохи.
            if epoch not in selected:
                selected[epoch] = (line1, line2)
    if len(selected) < 3:
        raise ValueError('Не получен достаточный архив: проверьте доступ и диапазон эпох')
    with output.open('w', encoding='utf-8') as file:
        for epoch in sorted(selected):
            file.write('0 RASSVET-1.3\n' + '\n'.join(selected[epoch]) + '\n')
    provenance = origin + f'\nПолучено UTC: {datetime.now(timezone.utc).isoformat()}\nНаборов: {len(selected)}\n'
    output.with_suffix('.source.txt').write_text(provenance, encoding='utf-8')
    print(provenance, output)


if __name__ == '__main__':
    main()
