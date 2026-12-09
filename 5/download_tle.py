"""Скачать исторические двухстрочные TLE RASSVET-1.3 из публичного API СОНИКС."""

from datetime import datetime, timezone
from pathlib import Path

import requests
from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime

start = datetime(2026, 11, 8, tzinfo=timezone.utc)
end = datetime(2026, 12, 8, 22, 35, 52, tzinfo=timezone.utc)
url = 'https://sonik.space/api/tles/?satellite_norad=57171'
records = []
while url:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    page = response.json()
    for item in page['results']:
        if item['tle_source'] != 'Celestrak':
            continue
        line1, line2 = item['tle1'], item['tle2']
        epoch = sat_epoch_datetime(Satrec.twoline2rv(line1, line2))
        if start <= epoch <= end:
            records.append((epoch, line1, line2))
    if page['results'] and datetime.fromisoformat(page['results'][-1]['updated'].replace('Z', '+00:00')) < start:
        break
    url = page['next']

records.sort()
unique = []
for record in records:
    if not unique or record[0] != unique[-1][0]:
        unique.append(record)
if len(unique) < 2:
    raise ValueError('Не найдены хотя бы два TLE за указанный период')
output = Path(__file__).resolve().parent / 'tle_history_57171.txt'
with output.open('w', encoding='utf-8') as file:
    for epoch, line1, line2 in unique:
        file.write(f'0 RASSVET-1.3\n{line1}\n{line2}\n')
print(f'Сохранено TLE: {len(unique)}; {unique[0][0]} — {unique[-1][0]}')
print(output)
