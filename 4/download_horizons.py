"""Загрузить геоцентрические координаты Луны и Солнца из JPL Horizons."""
from pathlib import Path
import requests

URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
FOLDER = Path(__file__).resolve().parent / "data"

for body, name in [("301", "moon"), ("10", "sun")]:
    parameters = {
        "format": "json", "COMMAND": f"'{body}'", "EPHEM_TYPE": "VECTORS",
        "CENTER": "'500@399'", "START_TIME": "'2026-11-22 02:57'",
        "STOP_TIME": "'2026-11-29 02:59'", "STEP_SIZE": "'1 m'",
        "TIME_TYPE": "TDB", "OUT_UNITS": "KM-S", "REF_PLANE": "FRAME",
        "REF_SYSTEM": "ICRF", "VEC_CORR": "NONE", "VEC_TABLE": "1",
        "CSV_FORMAT": "YES", "OBJ_DATA": "YES",
    }
    response = requests.get(URL, params=parameters, timeout=180)
    response.raise_for_status()
    result = response.json()
    text = result.get("result", "")
    if "$$SOE" not in text or "$$EOE" not in text:
        raise ValueError(f"Horizons не вернул таблицу {name}: {result.get('error', text)}")
    FOLDER.mkdir(exist_ok=True)
    (FOLDER / f"horizons_{name}.txt").write_text(text, encoding="utf-8")
    print(f"Сохранена таблица {name}")

# Horizons принимает TLE напрямую: числовой запрос 57172 выбирает астероид.
tle = (FOLDER.parent.parent / "3" / "data" / "tle_57172.txt").read_text(encoding="ascii").strip()
parameters = {
    "format": "json", "COMMAND": "'TLE'", "TLE": "'" + tle + "'",
    "EPHEM_TYPE": "ELEMENTS", "CENTER": "'500@399'",
    "START_TIME": "'2026-11-22 02:57:32.941'",
    "STOP_TIME": "'2026-11-29 02:57:32.941'", "STEP_SIZE": "'1 m'",
    "OUT_UNITS": "KM-S", "REF_PLANE": "FRAME", "REF_SYSTEM": "ICRF",
    "CSV_FORMAT": "YES", "OBJ_DATA": "YES", "TP_TYPE": "ABSOLUTE",
}
response = requests.get(URL, params=parameters, timeout=180)
response.raise_for_status()
result = response.json()
text = result.get("result", "")
if "$$SOE" not in text or "$$EOE" not in text or "TLE ID = 57172" not in text:
    raise ValueError(f"Horizons не вернул элементы UMKA: {result.get('error', text)}")
(FOLDER / "horizons_umka_elements.txt").write_text(text, encoding="utf-8")
print("Сохранены элементы UMKA 1 из Horizons")
