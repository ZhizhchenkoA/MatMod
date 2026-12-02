"""Движение UMKA 1 под действием Земли, Луны и Солнца."""
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from sgp4.api import Satrec, WGS72
from sgp4.conveniences import sat_epoch_datetime
from astropy import units as u
from astropy.coordinates import TEME, GCRS, CartesianRepresentation, CartesianDifferential
from astropy.time import Time
from astropy.utils import iers

# км, с; геоцентрические данные Horizons в ICRF, время — TDB.
MU_EARTH = 398600.4355070226  # значение GM из таблицы элементов Horizons
MU_MOON = 4902.800066
MU_SUN = 132712440041.93938
EARTH_RADIUS = 6378.137
DAYS = 7
STEP = 60
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def read_horizons(path):
    """Строки CSV между $$SOE и $$EOE; календарное поле не используется."""
    text = path.read_text(encoding="utf-8")
    block = text.split("$$SOE")[1].split("$$EOE")[0]
    rows = []
    for line in block.strip().splitlines():
        fields = line.split(",")
        rows.append([float(fields[0])] + [float(value) for value in fields[2:] if value.strip()])
    return np.array(rows)


def initial_state():
    """SGP4 в эпоху TLE, преобразование TEME в геоцентрические оси ICRS/GCRS."""
    lines = (ROOT.parent / "3" / "data" / "tle_57172.txt").read_text(encoding="ascii").splitlines()
    satellite = Satrec.twoline2rv(lines[1], lines[2], WGS72)
    epoch = Time(sat_epoch_datetime(satellite), scale="utc")
    error, position, velocity = satellite.sgp4(satellite.jdsatepoch, satellite.jdsatepochF)
    if error:
        raise ValueError(f"Ошибка SGP4 в эпоху TLE: {error}")
    iers.conf.auto_download = False
    state = CartesianRepresentation(np.array(position)*u.km,
        differentials=CartesianDifferential(np.array(velocity)*u.km/u.s))
    geo = TEME(state, obstime=epoch).transform_to(GCRS(obstime=epoch))
    r = geo.cartesian.xyz.to_value(u.km)
    v = geo.cartesian.differentials["s"].d_xyz.to_value(u.km/u.s)
    return epoch, r, v


def elements(r, v, seconds, epoch):
    """Оскулирующие элементы и последний перицентр по §1.10 (эллипс)."""
    radius = np.linalg.norm(r, axis=1)
    h = np.cross(r, v)
    hlen = np.linalg.norm(h, axis=1)
    nodes = np.cross(np.array([0., 0., 1.]), h)
    nlen = np.linalg.norm(nodes, axis=1)
    ev = np.cross(v, h)/MU_EARTH-r/radius[:, None]
    e = np.linalg.norm(ev, axis=1)
    a = 1/(2/radius-np.sum(v*v, axis=1)/MU_EARTH)
    inc = np.arccos(np.clip(h[:, 2]/hlen, -1, 1))
    node = np.mod(np.arctan2(nodes[:, 1], nodes[:, 0]), 2*np.pi)
    argp = np.mod(np.arctan2(np.sum(np.cross(nodes, ev)*h, axis=1)/(nlen*e*hlen),
                            np.sum(nodes*ev, axis=1)/(nlen*e)), 2*np.pi)
    nu = np.arctan2(np.sum(np.cross(ev, r)*h, axis=1)/(e*radius*hlen),
                    np.sum(ev*r, axis=1)/(e*radius))
    E = np.mod(2*np.arctan2(np.sqrt(1-e)*np.sin(nu/2),
                             np.sqrt(1+e)*np.cos(nu/2)), 2*np.pi)
    M = np.mod(E-e*np.sin(E), 2*np.pi)
    mean_motion = np.sqrt(MU_EARTH/a**3)
    # τ — последний момент перицентра, секунд относительно эпохи TLE.
    tau = seconds-M/mean_motion
    return np.column_stack((a, e, np.degrees(inc), np.degrees(node), np.degrees(argp), tau))


def main():
    epoch, r0, v0 = initial_state()
    moon = read_horizons(DATA / "horizons_moon.txt")
    sun = read_horizons(DATA / "horizons_sun.txt")
    tle_lines = (ROOT.parent / "3" / "data" / "tle_57172.txt").read_text(encoding="ascii").splitlines()
    horizons_text = (DATA / "horizons_umka_elements.txt").read_text(encoding="utf-8")
    if tle_lines[1] not in horizons_text or tle_lines[2] not in horizons_text:
        raise ValueError("TLE отличается от набора, использованного для таблицы Horizons")
    horizons = read_horizons(DATA / "horizons_umka_elements.txt")
    epoch_jd = epoch.tdb.jd
    moon_time = (moon[:, 0]-epoch_jd)*86400
    sun_time = (sun[:, 0]-epoch_jd)*86400
    end = DAYS*86400
    if moon_time[0] > 0 or moon_time[-1] < end or sun_time[0] > 0 or sun_time[-1] < end:
        raise ValueError("Таблицы Horizons не покрывают интервал моделирования")
    moon_position = CubicSpline(moon_time, moon[:, 1:4], axis=0, extrapolate=False)
    sun_position = CubicSpline(sun_time, sun[:, 1:4], axis=0, extrapolate=False)

    def acceleration(t, state):
        r = state[:3]
        acc = -MU_EARTH*r/np.linalg.norm(r)**3
        for mu, body in ((MU_MOON, moon_position(t)), (MU_SUN, sun_position(t))):
            # Притяжение спутника минус ускорение центра Земли.
            relative = body-r
            acc += mu*(relative/np.linalg.norm(relative)**3-body/np.linalg.norm(body)**3)
        return np.hstack((state[3:], acc))

    times = np.arange(0, end+STEP, STEP, dtype=float)
    result = solve_ivp(acceleration, (0, end), np.r_[r0, v0], t_eval=times,
                       method="DOP853", rtol=1e-11, atol=1e-12, max_step=120)
    if not result.success:
        raise RuntimeError(result.message)
    r = result.y[:3].T
    v = result.y[3:].T
    el = elements(r, v, times, epoch)
    radius = np.linalg.norm(r, axis=1)
    speed = np.linalg.norm(v, axis=1)
    # Horizons ELEMENTS: JD, EC, QR, IN, OM, W, Tp, N, MA, TA, A, AD, PR.
    htimes = (horizons[:, 0]-epoch_jd)*86400
    if len(htimes) != len(times) or np.max(np.abs(htimes-times)) > 0.1:
        raise ValueError("Времена элементов Horizons не совпадают с сеткой моделирования")
    ref = np.column_stack((horizons[:, 10], horizons[:, 1], horizons[:, 3],
                           horizons[:, 4], horizons[:, 5]))
    delta = el[:, :5]-ref
    delta[:, 3:5] = (delta[:, 3:5]+180) % 360-180
    # Horizons выдаёт ближайший перицентр: при Tp > t вычитаем один период.
    tp_h = (horizons[:, 6]-epoch_jd)*86400
    tp_h -= np.where(tp_h > times+0.01, horizons[:, 12], 0)
    tau_difference = el[:, 5]-tp_h
    RESULTS.mkdir(exist_ok=True)
    headers = "t_s,x_km,y_km,z_km,vx_km_s,vy_km_s,vz_km_s,a_km,e,i_deg,Omega_deg,omega_deg,tau_last_s"
    np.savetxt(RESULTS / "orbit.csv", np.column_stack((times, r, v, el)), delimiter=",", header=headers, comments="")
    np.savetxt(RESULTS / "comparison.csv", np.column_stack((times, ref, delta, tp_h, tau_difference)),
        delimiter=",", header="t_s,h_a_km,h_e,h_i_deg,h_Omega_deg,h_omega_deg,delta_a_km,delta_e,delta_i_deg,delta_Omega_deg,delta_omega_deg,h_tau_last_s,delta_tau_s", comments="")

    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(111, projection="3d")
    u1 = np.linspace(0, 2*np.pi, 48); u2 = np.linspace(0, np.pi, 24)
    ax.plot_surface(EARTH_RADIUS*np.outer(np.cos(u1), np.sin(u2)),
                    EARTH_RADIUS*np.outer(np.sin(u1), np.sin(u2)),
                    EARTH_RADIUS*np.outer(np.ones_like(u1), np.cos(u2)), color="skyblue", alpha=0.35)
    ax.plot(r[:, 0], r[:, 1], r[:, 2], lw=0.6, color="firebrick")
    lim = np.max(np.abs(r))*1.05
    ax.set(xlabel="x, км", ylabel="y, км", zlabel="z, км", title="UMKA 1: 7 суток, геоцентрические оси ICRF")
    ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim); ax.set_zlim(-lim,lim); ax.set_box_aspect((1,1,1))
    fig.tight_layout(); fig.savefig(RESULTS / "trajectory.pdf"); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, values, label in zip(axes, (radius, speed), ("r, км", "v, км/с")):
        ax.plot(times/3600, values, lw=0.5); ax.set_ylabel(label); ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Время от эпохи TLE, ч")
    fig.tight_layout(); fig.savefig(RESULTS / "radius_speed.pdf"); plt.close(fig)

    period = 2*np.pi*np.sqrt(el[0, 0]**3/MU_EARTH)
    labels = ["a, км", "e", "i, град", "Ω, град", "ω, град"]
    for interval, filename in ((times <= end, "elements_7days.pdf"),
                               (times <= period, "elements_one_orbit.pdf")):
        fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
        for k, ax in enumerate(axes):
            values = el[:, k].copy()
            if k in (3, 4):
                values[1:][np.abs(np.diff(values)) > 180] = np.nan
            ax.plot(times[interval]/3600, values[interval], lw=0.65)
            ax.set_ylabel(labels[k]); ax.grid(alpha=0.3)
        axes[-1].set_xlabel("Время от эпохи TLE, ч")
        fig.tight_layout(); fig.savefig(RESULTS / filename); plt.close(fig)

    fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
    for k, ax in enumerate(axes):
        ax.plot(times/3600, delta[:, k], lw=0.65)
        ax.set_ylabel("Δ"+labels[k]); ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Время от эпохи TLE, ч")
    fig.tight_layout(); fig.savefig(RESULTS / "comparison.pdf"); plt.close(fig)

    moon_acc = MU_MOON*((moon_position(0)-r0)/np.linalg.norm(moon_position(0)-r0)**3-moon_position(0)/np.linalg.norm(moon_position(0))**3)
    sun_acc = MU_SUN*((sun_position(0)-r0)/np.linalg.norm(sun_position(0)-r0)**3-sun_position(0)/np.linalg.norm(sun_position(0))**3)
    print("Эпоха UTC:", epoch.utc.isot, "TDB:", epoch.tdb.isot)
    print("r0, км:", r0, "v0, км/с:", v0)
    print("Период, с:", period, "точек:", len(times))
    print("Ускорения в эпоху, км/с²: Земля", MU_EARTH/np.linalg.norm(r0)**2,
          "Луна", np.linalg.norm(moon_acc), "Солнце", np.linalg.norm(sun_acc))
    print("Начальные элементы (a, e, i, Ω, ω, τ с):", el[0])
    print("Horizons в эпоху (a, e, i, Ω, ω):", ref[0])
    print("Начальные разности (a, e, i, Ω, ω):", delta[0])
    print("Максимум |разности| за 7 суток:", np.max(np.abs(delta), axis=0))
    print("Начальное τ (UTC):", (epoch.tdb + el[0, 5]*u.s).utc.isot)
    print("τ разность начальная, с:",tau_difference[0])
    print("Диапазоны r и v:", radius.min(),radius.max(),speed.min(),speed.max())
    print("Диапазоны элементов:")
    for k, label in enumerate(labels):
        print(label, np.min(el[:,k]), np.max(el[:,k]))
    print("Расчёт завершён:", RESULTS)


if __name__ == "__main__":
    main()
