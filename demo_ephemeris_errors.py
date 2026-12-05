"""Recompute the GRACE-FO-1 orbit errors directly at native GNV1B epochs."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import CartesianDifferential, CartesianRepresentation, GCRS, ITRS, TEME
from astropy.time import Time
from astropy.utils import iers
from scipy.interpolate import BarycentricInterpolator
from sgp4.api import Satrec, WGS72
from sgp4.io import verify_checksum


ROOT = Path(__file__).resolve().parent
# First and last scheduled frame times from the original run (indices 676..2499, 0.2 s).
OBSERVATION = (135.2, 499.8)


def read_gnv(path, midnight, first, last):
    origin = Time("2000-01-01T11:59:47", scale="utc")  # GNV1B continuous seconds
    midnight_tag = round((midnight - origin).to_value(u.s))
    seconds, positions, velocities = [], [], []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.strip() == "# End of YAML header":
                break
        for line in stream:
            fields = line.split()
            sec = int(fields[0]) - midnight_tag
            if first <= sec <= last:
                if len(fields) != 16 or fields[1:3] != ["C", "E"] or fields[-1] != "00000000":
                    raise ValueError(f"Unexpected GNV1B identity, frame or quality at {sec}")
                seconds.append(sec)
                positions.append(fields[3:6])
                velocities.append(fields[9:12])
    if not np.array_equal(seconds, np.arange(np.ceil(first), np.floor(last) + 1)):
        raise ValueError("Missing or duplicate native GNV1B epoch in the pass")
    return np.array(seconds), np.array(positions, float), np.array(velocities, float)


def read_cpf(path, midnight, seconds):
    lines = path.read_text(encoding="ascii").splitlines()
    h1, h2 = lines[0].split(), lines[1].split()
    if h1[1:3] != ["CPF", "2"] or h1[-1] != "gracefo1" or h2[3] != "43476" or h2[19] != "0":
        raise ValueError("Expected a terrestrial GRACE-FO-1 CPF")
    issue = Time(datetime(*map(int, h1[4:8])), scale="utc")
    if issue + 1 * u.hour > midnight + seconds[0] * u.s:
        raise ValueError("CPF issue hour does not precede the pass")
    rows = np.array([s.split()[2:8] for s in lines if s.startswith("10 0 ")], float)
    nodes = (rows[:, 0] - midnight.mjd) * 86400 + rows[:, 1]
    if np.any(rows[:, 2]) or not np.all(np.diff(nodes) == 120):
        raise ValueError("Unexpected CPF leap flag or sampling interval")
    cells = np.searchsorted(nodes, seconds, side="right") - 1
    if cells.min() < 4 or cells.max() + 5 >= len(nodes):
        raise ValueError("Missing support for centered 10-node interpolation")
    p = np.empty((len(seconds), 3))
    v = np.empty_like(p)
    offsets = np.arange(-4, 6)
    for cell in np.unique(cells):
        mask = cells == cell
        poly = BarycentricInterpolator(offsets, rows[cell + offsets, 3:6], axis=0)
        x = (seconds[mask] - nodes[cell]) / 120
        p[mask] = poly(x)
        v[mask] = poly.derivative(x) / 120
    return p, v, nodes, rows[:, 3:6], issue


def state(frame):
    return frame.cartesian.xyz.to_value(u.m).T, frame.velocity.d_xyz.to_value(u.m/u.s).T


def frame_at(frame, times, p, v):
    return frame(CartesianRepresentation(p.T, differentials=CartesianDifferential(v.T)), obstime=times)


def propagate_tle(path, pair, times):
    lines = path.read_text(encoding="ascii").splitlines()
    if not any(list(record) == pair for record in zip(lines[::2], lines[1::2])):
        raise ValueError("Selected TLE pair missing from historical file")
    verify_checksum(*pair)
    sat = Satrec.twoline2rv(*pair, WGS72)
    errors, p, v = sat.sgp4_array(times.utc.jd1, times.utc.jd2)
    if sat.satnum != 43476 or np.any(errors):
        raise ValueError(f"Invalid SGP4 result for {sat.satnum}: {np.unique(errors)}")
    teme = frame_at(TEME, times, p*u.km, v*u.km/u.s)
    epoch = Time(sat.jdsatepoch, sat.jdsatepochF, format="jd", scale="utc")
    return state(teme.transform_to(ITRS(obstime=times))), epoch


def rtn_errors(times, truth, predictions):
    def inertial(p, v):
        itrs = frame_at(ITRS, times, p*u.m, v*u.m/u.s)
        return state(itrs.transform_to(GCRS(obstime=times)))

    ref_p, ref_v = inertial(*truth)
    radial = ref_p / np.linalg.norm(ref_p, axis=1, keepdims=True)
    normal = np.cross(ref_p, ref_v)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    basis = np.stack((radial, np.cross(normal, radial), normal), axis=1)
    errors = {}
    for name, (p, v) in predictions.items():
        pi, vi = inertial(p, v)
        dr = np.einsum("nij,nj->ni", basis, pi - ref_p)
        dv = np.einsum("nij,nj->ni", basis, vi - ref_v)
        np.testing.assert_allclose(np.linalg.norm(dr, axis=1), np.linalg.norm(p - truth[0], axis=1),
                                   rtol=0, atol=1e-6)
        errors[name] = (dr, dv, p - truth[0], v - truth[1])
    return errors


def metrics(vectors):
    norms = np.linalg.norm(vectors, axis=1)
    return dict(rms_rtn=np.sqrt(np.mean(vectors**2, axis=0)).tolist(),
                rms_3d=float(np.sqrt(np.mean(norms**2))),
                min_3d=float(norms.min()), max_3d=float(norms.max()))


def write_plot(path, elapsed, errors):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.7), sharex=True, constrained_layout=True)
    for col, (name, (dr, dv, _, _)) in enumerate(errors.items()):
        axes[0, col].set_title(name)
        for ax, data, label in zip(axes[:, col], (dr, dv), ("Position error (m)", "Velocity error (m/s)")):
            ax.axvspan(*OBSERVATION, color="#dce9ee", alpha=.6, lw=0, label="Observation window")
            ax.axhline(0, color="#777777", lw=.6)
            for i, (letter, color) in enumerate(zip("RTN", ("#006da4", "#b64b09", "#268065"))):
                ax.plot(elapsed, data[:, i], label=letter, color=color, lw=1.6)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=.2)
        axes[1, col].set_xlabel("Seconds from pass start")
    axes[0, 0].legend(loc="best", ncol=2, fontsize=8)
    fig.suptitle("GRACE-FO-1   |   Predicted minus GNV1B, 1 January 2024")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_scene = ROOT / "data/tle_age_comparison/pass.json"
    if not default_scene.exists():
        default_scene = ROOT / "results_ntn/full/pass.json"
    parser.add_argument("--scene", type=Path, default=default_scene)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--out", type=Path, default=ROOT / "results_ntn/pure_ephemeris_demo")
    args = parser.parse_args()
    meta = json.loads(args.scene.read_text(encoding="utf-8"))
    for filename, expected in meta["source_sha256"].items():
        if hashlib.sha256((args.raw / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Raw input checksum mismatch: {filename}")
    start, end = [Time(datetime.fromisoformat(meta[k])) for k in ("start_utc", "end_utc")]
    midnight = Time(start.utc.isot[:10], scale="utc")
    first, last = [(t - midnight).to_value(u.s) for t in (start, end)]
    sec, p, v = read_gnv(args.raw / meta["truth_source"], midnight, first, last)
    times = midnight + sec*u.s
    elapsed = sec - first
    window = (elapsed >= OBSERVATION[0]) & (elapsed <= OBSERVATION[1])
    cpf_p, cpf_v, nodes, raw_positions, issue = read_cpf(args.raw / meta["cpf_source"], midnight, sec)

    iers.conf.auto_download = False
    table = iers.IERS_B.open(str(args.raw / "eopc04.1962-now"))
    with iers.earth_orientation_table.set(table):
        if np.any(table.ut1_utc(times, return_status=True)[-1] < 0) or np.any(table.pm_xy(times, return_status=True)[-1] < 0):
            raise ValueError("Earth orientation data outside coverage")
        tle, epoch = propagate_tle(args.raw / "gracefo1.tle", meta["selected_tles"]["tle1"]["lines"], times)
        errors = rtn_errors(times, (p, v), {"TLE": tle, "CPF": (cpf_p, cpf_v)})
    epoch.precision = 6
    summary = dict(tle_epoch_utc=epoch.utc.isot, tle_age_days_at_pass_start=(start-epoch).to_value(u.day),
                   cpf_source=meta["cpf_source"], cpf_issue_hour_utc=issue.utc.isot,
                   cpf_age_days_from_issue_hour=(start-issue).to_value(u.day), source_sha256=meta["source_sha256"],
                   sign="prediction minus GNV1B", rtn="GNV1B GCRS R, T, N; projected inertial state differences",
                   observation_window_seconds_from_pass_start=OBSERVATION, windows={})
    for name, mask in (("full_pass", np.ones(len(sec), bool)), ("observation_window", window)):
        result = dict(epochs=int(mask.sum()), first_utc=times[mask][0].isot, last_utc=times[mask][-1].isot)
        for product, (dr, dv, _, _) in errors.items():
            result[product] = dict(position_m=metrics(dr[mask]), velocity_m_s=metrics(dv[mask]))
        # Compare original records at shared time tags, with neither product interpolated.
        _, ig, ic = np.intersect1d(sec[mask], nodes, return_indices=True)
        residual = np.linalg.norm(raw_positions[ic] - p[mask][ig], axis=1)
        np.testing.assert_allclose(cpf_p[mask][ig], raw_positions[ic], rtol=0, atol=1e-9)
        result["cpf_native_nodes"] = dict(utc=times[mask][ig].isot.tolist(), distance_m=residual.tolist(),
                                          rms_m=float(np.sqrt(np.mean(residual**2))))
        summary["windows"][name] = result
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        fields = [f"{q}_{axis}_{unit}" for axes in ("RTN", "XYZ") for q, unit in (("dr", "m"), ("dv", "m_s"))
                  for axis in axes]
        writer.writerow(["utc", "elapsed_s", "in_observation_window", "product", *fields, "dr_3d_m", "dv_inertial_3d_m_s"])
        for i, utc in enumerate(times.isot):
            for product, (dr, dv, dx, vx) in errors.items():
                writer.writerow([utc, elapsed[i], int(window[i]), product, *dr[i], *dv[i], *dx[i], *vx[i],
                                 np.linalg.norm(dr[i]), np.linalg.norm(dv[i])])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_plot(args.out / "rtn_errors.png", elapsed, errors)
    print(json.dumps(summary["windows"], indent=2))


if __name__ == "__main__":
    main()
