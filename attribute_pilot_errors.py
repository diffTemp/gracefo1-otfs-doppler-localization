"""Final-epoch controls on identical accepted frames and weights, for evaluation only."""
import csv
import json

import numpy as np

from common import C, FC, ROOT, dump, geometry, point
from orbits import load_orbits
from positioning import solve


def main():
    out = ROOT / "results_pilot"
    meta = json.loads((ROOT / "data/pass.json").read_text())
    orbits = load_orbits(ROOT / "data/orbits.npz")
    truth = point(*meta["truth_llh"])
    lon, lat = np.deg2rad(meta["truth_llh"][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    end = meta["start_s"] + int(meta["duration_s"])
    with (out / "observations.csv").open() as stream:
        observations = list(csv.DictReader(stream))
    controls = {}
    for group in ("tle7", "tle14"):
        rows = [r for r in observations if r["group"] == group and
                r["status"] == "ok" and float(r["time_s"]) <= end]
        t, measured, variance = [np.array([float(r[k]) for r in rows])
                                 for k in ("time_s", "observed_hz", "variance_hz2")]
        pod = orbits["pod"].state(t)
        tle = orbits[group].state(t)
        ideal = -FC / C * geometry(*pod, truth)[1]
        result = {"frame_count": len(rows)}
        for label, y, orbit in (("measured_with_pod", measured, pod),
                                ("ideal_with_tle", ideal, tle)):
            x, diag = solve(y, variance, *orbit, regrid=True)
            if x is None:
                result[label] = diag
                continue
            delta = point(x[0], x[1]) - truth
            result[label] = {"horizontal_error_m": float(np.hypot(delta @ east, delta @ north)),
                             "frequency_bias_hz": float(x[2]), "status": diag["status"]}
        controls[group] = result
    dump(out / "attribution.json", controls)
    print(json.dumps(controls, indent=2))


if __name__ == "__main__":
    main()
