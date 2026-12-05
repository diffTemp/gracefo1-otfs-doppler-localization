"""Compare two completed localization runs without rerunning or selecting solutions.

Usage: python compare_profiled_convergence.py --baseline OLD --profiled NEW --output NEW_DIR
Only NEW_DIR is written. Endpoint stability and truth error are post-hoc diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


VERSIONS = ("baseline", "profiled")
COLORS = {"baseline": "#3B659B", "profiled": "#D86929"}
STYLES = {"baseline": "-", "profiled": "--"}
RUNTIME_KEYS = {"runtime_s", "runtime_seconds", "wall_time_s", "wall_seconds",
                "wall_time_seconds", "elapsed_wall_s", "elapsed_wall_seconds",
                "total_runtime_s", "total_wall_seconds", "duration_wall_s"}


def finite(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if np.isfinite(result) else None


def truthy(value):
    return str(value).lower() in ("true", "1", "yes")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_height_ecef(lon, lat, height):
    lon, lat = np.deg2rad([lon, lat])
    e2 = (1 / 298.257223563) * (2 - 1 / 298.257223563)
    n = 6378137.0 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.array([(n + height) * np.cos(lat) * np.cos(lon),
                     (n + height) * np.cos(lat) * np.sin(lon),
                     (n * (1 - e2) + height) * np.sin(lat)])


def stable_suffix_epoch(epochs, distances, threshold):
    """Strict < threshold at every remaining scheduled epoch, including missing rows."""
    answer = None
    for epoch, distance in reversed(list(zip(epochs, distances))):
        if distance is None or distance >= threshold:
            break
        answer = epoch
    return answer


def complete_timing(values):
    """Never present a partial timing sum as a complete phase duration."""
    known = [finite(v) for v in values if finite(v) is not None]
    complete = bool(values) and len(known) == len(values)
    return dict(total_s=sum(known) if complete else None,
                median_s=float(np.median(known)) if complete else None,
                known_count=len(known), expected_count=len(values))


def runtime_fields(directory, manifest):
    documents = {"epoch_manifest.json": manifest}
    for name in ("runtime.json", "timing.json", "comparison_run_manifest.json", "run_manifest.json"):
        path = directory / name
        if path.exists():
            documents[name] = json.loads(path.read_text(encoding="utf-8-sig"))
    found = []
    # This project's epoch manifest stores perf_counter wall time here. Do not
    # interpret arbitrary nested elapsed_seconds/elapsed_s as execution time.
    if finite(manifest.get("elapsed_seconds")) is not None:
        found.append({"field": "epoch_manifest.json.elapsed_seconds",
                      "seconds": float(manifest["elapsed_seconds"])})

    def visit(value, location):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in RUNTIME_KEYS and finite(item) is not None:
                    found.append({"field": f"{location}.{key}", "seconds": float(item)})
                elif isinstance(item, dict):
                    visit(item, f"{location}.{key}")

    for name, document in documents.items():
        visit(document, name)
    return found


def validate_run_artifacts(directory, manifest):
    """Bind complete solver outputs and any existing verification to exact bytes."""
    if manifest.get("status") != "complete":
        raise ValueError(f"Run manifest is not complete: {directory}")
    outputs = manifest.get("outputs", {})
    hashes = {}
    for name in ("positions.csv", "initialization_diagnostics.json"):
        recorded = outputs.get(name)
        expected = recorded.get("sha256") if isinstance(recorded, dict) else recorded
        actual = digest(directory / name)
        if not expected or actual != expected:
            raise ValueError(f"Missing/stale manifest output SHA-256: {directory / name}")
        hashes[name] = actual
    integrity = dict(manifest_status_complete=True, output_hashes_match=True,
                     verification_present=False, verification_status=None,
                     verification_hashes_match=None)
    verification_path = directory / "epoch_verification.json"
    if verification_path.exists():
        verification = json.loads(verification_path.read_text(encoding="utf-8-sig"))
        if verification.get("status") not in ("passed", "passed_with_diagnostics"):
            raise ValueError(f"Verification did not pass: {verification_path}")
        required = {"positions_sha256": hashes["positions.csv"],
                    "epoch_manifest_sha256": digest(directory / "epoch_manifest.json")}
        for field, actual in required.items():
            if verification.get(field) != actual:
                raise ValueError(f"Stale verification field {field}: {verification_path}")
        observations_hash = manifest.get("sources", {}).get("observations", {}).get("sha256")
        if verification.get("observations_sha256") != observations_hash:
            raise ValueError(f"Verification observation SHA-256 differs: {verification_path}")
        trace_hash = verification.get("initialization", {}).get("trace_sha256")
        if trace_hash is not None and trace_hash != hashes["initialization_diagnostics.json"]:
            raise ValueError(f"Stale initialization trace verification: {verification_path}")
        integrity.update(verification_present=True, verification_status=verification["status"],
                         verification_hashes_match=True,
                         verification_sha256=digest(verification_path))
    return integrity


def load_run(directory, version):
    directory = directory.resolve()
    positions_path = directory / "positions.csv"
    diagnostics_path = directory / "initialization_diagnostics.json"
    manifest_path = directory / "epoch_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    integrity = validate_run_artifacts(directory, manifest)
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8-sig"))
    with positions_path.open(encoding="utf-8-sig", newline="") as handle:
        raw = [r for r in csv.DictReader(handle) if r.get("method") == "joint"]
    if not raw:
        raise ValueError(f"No joint position rows: {positions_path}")
    grouped, sequences, branch_records = {}, [], []
    for group in sorted({r["group"] for r in raw}, key=group_sort_key):
        rows = sorted((r for r in raw if r["group"] == group), key=lambda r: float(r["elapsed_s"]))
        elapsed = [float(r["elapsed_s"]) for r in rows]
        epochs = [int(float(r.get("epoch_index") or (i + 1))) for i, r in enumerate(rows)]
        if epochs != list(range(1, len(rows) + 1)) or len(set(elapsed)) != len(rows):
            raise ValueError(f"Expected a complete consecutive epoch schedule for {version}/{group}")
        if len(elapsed) > 1 and not np.allclose(np.diff(elapsed), 1, rtol=0, atol=1e-9):
            raise ValueError(f"Expected one-second epochs for {version}/{group}")
        epoch_lookup = dict(zip(elapsed, epochs))
        traces = [t for t in diagnostics["traces"] if t["group"] == group]
        by_epoch = {}
        for trace in traces:
            if float(trace["elapsed_s"]) not in epoch_lookup:
                raise ValueError(f"Trace is outside position schedule: {version}/{group}")
            epoch = epoch_lookup[float(trace["elapsed_s"])]
            if epoch in by_epoch:
                raise ValueError(f"Duplicate initialization trace: {version}/{group}/{epoch}")
            by_epoch[epoch] = trace
        initial = next((t["initial"] for t in traces if t.get("initial")), None)
        if initial is None:
            raise ValueError(f"Missing initial candidate seeds: {version}/{group}")
        candidate_count = len(initial["seeds"])
        full_traces, counts, eligible, confirmations = [], {}, {}, {}
        for epoch, trace in sorted(by_epoch.items()):
            candidates = trace["candidates"]
            full = len(candidates) == candidate_count and len({c["branch_id"] for c in candidates}) == candidate_count
            if not full:
                continue  # Post-lock single-branch traces do not describe six hypotheses.
            full_traces.append((epoch, trace))
            counts[epoch] = sum(c.get("state") is not None and c["diagnostics"].get("status") == "ok"
                                for c in candidates)
            eligible[epoch] = trace.get("selection", {}).get("eligible_candidate_count")
            confirmations[epoch] = trace.get("selection", {}).get("confirmation_count", 0)
            for candidate in candidates:
                diagnostic = candidate["diagnostics"]
                branch_records.append(dict(version=version, group=group, epoch_index=epoch,
                    elapsed_s=trace["elapsed_s"], observation_count=trace["observation_count"],
                    branch_id=candidate["branch_id"], numerical_success=candidate.get("state") is not None
                    and diagnostic.get("status") == "ok", status=diagnostic.get("status"),
                    nfev=diagnostic.get("nfev"), cost=diagnostic.get("cost"),
                    solver_elapsed_s=finite(diagnostic.get("solver_elapsed_s")),
                    condition_number=diagnostic.get("condition_number"),
                    boundary_hit=diagnostic.get("boundary_hit"), ill_conditioned=diagnostic.get("ill_conditioned"),
                    failure_messages=" | ".join(diagnostic.get("failures", []))))
        published = [r.get("status") == "ok" and truthy(r.get("initialization_locked", "True"))
                     and finite(r.get("longitude_deg")) is not None
                     and finite(r.get("latitude_deg")) is not None for r in rows]
        height = float(manifest.get("parameters", {}).get("receiver_height_m", 50.0))
        endpoint = (fixed_height_ecef(float(rows[-1]["longitude_deg"]), float(rows[-1]["latitude_deg"]), height)
                    if published[-1] else None)
        distances = [float(np.linalg.norm(fixed_height_ecef(float(r["longitude_deg"]),
                     float(r["latitude_deg"]), height) - endpoint)) if valid and endpoint is not None else None
                     for r, valid in zip(rows, published)]
        errors = [1000 * float(r["horizontal_error_km"]) if valid and finite(r.get("horizontal_error_km")) is not None
                  else None for r, valid in zip(rows, published)]
        lock_epoch = next((k for k, valid in zip(epochs, published) if valid), None)
        attempts = sum(len(t["candidates"]) for _, t in full_traces)
        successes = sum(counts.values())
        first_success = next((k for k in sorted(counts) if counts[k] > 0), None)
        initialization_timing = complete_timing([c["diagnostics"].get("solver_elapsed_s")
                                                for _, t in full_traces for c in t["candidates"]])
        initialization_epoch_timing = complete_timing([r.get("epoch_solver_elapsed_s") for k, r in zip(epochs, rows)
                                                     if k in counts])
        tracking_timing = complete_timing([r.get("epoch_solver_elapsed_s") for k, r in zip(epochs, rows)
                                          if lock_epoch is not None and k > lock_epoch])
        summary = dict(version=version, group=group, scheduled_epochs=len(rows), candidate_count=candidate_count,
            first_numerical_attempt_epoch=min(counts) if counts else None,
            first_numerical_success_epoch=first_success,
            full_branch_trace_epochs=len(full_traces), numerical_candidate_attempts=attempts,
            numerical_candidate_successes=successes, numerical_candidate_failures=attempts-successes,
            numerical_candidate_success_fraction=successes/attempts if attempts else None,
            initialization_solver_total_s=initialization_timing["total_s"],
            initialization_candidate_median_s=initialization_timing["median_s"],
            initialization_timing_known_attempts=initialization_timing["known_count"],
            initialization_epoch_median_s=initialization_epoch_timing["median_s"],
            tracking_solver_total_s=tracking_timing["total_s"],
            tracking_epoch_median_s=tracking_timing["median_s"],
            tracking_timing_known_epochs=tracking_timing["known_count"],
            tracking_timing_expected_epochs=tracking_timing["expected_count"],
            first_all_candidates_success_epoch=next((k for k in sorted(counts) if counts[k] == candidate_count), None),
            first_published_lock_epoch=lock_epoch,
            published_epochs=sum(published), final_epoch=epochs[-1], final_epoch_published=published[-1],
            published_gap_count_after_lock=sum(not valid for k, valid in zip(epochs, published)
                                              if lock_epoch is not None and k >= lock_epoch),
            stable_to_own_final_lt_1000m_epoch=stable_suffix_epoch(epochs, distances, 1000),
            stable_to_own_final_lt_100m_epoch=stable_suffix_epoch(epochs, distances, 100),
            final_truth_horizontal_error_m=errors[-1],
            final_position_lon_lat=[float(rows[-1]["longitude_deg"]), float(rows[-1]["latitude_deg"])]
            if published[-1] else None)
        records = []
        for epoch, r, valid, distance, error in zip(epochs, rows, published, distances, errors):
            record = dict(version=version, group=group, epoch_index=epoch, elapsed_s=float(r["elapsed_s"]),
                observation_count=int(r["observation_count"]), status=r["status"], published=valid,
                epoch_solver_elapsed_s=finite(r.get("epoch_solver_elapsed_s")),
                truth_horizontal_error_m=error, distance_to_own_final_m=distance,
                numerical_success_count=counts.get(epoch), candidate_count=candidate_count if epoch in counts else None,
                eligible_candidate_count=eligible.get(epoch), confirmation_count=confirmations.get(epoch))
            records.append(record)
        sequences.extend(records)
        grouped[group] = dict(summary=summary, series=records, seeds=initial["seeds"],
                              initial_observation_count=initial["observation_count"], height_m=height)
    sources = manifest.get("sources", {})
    return dict(version=version, directory=str(directory), groups=grouped, series=sequences,
                branch_records=branch_records, runtime_fields=runtime_fields(directory, manifest),
                manifest=manifest, initialization_parameters=diagnostics.get("parameters", {}),
                artifact_integrity=integrity,
                observations_sha256=sources.get("observations", {}).get("sha256"),
                orbit_sha256=sources.get("orbits", {}).get("sha256"),
                input_hashes={str(p.name): digest(p) for p in (positions_path, diagnostics_path, manifest_path) if p.exists()})


def group_sort_key(group):
    digits = "".join(c for c in group if c.isdigit())
    return int(digits) if digits else 10**9, group


def validate_comparison(old, new):
    if set(old["groups"]) != set(new["groups"]):
        raise ValueError("Baseline and profiled groups differ")
    parameter_keys = ("window_s", "candidate_count", "ambiguity_distance_m", "ambiguity_cost_gap",
                      "confirmation_epochs", "minimum_agreeing_candidates")
    parameters = lambda run: {k: run["initialization_parameters"].get(k) for k in parameter_keys}
    checks = {"same_observations_hash": None, "same_orbits_hash": None,
              "same_initial_seeds": True, "same_candidate_count": True,
              "same_reference_time_s": None, "same_epoch_schedule_and_observation_counts": True,
              "same_initialization_parameters": parameters(old) == parameters(new)}
    for key, field in (("same_observations_hash", "observations_sha256"), ("same_orbits_hash", "orbit_sha256")):
        if old[field] and new[field]:
            checks[key] = old[field] == new[field]
            if not checks[key]:
                raise ValueError(f"Comparison inputs differ: {key}")
    old_reference = finite(old["manifest"].get("reference_time_s"))
    new_reference = finite(new["manifest"].get("reference_time_s"))
    if old_reference is not None and new_reference is not None:
        checks["same_reference_time_s"] = abs(old_reference - new_reference) <= 1e-9
        if not checks["same_reference_time_s"]:
            raise ValueError("Observation reference times differ")
    if not checks["same_initialization_parameters"]:
        raise ValueError("Initialization/locking parameters changed; this is not a solver-only comparison")
    for group, og in old["groups"].items():
        ng = new["groups"][group]
        if og["summary"]["candidate_count"] != ng["summary"]["candidate_count"]:
            raise ValueError(f"Candidate count differs: {group}")
        if (np.asarray(og["seeds"]).shape != np.asarray(ng["seeds"]).shape
                or not np.allclose(og["seeds"], ng["seeds"], atol=1e-10, rtol=0)
                or og["initial_observation_count"] != ng["initial_observation_count"]):
            raise ValueError(f"Initial candidate seeds or observation count differ: {group}")
        if og["height_m"] != ng["height_m"]:
            raise ValueError(f"Fixed receiver height differs: {group}")
        schedule = lambda data: [(r["epoch_index"], r["elapsed_s"], r["observation_count"]) for r in data["series"]]
        if schedule(og) != schedule(ng):
            raise ValueError(f"Epochs or paired observation prefix counts differ: {group}")
    return checks


def choose_font():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    preferred = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei")
    chosen = next((name for name in preferred if name in installed), None)
    plt.rcParams.update({"font.family": chosen or "DejaVu Sans", "font.size": 10,
                         "axes.unicode_minus": False, "savefig.dpi": 170,
                         "axes.spines.top": False, "axes.spines.right": False})
    return chosen is not None, chosen or "DejaVu Sans"


def vector(records, field):
    return np.array([np.nan if r[field] is None else r[field] for r in records], dtype=float)


def make_figures(runs, output, chinese):
    tr = lambda zh, en: zh if chinese else en
    labels = {"baseline": tr("原四维联合优化", "Baseline: 4D joint"),
              "profiled": tr("消钟初始化 + 四维跟踪", "Profiled init + 4D tracking")}
    groups = list(runs[0]["groups"])
    nrows = (len(groups) + 1) // 2
    footer = tr("k=1 为调度的第一个整秒截止点；每秒一个累积观测历元，并非首个有效配对帧。",
                "k=1 is the first scheduled integer-second cutoff; one cumulative epoch per second, not the first valid paired frame.")
    outputs = []

    def save(fig, name):
        for extension in ("png", "svg"):
            fig.savefig(output / f"{name}.{extension}", bbox_inches="tight", facecolor="white")
            outputs.append(f"{name}.{extension}")
        plt.close(fig)

    fig, axes = plt.subplots(nrows, 2, figsize=(13, 4.0*nrows), squeeze=False)
    for ax, group in zip(axes.flat, groups):
        for run in runs:
            version = run["version"]; series = run["groups"][group]["series"]
            x = vector(series, "epoch_index"); y = vector(series, "truth_horizontal_error_m") / 1000
            keep = x <= 100
            ax.plot(x[keep], y[keep], STYLES[version], color=COLORS[version], label=labels[version], lw=1.8)
            lock = run["groups"][group]["summary"]["first_published_lock_epoch"]
            if lock is not None and lock <= 100:
                idx = next(i for i, r in enumerate(series) if r["epoch_index"] == lock)
                ax.scatter([lock], [y[idx]], color=COLORS[version], s=30, zorder=4)
                ax.axvline(lock, color=COLORS[version], alpha=.3, lw=.8)
        ax.set(title=group, xlim=(1, min(100, len(series))), xlabel=tr("定位历元 k", "Positioning epoch k"),
               ylabel=tr("事后水平真值误差 (km)", "Post-hoc horizontal truth error (km)"))
        ax.set_xticks([k for k in (1,20,40,60,80,100) if k <= len(series)])
        ax.grid(alpha=.2); ax.legend(fontsize=9)
    for ax in list(axes.flat)[len(groups):]: ax.set_visible(False)
    fig.suptitle(tr("前 100 历元：仅绘制已锁定、可发布的定位结果", "First 100 epochs: published, locked positions only"), fontsize=15)
    fig.text(.5, .01, footer + "\n" + tr("空白表示未发布；圆点为首次锁定。数值拟合更快不等于更快接近真值。",
        "Blank = no published position; dot = first lock. Faster numerical fitting does not establish faster truth convergence."), ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95)); save(fig, "truth_error_first100")

    fig, axes = plt.subplots(len(groups), 2, figsize=(14, 2.6*len(groups)), squeeze=False)
    for row, group in enumerate(groups):
        ax, confirm = axes[row]
        for run in runs:
            version = run["version"]; gg = run["groups"][group]; series = gg["series"]
            x = vector(series, "epoch_index"); keep=x <= 30
            ax.plot(x[keep], vector(series, "numerical_success_count")[keep], STYLES[version],
                    color=COLORS[version], marker="o", ms=3, label=labels[version], lw=1.6)
            confirm.plot(x[keep], vector(series, "confirmation_count")[keep], STYLES[version],
                         color=COLORS[version], marker="o", ms=3, label=labels[version], lw=1.6)
            lock=gg["summary"]["first_published_lock_epoch"]
            if lock is not None and lock <= 30:
                for panel in (ax, confirm): panel.axvline(lock, color=COLORS[version], ls=":", lw=1.3)
                confirm.annotate(f"{tr('锁定', 'lock')} k={lock}", (lock, .88 if version=="baseline" else .68),
                                 xycoords=("data", "axes fraction"), color=COLORS[version], fontsize=9,
                                 xytext=(4, 0), textcoords="offset points")
        ax.set(title=f"{group} — " + tr("数值成功候选数", "numerically successful branches"),
               ylim=(-.25, gg["summary"]["candidate_count"]+.6), yticks=range(gg["summary"]["candidate_count"]+1))
        confirm.set(title=f"{group} — " + tr("连续新增观测确认次数", "consecutive new-observation confirmations"),
                    ylim=(-.15, 3.6), yticks=[0,1,2,3])
        for panel in (ax, confirm):
            panel.set(xlim=(1, min(30, len(series))), xlabel=tr("定位历元 k", "Positioning epoch k"))
            panel.set_xticks([k for k in (1,5,10,15,20,25,30) if k <= len(series)]); panel.grid(alpha=.2)
        if row == 0: ax.legend(fontsize=9); confirm.legend(fontsize=9)
    fig.suptitle(tr("前 30 历元：数值成功、确认与首次锁定", "First 30 epochs: numerical success, confirmation, and first lock"), fontsize=15)
    fig.text(.5, .009, footer + "\n" + tr("锁定后不再比较全部六枝，因此曲线停止；不把单枝跟踪外推为六枝成功。虚线为首次锁定。",
        "Full six-branch traces stop after lock; single-branch tracking is not extrapolated to six successes. Dotted lines mark lock."), ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, .96)); save(fig, "candidate_success_confirmation_first30")

    fig, axes = plt.subplots(nrows, 2, figsize=(13, 4*nrows), squeeze=False)
    for ax, group in zip(axes.flat, groups):
        for run in runs:
            version=run["version"]; gg=run["groups"][group]; series=gg["series"]
            ax.plot(vector(series,"epoch_index"),vector(series,"distance_to_own_final_m"),STYLES[version],
                    color=COLORS[version],lw=1.8,label=labels[version])
            stable=gg["summary"]["stable_to_own_final_lt_100m_epoch"]
            if stable is not None: ax.axvline(stable,color=COLORS[version],alpha=.4,ls=":",lw=1)
        ax.axhline(1000,color="#555555",ls="--",alpha=.5,lw=.8)
        ax.axhline(100,color="#555555",ls=":",alpha=.6,lw=.8)
        ax.set_yscale("symlog",linthresh=1)
        stable_values = [run["groups"][group]["summary"]["stable_to_own_final_lt_100m_epoch"] for run in runs]
        if stable_values[0] == stable_values[1]:
            suffix = tr(f"两方法持续 <100 m：k={stable_values[0]}", f"Both remain <100 m: k={stable_values[0]}")
        else:
            suffix = tr(f"持续 <100 m：原 k={stable_values[0]} / 新 k={stable_values[1]}",
                        f"Remain <100 m: old k={stable_values[0]} / new k={stable_values[1]}")
        ax.set(title=f"{group} — {suffix}",xlim=(1,len(series)),ylim=(0,None),xlabel=tr("定位历元 k","Positioning epoch k"),
               ylabel=tr("距本方法最终位置 (m)","Distance to own final position (m)"))
        ax.set_xticks(sorted(set([1,len(series)]+list(range(50,len(series),50)))))
        ax.grid(alpha=.2); ax.legend(fontsize=9,loc="lower left")
    for ax in list(axes.flat)[len(groups):]: ax.set_visible(False)
    fig.suptitle(tr("完整观测段：轨迹相对自身终点的事后稳定性", "Full observed arc: post-hoc stability relative to own endpoint"),fontsize=15)
    fig.text(.5,.01,footer+"\n"+tr("水平线：1000 / 100 m；竖线：此后每个调度历元持续 <100 m。终点稳定性不是定位准确度，也不保证未来稳定。",
        "Horizontal lines: 1000 / 100 m; vertical: all remaining epochs <100 m. Endpoint stability is not accuracy or a future guarantee."),ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.95));save(fig,"endpoint_stability_full")
    return outputs


def write_csv(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def text_epoch(value):
    return "未观测到" if value is None else str(value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--profiled",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); output=args.output.resolve()
    if any(output == p.resolve() or output in p.resolve().parents or p.resolve() in output.parents
           for p in (args.baseline,args.profiled)):
        raise ValueError("Output must be separate from both inputs, not an ancestor or descendant")
    runs=[load_run(args.baseline,"baseline"),load_run(args.profiled,"profiled")]
    checks=validate_comparison(*runs)
    output.mkdir(parents=True,exist_ok=True)
    summaries=[run["groups"][group]["summary"] for group in runs[0]["groups"] for run in runs]
    comparisons=[]
    for group in runs[0]["groups"]:
        old=runs[0]["groups"][group]["summary"];new=runs[1]["groups"][group]["summary"]
        comparisons.append(dict(group=group,lock_epoch_reduction=old["first_published_lock_epoch"]-new["first_published_lock_epoch"]
            if old["first_published_lock_epoch"] is not None and new["first_published_lock_epoch"] is not None else None,
            first_all_candidates_success_baseline=old["first_all_candidates_success_epoch"],
            first_all_candidates_success_profiled=new["first_all_candidates_success_epoch"],
            final_truth_error_change_m=new["final_truth_horizontal_error_m"]-old["final_truth_horizontal_error_m"]
            if old["final_truth_horizontal_error_m"] is not None and new["final_truth_horizontal_error_m"] is not None else None))
    chinese,font=choose_font(); figures=make_figures(runs,output,chinese)
    report=dict(comparison_scope="Post-hoc comparison of completed joint-localization logs; no estimation or truth-based selection",
        comparison_script_sha256=digest(Path(__file__)),
        checks=checks,font=font,figures=figures,summaries=summaries,comparisons=comparisons,
        inputs={run["version"]:{**{k:run[k]for k in ("directory","input_hashes","runtime_fields","observations_sha256","orbit_sha256","artifact_integrity")},
                                "reference_time_s":run["manifest"].get("reference_time_s")}for run in runs},
        definitions=dict(epoch="k=1 is the first scheduled integer-second cutoff; one cumulative observation epoch each second",
            candidate_success="Non-null state with diagnostics.status == ok in full-branch pre-lock traces only",
            candidate_success_fraction="Successful candidate attempts / all candidate attempts in full-branch traces; trace window may differ by method",
            all_candidates="First recorded full trace in which every candidate is numerically successful; null means unobserved, not never possible",
            published="status=ok, initialization_locked=true, finite longitude and latitude",
            endpoint_distance="WGS84 fixed-height ECEF chord distance to the same method's published final scheduled position",
            stable_suffix="Earliest epoch with published distance strictly below threshold at every remaining scheduled epoch; missing/failed epochs break the suffix",
            truth_error="Read from horizontal_error_km; post-hoc only, not used by branch selection",
            runtime="Explicit wall/runtime seconds only from manifests; simulation elapsed_s is not execution runtime"))
    (output/"convergence_comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    write_csv(output/"convergence_summary.csv",summaries)
    write_csv(output/"epoch_comparison.csv",[r for run in runs for r in run["series"]])
    write_csv(output/"candidate_attempts.csv",[r for run in runs for r in run["branch_records"]])
    counts = {version: (sum(r["numerical_candidate_successes"] for r in summaries if r["version"] == version),
                        sum(r["numerical_candidate_attempts"] for r in summaries if r["version"] == version))
              for version in VERSIONS}
    lines=["# 原四维优化与消钟初始化：收敛历元比较","",
        "本报告只读取已完成的定位日志。数值优化成功、首次可发布定位、相对终点稳定和真值准确度分别统计，不互相替代。","",
        f"锁定前候选数值成功率由原方法 {counts['baseline'][0]}/{counts['baseline'][1]} "
        f"变为消钟初始化 {counts['profiled'][0]}/{counts['profiled'][1]}。"
        + ("四组首次可发布定位的历元均未提前；数值求解改进没有缩短本次实验所需的观测时间。"
           if all(c["lock_epoch_reduction"] == 0 for c in comparisons)
           else "首次可发布定位的历元差异见下表，不能将候选求解成功直接当作定位准确度提升。"), "",
        "k=1 表示本次调度的第一个整秒观测截止点；每秒一个累计观测历元，不是首个有效配对帧，也不是求解器的一次内部迭代。","",
        "| 组 | 方法 | 成功/候选尝试 | 首次全部候选成功 k | 首次发布锁定 k | 此后持续距自身终点 <1 km 的 k | <100 m 的 k | 末端真值水平误差 m |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        name="原四维"if row["version"]=="baseline"else"消钟初始化"
        error=row["final_truth_horizontal_error_m"];error_text="未发布"if error is None else f"{error:.3f}"
        lines.append(f"| {row['group']} | {name} | {row['numerical_candidate_successes']}/{row['numerical_candidate_attempts']} | "
            f"{text_epoch(row['first_all_candidates_success_epoch'])} | {text_epoch(row['first_published_lock_epoch'])} | "
            f"{text_epoch(row['stable_to_own_final_lt_1000m_epoch'])} | {text_epoch(row['stable_to_own_final_lt_100m_epoch'])} | {error_text} |")
    lines += ["","## 比较范围与解释","",
        "- 输入检查：两种方法的观测 SHA-256、轨道 SHA-256、reference_time、候选数、初始六候选、调度/累计配对观测数和初始化门限见 JSON 的 checks；缺少 hash 或 reference_time 时标为 null，不冒充已验证。",
        "- 每个输入 manifest 必须为 complete；positions.csv 与 initialization_diagnostics.json 的 SHA-256 必须匹配 manifest.outputs。已有 epoch_verification.json 时，其状态、结果/manifest/观测哈希也必须对应本次文件，拒绝过期验证记录。",
        "- 候选成功率只统计锁定前实际记录的完整多分支拟合；两种方法锁定时间不同，分母窗口也可能不同。锁定后单枝跟踪不外推为六枝成功。",
        "- 首次数值拟合与首次发布分开记录。未锁定期间不绘制假定位；两种方法同组曲线叠加时可能高度重合。",
        "- 距自身终点的稳定历元采用严格后验定义：从该历元到实验最后一个调度历元，每个历元都有发布值且距离严格低于阈值。缺测或失败打断稳定区间。最后一个点天然距自身终点为零；此统计仅描述有限观测段，不承诺未来，也不说明终点正确。",
        "- 终点距离采用固定高度 WGS84 ECEF 弦长；末端真值误差直接读取结果中的水平误差，只作事后评估。未用真值选择候选。","","## 运行时间","" ]
    lines += ["初始化仅改为二维消钟，锁定后两种方法均采用原四维跟踪。初始化求解耗时按实际六分支调用求和；跟踪耗时不含锁定当历元。计时缺项时不报完整总耗时。", "",
              "| 组 | 方法 | 首次数值尝试 / 首次数值成功 k | 初始化求解总秒 | 单候选中位秒 | 初始化历元中位秒 | 锁定后跟踪总秒 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in summaries:
        formatted = lambda key: "未记录" if row[key] is None else f"{row[key]:.3f}"
        lines.append(f"| {row['group']} | {row['version']} | {text_epoch(row['first_numerical_attempt_epoch'])} / "
                     f"{text_epoch(row['first_numerical_success_epoch'])} | {formatted('initialization_solver_total_s')} | "
                     f"{formatted('initialization_candidate_median_s')} | {formatted('initialization_epoch_median_s')} | "
                     f"{formatted('tracking_solver_total_s')} |")
    lines += ["", "以下 manifest 执行时间仅作运行记录；若包含多普勒对照等工作，不能用其比值作为新初始化求解器的加速倍数。", ""]
    for run in runs:
        lines.append(f"- {run['version']}: "+("；".join(f"`{item['field']}` = {item['seconds']:.3f} s" for item in run["runtime_fields"])
                     if run["runtime_fields"]else"manifest 没有可识别的执行时长字段，不由仿真 elapsed_s 推算。"))
    lines += ["","## 图与数据","", "- `truth_error_first100.png`：前 100 历元已发布位置的真值误差。",
        "- `candidate_success_confirmation_first30.png`：前 30 历元候选成功数、确认次数与首次锁定。",
        "- `endpoint_stability_full.png`：完整轨迹距各自终点的稳定性。",
        "- 同名 SVG 可编辑；`convergence_summary.csv` 是方法/组汇总，`epoch_comparison.csv` 是全部调度历元，`candidate_attempts.csv` 是实际完整分支拟合记录。"]
    (output/"comparison_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(dict(output=str(output),checks=checks,comparisons=comparisons),ensure_ascii=True))


if __name__ == "__main__":
    main()
