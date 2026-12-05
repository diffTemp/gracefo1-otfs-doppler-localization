"""Verify individual EN errors and summarize paired GRACE-FO-1 Wuhan passes."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results_ntn/multipass"
STRICT = {"A": (.5, 3), "B": (8, 12), "C": (24, 32), "D": (48, 72)}
METRICS = {"orbit_3d_rmse_m": "orbit_epochs", "horizontal_rmse_m": "common_epochs"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump_csv(name, rows):
    with (OUT/name).open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def checked_pass(folder, legacy=False):
    table = read_csv(folder/"summary.csv")
    if legacy:
        meta = json.loads((ROOT/"results_ntn/full/pass.json").read_text())
        meta_run = json.loads((folder/"manifest.json").read_text())
        checksum = meta_run["outputs"]["positions.csv"]
        for r in table:
            r.update(date=meta["start_utc"][:10],pass_start_utc=meta["start_utc"],
                     peak_elevation_deg=meta["peak_elevation_deg"],frames=meta_run["verified_captures"],
                     orbit_epochs=r["native_orbit_epochs"],paired_frames=r["paired_valid_frames"],
                     common_epochs=r["valid_epochs"])
    else:
        checksum = json.loads((folder/"sources.json").read_text())["positions_sha256"]
    path = folder/"positions.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==checksum
    epochs = defaultdict(dict)
    for r in read_csv(path):
        if r["status"]=="ok":
            el = int(r["elapsed_s"])
            assert el not in epochs[r["group"]]
            epochs[r["group"]][el] = np.hypot(float(r["east_error_m"]),float(r["north_error_m"]))
    common = set.intersection(*(set(e) for e in epochs.values()))
    last120 = {e for e in common if e>max(common)-120}
    rows = []
    for r in table:
        name = r["node"]+"_"+r["product"].lower()
        assert len(epochs[name])==int(r["valid_epochs"])
        assert len(common)==int(r["common_epochs"])
        h = np.sqrt(np.mean([epochs[name][e]**2 for e in common]))
        assert np.isclose(h,float(r["horizontal_rmse_m"]),rtol=1e-10,atol=1e-8)
        fields = ("date","pass_start_utc","peak_elevation_deg","node","product","age_h","orbit_epochs",
                  "orbit_3d_rmse_m","frames","paired_frames","scheduled_epochs","valid_epochs",
                  "common_epochs","horizontal_rmse_m")
        row = {k:r[k] for k in fields}
        for k in ("age_h","peak_elevation_deg",*METRICS):
            row[k] = float(row[k])
        for k in ("orbit_epochs","frames","paired_frames","scheduled_epochs","valid_epochs","common_epochs"):
            row[k] = int(row[k])
        lo,hi = STRICT[row["node"]]
        row["in_strict_band"] = lo<=row["age_h"]<=hi
        row["last120_common_epochs"] = len(last120)
        row["last120_horizontal_rmse_m"] = float(np.sqrt(np.mean([epochs[name][e]**2 for e in last120])))
        row["horizontal_over_10km_epochs"] = sum(epochs[name][e]>10000 for e in common)
        rows.append(row)
    keys = {(r["node"],r["product"]) for r in rows}
    nodes = "ABCD" if len(rows)==8 else "A"
    assert keys=={(n,p) for n in nodes for p in ("TLE","CPF")}
    return rows


def pooled(rows, metric):
    return float(np.sqrt(np.average([r[metric]**2 for r in rows],weights=[r[METRICS[metric]] for r in rows])))


def summarize(rows):
    output = []
    for node in "ABCD":
        for product in ("TLE","CPF"):
            group = [r for r in rows if (r["node"],r["product"])==(node,product)]
            ages = [r["age_h"] for r in group]
            line = dict(node=node,product=product,passes=len(group),strict_count=sum(r["in_strict_band"] for r in group),
                        min_age_h=min(ages),median_age_h=np.median(ages),max_age_h=max(ages),
                        orbit_epochs=sum(r["orbit_epochs"] for r in group),common_epochs=sum(r["common_epochs"] for r in group))
            for metric in METRICS:
                line[metric] = pooled(group,metric)
                line["median_pass_"+metric] = np.median([r[metric] for r in group])
            line["last120_horizontal_rmse_m"] = float(np.sqrt(np.average(
                [r["last120_horizontal_rmse_m"]**2 for r in group],weights=[r["last120_common_epochs"] for r in group])))
            output.append(line)
    return output


def trends(rows):
    out = []
    dates = sorted({r["date"] for r in rows})
    for prod in ("TLE","CPF"):
        grid = {(r["date"],r["node"]):r for r in rows if r["product"]==prod}
        for metric in METRICS:
            vals = np.asarray([[grid[d,n][metric] for n in "ABCD"] for d in dates])
            ratios = []
            for omit in dates:
                ratios.append(pooled([grid[d,"D"] for d in dates if d!=omit],metric)/
                              pooled([grid[d,"A"] for d in dates if d!=omit],metric))
            out.append(dict(product=prod,metric=metric,passes=len(dates),D_above_A=int(sum(vals[:,-1]>vals[:,0])),
                            B_above_A=int(sum(vals[:,1]>vals[:,0])),C_above_B=int(sum(vals[:,2]>vals[:,1])),
                            D_above_C=int(sum(vals[:,3]>vals[:,2])),strictly_increasing=int(np.all(np.diff(vals)>0, axis=1).sum()),
                            median_paired_D_to_A=np.median(vals[:,-1]/vals[:,0]),
                            leave_one_out_pooled_D_to_A_min=min(ratios),leave_one_out_pooled_D_to_A_max=max(ratios)))
    return out


def plot(rows, totals, extra):
    dates = sorted({r["date"] for r in rows})
    for family in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if any(f.name==family for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = family
            break
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False})
    fig, axs = plt.subplots(2,2,figsize=(11.4,8.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.17,top=.85,wspace=.12,hspace=.27)
    styles = {"TLE":"#12627e","CPF":"#a3412e"}
    for i,(product,color) in enumerate(styles.items()):
        for j,(metric,title) in enumerate(zip(METRICS,("卫星轨道三维 RMSE","终端定位水平 RMSE"))):
            ax = axs[i,j]
            for d in dates:
                p = sorted((r for r in rows if r["date"]==d and r["product"]==product), key=lambda r:r["node"])
                ax.plot([r["age_h"] for r in p],[r[metric] for r in p], "o-", color=color, alpha=.36,lw=1,ms=3,zorder=2)
            p = [r for r in totals if r["product"]==product]
            ax.plot([r["median_age_h"] for r in p],[r["median_pass_"+metric] for r in p],
                    "--",color="#313944",lw=1.7,zorder=3)
            ax.plot([r["median_age_h"] for r in p],[r[metric] for r in p], "D-", color=color,lw=3,ms=6,zorder=4)
            for r in extra:
                if r["product"]==product:
                    ax.scatter(r["age_h"],r[metric],s=58,facecolors="none",edgecolors="#202331",marker="*",zorder=5)
            ax.set_yscale("log")
            ax.set_title(f"{product}   ·   {title}",loc="left",fontsize=12,fontweight="bold")
            ax.set_xlim(-2,75)
            ax.set_xticks([0,10,20,30,40,50,60,70])
            ax.grid(which="major",alpha=.23)
            if j==0:
                ax.set_ylabel("误差（米，对数刻度）")
            if i==1:
                ax.set_xlabel("过境开始时的实际星历龄期（小时）")
    fig.suptitle("GRACE-FO-1 武汉过境：星历龄期与定位误差",x=.09,y=.972,ha="left",fontsize=21,fontweight="bold")
    fig.text(.09,.905,f"{len(dates)} 次完整配对过境　·　每条曲线从左至右对应 A、B、C、D 四档　·　各面板纵轴相同",color="#414751",fontsize=10)
    legend = [Line2D([],[],marker="o",lw=1,color="#697983",label="单次过境"),
              Line2D([],[],marker="D",lw=3,color="#273843",label="所有历元合并 RMSE"),
              Line2D([],[],ls="--",lw=1.7,color="#313944",label="逐次过境 RMSE 中位数")]
    if extra:
        legend.append(Line2D([],[],marker="*",mfc="none",ls="",color="#202331",label="另有严格 A 档配对"))
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.52,.03),ncol=len(legend),frameon=False)
    fig.savefig(OUT/"age_trend.png",dpi=180,facecolor="white")
    plt.close(fig)


def main():
    dates = {p["start"][:10] for p in json.loads((ROOT/"data/multipass/selected.json").read_text())}
    rows = checked_pass(ROOT/"results_ntn/age_nodes",legacy=True)
    for d in sorted(dates):
        rows.extend(checked_pass(OUT/d))
    extra = []
    near = json.loads((ROOT/"data/multipass/strict_near.json").read_text())
    complete = {p["start"][:10] for p in json.loads((ROOT/"data/multipass/strict_near_complete.json").read_text())}
    for p in near:
        d = p["start"][:10]
        if d in complete:
            rows.extend(checked_pass(ROOT/"results_ntn/multipass_extended"/d))
        else:
            extra.extend(checked_pass(OUT/d))
    totals = summarize(rows)
    dump_csv("pass_summary.csv",rows)
    dump_csv("group_summary.csv",totals)
    dump_csv("paired_trends.csv",trends(rows))
    dump_csv("group_summary_2024.csv",summarize([r for r in rows if r["date"].startswith("2024")]))
    dump_csv("group_summary_without_sep24.csv",summarize([r for r in rows if r["date"]!="2024-09-24"]))
    eligible = defaultdict(int)
    for r in rows:
        eligible[r["date"],r["node"]] += int(r["in_strict_band"])
    strict = [r for r in rows if eligible[r["date"],r["node"]]==2]
    dump_csv("group_summary_strict_pairs.csv",summarize(strict))
    if extra:
        dump_csv("strict_near_supplement.csv",extra)
    plot(rows,totals,extra)


if __name__=="__main__":
    main()
