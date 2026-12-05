"""Match already issued 0.5–3 h TLEs to an independently archived CPF of the same age band."""
import ftplib
import json
from datetime import datetime, timedelta, timezone

from select_multipass import BASE, BANDS, cpf_files, fetch_date, hours, screen_tle, utc


def select():
    candidates_file = BASE/"strict_near_tle.json"
    if candidates_file.exists():
        candidates = json.loads(candidates_file.read_text())
    else:
        candidates = [p for year in (2023, 2024, 2025)
                      for p in screen_tle(year, {"A": (.5, 3, 2)}, "gp_history_2023_2025.json")]
    folder = BASE/"cpf"
    folder.mkdir(exist_ok=True)
    selected = []
    for p in candidates:
        t = utc(p["start"])
        names = {}
        with ftplib.FTP("edc.dgfi.tum.de", timeout=30) as ftp:
            ftp.login()
            for d in {t.date(), (t-timedelta(hours=5)).date()}:
                ftp.cwd(f"/pub/slr/cpf_predicts_v2/{d.year}/gracefo1")
                key = d.strftime("%y%m%d")
                for name in ftp.nlst(f"gracefo1_cpf_{key}_*.gfz"):
                    stamp = ftp.sendcmd("MDTM "+name).split()[1]
                    archived = datetime.strptime(stamp,"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                    if archived >= t:
                        continue
                    path = folder/name
                    if not path.exists():
                        buf = bytearray()
                        ftp.retrbinary("RETR "+name,buf.extend)
                        path.write_bytes(buf)
                    path.with_suffix(".utc").write_text(stamp)
                    names.setdefault(key, []).append(name)
        pool = [c for c in cpf_files(names,t) if .5 <= hours(t,utc(c["issue"])) <= 3]
        if pool:
            tle = p["tle"]["A"]
            cpf = min(pool,key=lambda c:abs(hours(t,utc(c["issue"]))-hours(t,utc(tle["EPOCH"]))))
            selected.append(dict(start=p["start"], peak=p["peak"], pairs={"A":dict(tle=tle,cpf=cpf)}))
        print(p["start"], bool(pool), flush=True)
    (BASE/"strict_near.json").write_text(json.dumps(selected,indent=2))
    return selected


def complete_near_passes():
    history = json.loads((BASE/"gp_history_2023_2025.json").read_text())
    near = json.loads((BASE/"strict_near.json").read_text())
    result = []
    for p in near:
        t = utc(p["start"])
        names = {}
        with ftplib.FTP("edc.dgfi.tum.de",timeout=30) as ftp:
            ftp.login()
            for i in range(4):
                day = t-timedelta(days=i)
                key = day.strftime("%y%m%d")
                ftp.cwd(f"/pub/slr/cpf_predicts_v2/{day.year}/gracefo1")
                names[key] = ftp.nlst(f"gracefo1_cpf_{key}_*.gfz")
        for key in names:
            fetch_date((key,names))
        cpfs = cpf_files(names,t,lookback_days=4)
        for node in "BCD":
            lo,hi,target = BANDS[node]
            tles = [r for r in history if utc(r["CREATION_DATE"])<t and lo<=hours(t,utc(r["EPOCH"]))<=hi]
            candidates = [c for c in cpfs if lo<=hours(t,utc(c["issue"]))<=hi]
            if tles and candidates:
                tle = min(tles,key=lambda r:abs(hours(t,utc(r["EPOCH"]))-target))
                cpf = min(candidates,key=lambda c:abs(hours(t,utc(c["issue"]))-hours(t,utc(tle["EPOCH"]))))
                p["pairs"][node] = dict(tle=tle,cpf=cpf)
        print(t.date(),list(p["pairs"]),flush=True)
        if len(p["pairs"])==4:
            result.append(p)
    (BASE/"strict_near_complete.json").write_text(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    select()
