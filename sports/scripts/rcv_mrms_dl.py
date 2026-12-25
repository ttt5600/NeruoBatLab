"""Download MRMS MultiSensor_QPE_01H_Pass2 hourly files (AWS open data) for a UTC date range; record S3 LastModified (publication proxy).
usage: rcv_mrms_dl.py 2026-11-19 2026-12-25 [product]"""
import sys, re, json, datetime as dt, concurrent.futures as cf, requests
from pathlib import Path
MR = Path.home() / ".claude/quant-sports/data/mrms"
B = "https://noaa-mrms-pds.s3.amazonaws.com"
a, b = (dt.date.fromisoformat(x) for x in sys.argv[1:3])
prod = sys.argv[3] if len(sys.argv) > 3 else "MultiSensor_QPE_01H_Pass2_00.00"
out = MR / prod; out.mkdir(parents=True, exist_ok=True)
idx = []
s = requests.Session()
def ls(d):
    t = requests.get(f"{B}/?list-type=2&prefix=CONUS/{prod}/{d:%Y%m%d}/", timeout=60).text
    return [(k, m, int(z)) for k, m, z in re.findall(r"<Key>(.*?)</Key><LastModified>(.*?)</LastModified>.*?<Size>(\d+)</Size>", t)]
def get(x):
    k, m, z = x; f = out / k.split("/")[-1]
    if not (f.exists() and f.stat().st_size == z):
        for i in range(4):
            r = requests.get(f"{B}/{k}", timeout=120)
            if r.ok and len(r.content) == z:
                f.write_bytes(r.content); break
        else:
            return ("FAIL", k)
    return ("ok", k)
days = [a + dt.timedelta(i) for i in range((b - a).days + 1)]
with cf.ThreadPoolExecutor(8) as ex:
    for l in ex.map(ls, days): idx += l
    if "RadarOnly" not in prod or True:
        res = list(ex.map(get, idx))
(MR / f"index_{prod}_{a}_{b}.json").write_text(json.dumps(idx))
print(prod, len(idx), "files", sum(z for *_, z in idx) / 1e9, "GB; fails", [r for r in res if r[0] != "ok"][:5])
want = {f"{d:%Y%m%d}-{h:02d}0000" for d in days for h in range(24)}
have = {re.search(r"(\d{8}-\d{6})", k).group(1) for k, *_ in idx}
print("missing hours:", sorted(want - have)[:60], len(want - have))
